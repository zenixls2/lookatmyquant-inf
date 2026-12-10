"""Experimental query-selected, file-backed FP16 Inkling global attention.

Each (8 tokens, one KV head) K+V page is exactly 4096 bytes. The
index holds one FP16 mean key per page; attention reads selected pages only.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import heapq
from itertools import groupby, islice, repeat
import math
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

PAGE_BYTES = 4096
PAGE_TOKENS = 8
HEADS = 8
DIM = 128
PAGE_SHAPE = (2, PAGE_TOKENS, DIM)


class SSDSlot:
    """Single-owner scratch file; logical length is independent of physical tails."""

    def __init__(self, directory=None, hot_pages=16, queue_depth=1, nocache=False):
        if hot_pages < 0 or queue_depth < 1:
            raise ValueError('invalid hot_pages or queue_depth')
        self.file = tempfile.TemporaryFile(dir=directory)
        self.nocache = False
        if nocache:
            try:
                if sys.platform != 'darwin':
                    raise OSError('F_NOCACHE is only supported on macOS')
                import fcntl
                fcntl.fcntl(self.file.fileno(), getattr(fcntl, 'F_NOCACHE', 48), 1)
                self.nocache = True
            except OSError as exc:
                self.file.close()
                raise OSError(f'failed to enable scratch F_NOCACHE: {exc}') from exc
        self.queue_depth = queue_depth
        self.executor = ThreadPoolExecutor(max_workers=queue_depth) if queue_depth > 1 else None
        self.directory = directory
        self.hot_pages = hot_pages
        self.hot = OrderedDict()
        self.index = []
        self.length = 0
        self.read_bytes = self.write_bytes = self.hits = 0

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        self.file.close()
        self.hot.clear()
        self.index.clear()

    def _offset(self, block, head):
        return (block * HEADS + head) * PAGE_BYTES

    def _remember(self, key, page):
        if self.hot_pages:
            self.hot[key] = page
            self.hot.move_to_end(key)
            while len(self.hot) > self.hot_pages:
                self.hot.popitem(last=False)

    def _fetch(self, key):
        return os.pread(self.file.fileno(), PAGE_BYTES, self._offset(*key))

    def _decode(self, key, data):
        self.read_bytes += len(data)
        if len(data) != PAGE_BYTES:
            raise IOError('short KV page read')
        page = np.frombuffer(data, dtype='<f2').reshape(PAGE_SHAPE)
        self._remember(key, page)
        return page

    def _read(self, block, head):
        key = (block, head)
        if key in self.hot:
            self.hits += 1
            self.hot.move_to_end(key)
            return self.hot[key]
        return self._decode(key, self._fetch(key))

    def read_pages(self, head, groups):
        """Fetch at most QD distinct pages at once, in caller order."""
        groups = iter(groups)
        while batch := list(islice(groups, self.queue_depth)):
            pending = []
            try:
                for block, consumers in batch:
                    key = (block, head)
                    if key in self.hot or self.executor is None:
                        pending.append((key, consumers, self._read(*key), None))
                    else:
                        pending.append((key, consumers, None, self.executor.submit(self._fetch, key)))
                for key, consumers, page, future in pending:
                    if future is not None:
                        page = self._decode(key, future.result())
                    yield key[0], consumers, page
            finally:
                # Drain outstanding reads even when a consumer or fetch fails.
                futures = [future for _, _, _, future in pending if future is not None]
                for future in futures:
                    future.cancel()
                wait(futures)

    def _write(self, block, head, page):
        key = (block, head)
        data = page.astype('<f2', copy=False).tobytes()
        self.hot.pop(key, None)
        if os.pwrite(self.file.fileno(), data, self._offset(*key)) != PAGE_BYTES:
            raise IOError('short KV page write')
        self.write_bytes += PAGE_BYTES
        self._remember(key, page)

    def _write_rows(self, block, head, row, rows):
        key = (block, head)
        self.hot.pop(key, None)
        for plane in range(2):
            data = rows[plane].astype('<f2', copy=False).tobytes()
            offset = self._offset(*key) + (plane * PAGE_TOKENS + row) * DIM * 2
            if os.pwrite(self.file.fileno(), data, offset) != len(data):
                raise IOError('short KV row write')
            self.write_bytes += len(data)

    def truncate(self, length):
        if not 0 <= length <= self.length:
            raise ValueError('invalid rollback length')
        blocks = (length + PAGE_TOKENS - 1) // PAGE_TOKENS
        del self.index[blocks:]
        for key in list(self.hot):
            if key[0] >= blocks:
                del self.hot[key]
        # Partial last page is never ranked (it is mandatory local context).
        self.length = length

    def append(self, start, kv):
        """Overwrite a transient/rejected tail from the caller's logical cursor."""
        if kv.dtype != np.float16 or kv.ndim != 4 or kv.shape[:2] != (2, HEADS) or kv.shape[3] != DIM:
            raise ValueError('expected FP16 KV[2,8,T,128]')
        self.truncate(start)
        offset = 0
        while offset < kv.shape[2]:
            pos = start + offset
            block, row = divmod(pos, PAGE_TOKENS)
            count = min(PAGE_TOKENS - row, kv.shape[2] - offset)
            means = np.zeros((HEADS, DIM), dtype=np.float16)
            for head in range(HEADS):
                rows = kv[:, head, offset:offset + count]
                if row:
                    self._write_rows(block, head, row, rows)
                    if row + count == PAGE_TOKENS:
                        page = self._read(block, head)
                else:
                    page = np.zeros(PAGE_SHAPE, dtype=np.float16)
                    page[:, :count] = rows
                    self._write(block, head, page)
                if row + count == PAGE_TOKENS:
                    means[head] = page[0].mean(axis=0, dtype=np.float32)
            if row == 0:
                self.index.append(means)
            else:
                self.index[block] = means
            offset += count
            self.length = start + offset

    def commit_path(self, base, path, block_len):
        if base + block_len != self.length or any(i < 0 or i >= block_len for i in path):
            raise ValueError('invalid verification path')
        if list(path) == list(range(len(path))):
            self.truncate(base + len(path))
            return
        # Only the accepted speculative rows are staged, never history.
        rows = np.empty((2, HEADS, len(path), DIM), dtype=np.float16)
        for i, node in enumerate(path):
            block, row = divmod(base + node, PAGE_TOKENS)
            for head in range(HEADS):
                rows[:, head, i] = self._read(block, head)[:, row]
        self.append(base, rows)

    def select(self, query, head, historical_end, local_start, sink_tokens, top_pages, visible_end=None):
        """Rank complete historical pages; mandatory pages include sink/local/tail."""
        blocks = ((self.length if visible_end is None else visible_end) + PAGE_TOKENS - 1) // PAGE_TOKENS
        local_block = local_start // PAGE_TOKENS
        sink_end = min(blocks, (sink_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS)
        cold_end = min(local_block, historical_end // PAGE_TOKENS)
        if top_pages is None:
            return range(blocks)
        # Heap uses bounded scratch; score ties favor earlier positions.
        ranked = heapq.nlargest(top_pages, (
            (float(query @ self.index[b][head].astype(np.float32)), -b)
            for b in range(sink_end, cold_end)))
        return sorted(set(range(sink_end)) | {-b for _, b in ranked} |
                      set(range(max(sink_end, cold_end), blocks)))

    def summary(self):
        return {'hot_bytes': len(self.hot) * PAGE_BYTES,
                'index_bytes': sum(a.nbytes for a in self.index),
                'file_bytes': os.fstat(self.file.fileno()).st_size,
                'read_bytes': self.read_bytes, 'write_bytes': self.write_bytes,
                'page_hits': self.hits, 'nocache_enabled_slots': int(self.nocache)}


def sparse_attention(slot, q, rel, rel_proj, sinks, pos, *, sink_tokens=8,
                     local_tokens=128, top_pages=16, tree_depth=None, tree_mask=None):
    """CPU streaming softmax, including learned zero-value sink logits."""
    q = np.asarray(q, dtype=np.float32).reshape(-1, 24, DIM)
    T = len(q)
    rel = np.asarray(rel, dtype=np.float32).reshape(T, 24, 16)
    rel_proj = np.asarray(rel_proj, dtype=np.float32).reshape(1024, 16)
    sinks = np.asarray(sinks, dtype=np.float32).reshape(T, 24)
    out = np.zeros_like(q)
    base = slot.length - T
    for t in range(T):
        qp = pos + (int(tree_depth[t]) if tree_depth is not None else t)
        historical_end = base if tree_depth is not None else min(slot.length, qp + 1)
        local_start = max(0, min(historical_end, qp - local_tokens + 1))
        for head in range(HEADS):
            heads = slice(head * 3, head * 3 + 3)
            queries = q[t, heads] / math.sqrt(DIM)
            maxima = [float(sink) for sink in sinks[t, heads]]
            denominators = [1.0] * 3
            accumulators = np.zeros((3, DIM), dtype=np.float32)
            selections = [slot.select(query, head, historical_end, local_start, sink_tokens,
                                      top_pages, None if tree_depth is not None else historical_end)
                          for query in queries]
            merged = heapq.merge(*(zip(blocks, repeat(i)) for i, blocks in enumerate(selections)))

            def valid_groups():
                for block, group in groupby(merged, key=lambda item: item[0]):
                    consumers = [i for _, i in group]
                    positions = np.arange(block * PAGE_TOKENS, min(slot.length, (block + 1) * PAGE_TOKENS))
                    distances = qp - positions
                    if tree_depth is None:
                        valid = distances >= 0
                    else:
                        nodes = positions >= base
                        valid = ~nodes
                        indices = positions[nodes] - base
                        valid[nodes] = [(int(tree_mask[t]) >> int(i)) & 1 for i in indices]
                        distances[nodes] = int(tree_depth[t]) - np.asarray(tree_depth)[indices]
                    if valid.any():
                        yield block, (consumers, len(positions), valid, distances[valid])

            for _, (consumers, count, valid, distances), page in slot.read_pages(head, valid_groups()):
                keys, values = page[:, :count, :][:, valid].astype(np.float32)
                near = (distances >= 0) & (distances < 1024)
                for i in consumers:
                    scores = keys @ queries[i]
                    scores[near] += rel_proj[distances[near]] @ rel[t, head * 3 + i]
                    new_m = max(maxima[i], float(scores.max()))
                    weights = np.exp(scores - new_m)
                    factor = math.exp(maxima[i] - new_m)
                    accumulators[i] = accumulators[i] * factor + weights @ values
                    denominators[i] = denominators[i] * factor + float(weights.sum())
                    maxima[i] = new_m
            for i in range(3):
                out[t, head * 3 + i] = accumulators[i] / denominators[i]
    return out.reshape(T, 3072)


@contextmanager
def ssd_sparse_kv(model_module, *, directory=None, hot_pages=16, sink_tokens=8,
                  local_tokens=128, top_pages=16, queue_depth=1, nocache=False):
    """Opt-in fresh-cache serial reference; original sliding/conv paths stay intact.

    Scratch files live for the context. This is synchronous CPU attention, not
    a trained selector or a lookahead implementation.
    """
    if queue_depth < 1 or min(hot_pages, sink_tokens, local_tokens) < 0 or local_tokens < 1 or (top_pages is not None and top_pages < 0):
        raise ValueError('invalid sparse KV budget')
    import mlx.core as mx
    cls = model_module.Inkling2Cache
    original_update = cls.update_kv_f16
    original_spec = cls.commit_spec_verify
    original_tree = cls.commit_tree_verify
    original_clone = cls.clone
    original_attention = model_module.gqa_relpos_sinks_sdpa_fast
    stores = []

    def update(cache, slot, kv, is_sliding, *, commit=True, layer_idx=None, lm_bits=None):
        if is_sliding:
            return original_update(cache, slot, kv, is_sliding, commit=commit,
                                   layer_idx=layer_idx, lm_bits=lm_bits)
        if not cache._fast or cache.cfg.global_kv_mode != 'fp16' or lm_bits is not None or getattr(cache.cfg, 'global_kv_plan', None):
            raise ValueError('SSD KV requires fast FP16 global KV without a plan')
        slots = cache.__dict__.setdefault('_ssd_slots', {})
        if slot not in slots:
            if cache.kv_len[slot] or cache.kv_f16[slot] is not None:
                raise ValueError('SSD KV requires a fresh cache')
            slots[slot] = SSDSlot(directory, hot_pages, queue_depth, nocache)
            stores.append(slots[slot])
        store = slots[slot]
        mx.eval(kv)
        store.append(cache.kv_len[slot], np.array(kv))
        need = store.length
        cache.kv_is_sliding[slot] = False
        cache.kv_cap[slot] = 0
        if commit:
            cache.kv_len[slot] = need
        return store, need, cache.kv_start[slot], need, False, None

    def spec(cache, k_accept, block_len):
        for slot, store in getattr(cache, '_ssd_slots', {}).items():
            store.commit_path(cache._spec_base_kv_len[slot], range(k_accept), block_len)
        return original_spec(cache, k_accept, block_len)

    def tree(cache, accepted_path, block_len):
        if accepted_path == list(range(len(accepted_path))):
            return original_tree(cache, accepted_path, block_len)
        for slot, store in getattr(cache, '_ssd_slots', {}).items():
            store.commit_path(cache._spec_base_kv_len[slot], accepted_path, block_len)
        return original_tree(cache, accepted_path, block_len)

    def clone(cache):
        if getattr(cache, '_ssd_slots', None):
            raise RuntimeError('SSD reference does not support cache cloning')
        result = original_clone(cache)
        result.__dict__.pop('_ssd_slots', None)
        return result

    def attend(q, kv, rel, rel_proj, q_in, sink, T, length, start, pos, cap, sliding, **kwargs):
        if not isinstance(kv, SSDSlot):
            return original_attention(q, kv, rel, rel_proj, q_in, sink, T, length, start, pos, cap, sliding, **kwargs)
        if start != 0 or length != kv.length:
            raise ValueError('invalid SSD attention coordinates')
        # The small-T upstream kernel computes this dot in FP32.
        mx.eval(q, rel, rel_proj, q_in, sink)
        sinks = np.array(q_in).reshape(T, 2304).astype(np.float32) @ np.array(sink).reshape(24, 2304).astype(np.float32).T
        depth, mask = kwargs.get('tree_depth'), kwargs.get('tree_mask')
        if depth is not None and mask is not None:
            mx.eval(depth, mask)
            depth, mask = np.array(depth).reshape(-1), np.array(mask).reshape(-1)
        else:
            depth = mask = None
        result = sparse_attention(kv, np.array(q), np.array(rel), np.array(rel_proj), sinks, pos,
                                  sink_tokens=sink_tokens, local_tokens=local_tokens,
                                  top_pages=top_pages, tree_depth=depth, tree_mask=mask)
        return mx.array(result)

    try:
        with patch.object(cls, 'update_kv_f16', update), \
                patch.object(cls, 'commit_spec_verify', spec), \
                patch.object(cls, 'commit_tree_verify', tree), \
                patch.object(cls, 'clone', clone), \
                patch.object(model_module, 'gqa_relpos_sinks_sdpa_fast', attend):
            yield stores
    finally:
        for store in stores:
            store.close()
