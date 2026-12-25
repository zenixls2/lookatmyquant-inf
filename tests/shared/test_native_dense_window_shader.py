"""Offline tests of packed window extraction and two-token task ownership."""
import random
import unittest


def window_states(words, n, k, g):
    states = []
    for c in range(0, n, 16):
        bit0 = (n - c - 16) * k
        word, phase = divmod(bit0, 32)
        a = words[word]
        b = words[word + 1] if k != 2 or c else 0
        d = 0
        if k == 3 and phase:
            d = words[word + 2] if word + 2 < len(words) else 0
            a, b, d = ((a >> 16) | (b << 16), (b >> 16) | (d << 16), d >> 16)
        if k == 4 and c:
            d = words[word + 2]
        window = [v & 0xffffffff for v in (a, b, d)]
        for i in range(0, 16, g):
            bit = (16 - i - g) * k
            w, off = divmod(bit, 32)
            v = window[w] >> off
            if off > 20:
                v |= window[w + 1] << (32 - off)
            states.append(v & 4095)
    return states


class NativeDenseWindowTests(unittest.TestCase):
    def test_interleaved_ht3_vector_windows(self):
        rng = random.Random(321)
        n, rows = 2304, 68
        wpr = n * 3 // 32
        words = [[rng.getrandbits(32) for _ in range(wpr)] for _ in range(rows)]
        vectors = [tuple(words[r + j][w] for j in range(4))
                   for r in range(0, rows, 4) for w in range(wpr)]
        self.assertEqual(len(vectors) * 4, rows * wpr)
        for r in range(0, rows, 4):
            actual = [[None] * (n // 2) for _ in range(4)]
            for lane in range(16):
                for c in range(lane * 16, n, 16 * 16):
                    word, phase = divmod((n - c - 16) * 3, 32)
                    base = (r // 4) * wpr + word
                    a, b = vectors[base:base + 2]
                    d = (0,) * 4
                    if phase:
                        d = vectors[base + 2] if word + 2 < wpr else d
                        a, b, d = (
                            tuple(((x >> 16) | (y << 16)) & 0xffffffff for x, y in zip(a, b)),
                            tuple(((x >> 16) | (y << 16)) & 0xffffffff for x, y in zip(b, d)),
                            tuple(x >> 16 for x in d),
                        )
                    for j in range(4):
                        packed = a[j] | (b[j] << 32) | (d[j] << 64)
                        for i in range(0, 16, 2):
                            actual[j][(c + i) // 2] = (packed >> ((14 - i) * 3)) & 4095
            for j in range(4):
                self.assertEqual(actual[j], window_states(words[r + j], n, 3, 2))

    def test_trellis_all_word_phases_and_row_ends(self):
        rng = random.Random(123)
        for k, g in [(2, 4), (3, 2), (4, 1)]:
            for n in (32, 64, 128, 384, 1152, 2304, 3072):
                with self.subTest(k=k, n=n):
                    words = [rng.getrandbits(32) for _ in range(n * k // 32)]
                    packed = sum(v << (32 * i) for i, v in enumerate(words))
                    expected = [(packed >> ((n - col - g) * k)) & 4095
                                for col in range(0, n, g)]
                    self.assertEqual(window_states(words, n, k, g), expected)

    def test_fixed_trellis_branchless_lanes_and_row_ends(self):
        rng = random.Random(789)
        mask = 0xffffffff
        for n, lanes in ((2304, 16), (3072, 32)):
            for k, g in ((2, 4), (3, 2), (4, 1)):
                with self.subTest(n=n, lanes=lanes, k=k):
                    words = [rng.getrandbits(32) for _ in range(n * k // 32)]
                    expected = window_states(words, n, k, g)
                    actual = [None] * (n // g)
                    for lane in range(lanes):
                        phase = 16 * (1 - (lane & 1))
                        phase_mask = -int(phase != 0) & mask
                        for c in range(lane * 16, n, lanes * 16):
                            word = (n - c - 16) * k // 32
                            boundary_mask = -int(c != 0) & mask
                            a = words[word]
                            if k == 2:
                                b = words[word + int(c != 0)] & boundary_mask
                                d = 0
                            else:
                                b = words[word + 1]
                                d = words[word + 2 - int(c == 0)] & boundary_mask
                            if k == 3:
                                a = (a >> phase) | ((b << 16) & phase_mask)
                                b = (b >> phase) | ((d << 16) & phase_mask)
                                d = (d >> 16) & phase_mask
                            window = [v & mask for v in (a, b, d)]
                            for i in range(0, 16, g):
                                w, off = divmod((16 - i - g) * k, 32)
                                v = window[w] >> off
                                if off > 20:
                                    v |= window[w + 1] << (32 - off)
                                actual[(c + i) // g] = v & 4095
                    self.assertEqual(actual, expected)

    def test_rtr_reverse_offsets(self):
        for widths in ((2,), (2, 3), (3,), (3, 4), (4,)):
            k = sum(widths)
            for n in (64, 2304, 3072):
                bits = n * k // len(widths)
                end = bits
                for col in range(n):
                    end -= widths[col % len(widths)]
                    bit = bits - (col + 1) * k // (2 if k > 4 else 1)
                    self.assertEqual(bit, end)
                    self.assertIn(bit // 32, range(bits // 32))
                self.assertEqual(end, 0)

    def test_lm_windows(self):
        rng = random.Random(456)
        for k in (5, 6, 8):
            for n in (16, 32, 384, 1152, 2304, 3072):
                if n * k % 32:
                    continue
                words = [rng.getrandbits(32) for _ in range(n * k // 32)]
                packed = sum(v << (32 * i) for i, v in enumerate(words))
                actual = []
                for c in range(0, n, 16):
                    start, phase = divmod(c * k, 32)
                    window = words[start:start + (k + 1) // 2]
                    self.assertEqual(len(window), (k + 1) // 2)
                    for i in range(16):
                        w, off = divmod(phase + i * k, 32)
                        v = window[w] >> off
                        if off + k > 32:
                            v |= window[w + 1] << (32 - off)
                        actual.append(v & ((1 << k) - 1))
                self.assertEqual(actual, [(packed >> (i * k)) & ((1 << k) - 1)
                                          for i in range(n)])

    def test_output_ownership(self):
        for tokens in (1, 2, 3, 5, 8):
            for m in (1, 4, 65, 384, 2304):
                blocks = (m + 3) // 4
                tasks = ((tokens + 1) // 2) * blocks
                actual = []
                for hw in range(((tasks + 7) // 8) * 8):
                    if hw >= tasks:
                        continue
                    t, r = 2 * (hw // blocks), 4 * (hw % blocks)
                    for token in range(t, min(t + 2, tokens)):
                        for row in range(r, min(r + 4, m)):
                            actual.append(token * m + row)
                self.assertEqual(sorted(actual), list(range(tokens * m)))

    def test_reuse4_output_ownership(self):
        for tokens in range(2, 9):
            for m in (1, 4, 65, 384, 2304):
                blocks = (m + 3) // 4
                tasks = ((tokens + 3) // 4) * blocks
                actual = []
                for hw in range(((tasks + 7) // 8) * 8):
                    if hw >= tasks:
                        continue
                    t, r = 4 * (hw // blocks), 4 * (hw % blocks)
                    for q in range(4):
                        read_token = min(t + q, tokens - 1)
                        self.assertIn(read_token, range(tokens))
                        if t + q < tokens:
                            actual.extend((t + q) * m + row for row in range(r, min(r + 4, m)))
                self.assertEqual(sorted(actual), list(range(tokens * m)))

    def test_o_full_simd_geometry(self):
        n = 3072
        for m in (1, 4, 65, 2304):
            actual = []
            for group in range((m + 15) // 16):
                for simd in range(4):
                    r0 = group * 16 + simd * 4
                    actual.extend(range(r0, min(r0 + 4, m)))
            self.assertEqual(actual, list(range(m)))
        columns = [c + i for lane in range(32)
                   for c in range(lane * 16, n, 32 * 16)
                   for i in range(16)]
        self.assertEqual(sorted(columns), list(range(n)))

    def test_o_paired_full_simd_geometry(self):
        for tokens in range(2, 9):
            for m in (1, 4, 65, 384, 2304):
                blocks = (m + 15) // 16
                actual = []
                for group in range(blocks * ((tokens + 1) // 2)):
                    t = 2 * (group // blocks)
                    for simd in range(4):
                        r0 = (group % blocks) * 16 + simd * 4
                        for row in range(r0, min(r0 + 4, m)):
                            actual.extend(q * m + row for q in range(t, min(t + 2, tokens)))
                self.assertEqual(sorted(actual), list(range(tokens * m)))


if __name__ == "__main__":
    unittest.main()
