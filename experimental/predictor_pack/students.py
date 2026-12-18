"""Differentiable short-context draft networks in native checkpoint layout."""

import mlx.core as mx


def initialize(kind, seed):
    """Generate all weights from geometry alone, including the routed expert banks."""
    mx.random.seed(seed)
    p = {}

    def add(name, *shape, value=None, std=None):
        if value is not None:
            x = mx.full(shape, value, dtype=mx.bfloat16)
        else:
            x = mx.random.normal(
                shape, dtype=mx.bfloat16, scale=std or shape[-1] ** -0.5
            )
        mx.eval(x)
        p[name] = x

    def linear(name, out, inp):
        add(name + ".weight", out, inp)

    def attention(prefix, h, d, q, k, gate=False):
        for side, size in zip("qkv", (q * (2 if gate else 1), k, k)):
            linear(prefix + side + "_proj", size * d, h)
        linear(prefix + "o_proj", h, q * d)
        for side in "qk":
            add(prefix + side + "_norm.weight", d, value=0 if gate else 1)

    def mlp(prefix, h, f):
        for side in ("gate", "up"):
            linear(prefix + side + "_proj", f, h)
        linear(prefix + "down_proj", h, f)

    if kind == "mtp":
        h = 2048
        for name, size in (("embedding", h), ("hidden", 4 * h)):
            add("mtp.pre_fc_norm_" + name + ".weight", size, value=0)
            linear("mtp.fc_" + name, h, h)
        layer = "mtp.layers.0."
        for name in (
            layer + "attn_hyper_connection.",
            layer + "mlp_hyper_connection.",
            "mtp.hyper_connection_mixer.",
        ):
            add(name + "hc_norm.weight", 4 * h, value=0)
            linear(name + "input_mix_weight_down", 256, 4 * h)
            linear(name + "input_mix_weight_up", 4 * h, 256)
            if name.startswith(layer):
                linear(name + "block_inject_weight", 4, 4 * h)
        attention(layer + "self_attn.", h, 256, 16, 2, True)
        idx = layer + "self_attn.indexer."
        linear(idx + "index_qk_proj", 640, h)
        for side in "qk":
            add(idx + side + "_layernorm.weight", 128, value=0)
        m = layer + "mlp."
        mlp(m + "shared_expert.", h, 512)
        linear(m + "shared_expert_gate", 1, h)
        linear(m + "gate", 256, h)
        for i in range(256):
            add(m + f"experts.gate_up_proj.{i}", 1024, h)
            add(m + f"experts.down_proj.{i}", h, 512)
        return p

    ds = kind == "dspark"
    if not ds and kind != "dflash2":
        raise ValueError(kind)
    h = 2304
    add("norm.weight", h, value=1)
    if ds:
        add("fuse_weight", 4, 4, std=0.02)
        add("mask_embed", h, std=0.02)
        m = "markov_head."
        add(m + "dflare_norm.weight", h, value=1)
        linear(m + "markov_w1", 201024, 256)
        for key, rows, cols in (("rnn_proj", 768, 5120), ("hidden_out", h, 256)):
            linear(m + key, rows, cols)
            add(m + key + ".bias", rows, value=0)
    else:
        linear("fc", h, h * 4)
        add("hidden_norm.weight", h, value=1)
        linear("candidate_selector.hidden_projection", 256, h)
        for code in ("predecessor", "successor"):
            add("candidate_selector." + code + "_codebook", 201024, 256, std=0.1)
    for i in range(3 if ds else 5):
        layer = f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            add(layer + name + ".weight", h, value=1)
        attention(layer + "self_attn.", h, 128, 24 if ds else 32, 8)
        mlp(layer + "mlp.", h, 9216 if ds else 6912)
        if ds:
            add(layer + "dflare_norm.weight", h, value=1)
            add(layer + "self_attn.k_norm_ctx.weight", 128, value=1)
            for side in "kv":
                linear(layer + "self_attn." + side + "_proj_ctx", 1024, h)
        else:
            for c in ("attention_conv.", "mlp_conv."):
                k = layer + c + "base_kernel"
                p[k] = mx.broadcast_to(
                    mx.array([1, 0], mx.bfloat16)[None, :, None], (2, 2, h)
                )
                add(layer + c + "kernel_projection.weight", 576, h, std=0.001)
    return p


def rms(x, weight):
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6) * weight.astype(
        mx.float32
    )


def silu(x):
    return x * mx.sigmoid(x)


def dot(x, w):
    return (x.astype(mx.bfloat16) @ w.T).astype(mx.float32)


def attn(q, k, v, base, offset, causal=False):
    d = q.shape[-1]

    def rope(x, start):
        return mx.fast.rope(
            x.transpose(1, 0, 2)[None],
            64 if causal else d,
            traditional=False,
            base=base,
            scale=1.0,
            offset=start,
        )

    # Explicit short attention keeps gradients available for small blocks.
    kv = k.shape[1]
    query = rope(q, offset).reshape(kv, -1, len(q), d)
    key = rope(k, 1 if causal else 0).reshape(kv, 1, len(k), d)
    scores = (query @ key.swapaxes(-1, -2)) * (d**-0.5)
    if causal:
        scores = mx.where(
            mx.arange(len(k))[None, :] <= mx.arange(len(q))[:, None], scores, -mx.inf
        )
    y = mx.softmax(scores, axis=-1) @ v.transpose(1, 0, 2)[:, None]
    return y.reshape(-1, len(q), d).transpose(1, 0, 2).reshape(len(q), -1)


def mtp(p, data, start, length, selection=None):
    # The target residual at t and the embedding at t+1 predict the
    # target residual at t+1. No teacher value from that step enters the draft.
    def lin(x, key):
        return dot(x, p[key + ".weight"])

    def norm(x, key):
        return rms(x, 1 + p[key + ".weight"].reshape(-1, x.shape[-1]))

    def mix(h, key):
        z = norm(h, key + "hc_norm").reshape(-1, 8192)
        b = silu(lin(z, key + "input_mix_weight_down") / 4)
        y = (
            (z * mx.sigmoid(lin(b, key + "input_mix_weight_up")))
            .reshape(-1, 4, 2048)
            .mean(1)
        )
        if key == "mtp.hyper_connection_mixer.":
            return y
        return y, 2 * mx.sigmoid(lin(z, key + "block_inject_weight") / 4)[:, :, None]

    e = data["embed"][start + 1 : start + length + 1]
    x = data["wide"][start : start + length].reshape(-1, 4, 2048)
    h = lin(norm(x, "mtp.pre_fc_norm_hidden"), "mtp.fc_hidden")
    h = h + lin(norm(e, "mtp.pre_fc_norm_embedding"), "mtp.fc_embedding")[:, None]
    layer = "mtp.layers.0."
    z, inj = mix(h, layer + "attn_hyper_connection.")
    a = layer + "self_attn."
    q, gate = mx.split(lin(z, a + "q_proj").reshape(-1, 16, 512), 2, axis=-1)
    k = lin(z, a + "k_proj").reshape(-1, 2, 256)
    v = lin(z, a + "v_proj").reshape(-1, 2, 256)
    y = attn(norm(q, a + "q_norm"), norm(k, a + "k_norm"), v, 1e7, 1, True)
    h = h + inj * lin(y * mx.sigmoid(gate.reshape(-1, 4096)), a + "o_proj")[:, None]
    z, inj = mix(h, layer + "mlp_hyper_connection.")
    m = layer + "mlp."
    router = lin(z, m + "gate")
    if selection is None:
        return mx.argpartition(-router, kth=7, axis=-1)[:, :8]
    ids, local = selection
    prob = mx.softmax(mx.take_along_axis(router, ids, axis=-1), axis=-1)

    def routed(x, key):
        w = p[m + "experts." + key + "_proj"]
        return mx.gather_mm(
            x.astype(mx.bfloat16), w.swapaxes(-1, -2), rhs_indices=local
        ).astype(mx.float32)

    gu = routed(z[:, None, None, :], "gate_up")
    g, u = mx.split(gu, 2, axis=-1)
    out = routed(silu(g) * u, "down").squeeze(2)
    s = m + "shared_expert."
    shared = lin(silu(lin(z, s + "gate_proj")) * lin(z, s + "up_proj"), s + "down_proj")
    y = shared * mx.sigmoid(lin(z, m + "shared_expert_gate")) + (
        out * prob[:, :, None]
    ).sum(1)
    h = h + inj * y[:, None]
    final = mix(h, "mtp.hyper_connection_mixer.")
    end = start + length + 1
    return similarity(final, data["hidden"][start + 1 : end]) + 0.25 * similarity(
        h.reshape(-1, 8192), data["wide"][start + 1 : end]
    )


def similarity(a, b):
    def unit(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-8)

    return mx.mean(mx.square(unit(a) - unit(b)))


def inkling(p, data, pos, ds):
    """Block starts at the anchor. Only teacher taps before that anchor enter attention."""
    h = 2304
    taps = data["taps"][:pos]
    prev = data["ids"][pos : pos + 7]

    def lin(x, name):
        return dot(x, p[name + ".weight"])

    def norm(x, name):
        return rms(x, p[name + ".weight"])

    def context(i, name):
        weights = mx.softmax(p["fuse_weight"][i].astype(mx.float32))
        return norm((taps * weights[None, :, None]).sum(1), name)

    def conv(x, key, side, delta):
        if ds:
            return x
        kernel = p[key + "base_kernel"][side] + mx.repeat(delta[:, side], 16, axis=-1)
        lag = mx.concatenate([mx.zeros_like(x[:1]), x[:-1]])
        return x * kernel[:, 0] + lag * kernel[:, 1]

    mask = p["mask_embed"] if ds else data["mask"]
    x = mx.concatenate([data["embed"][pos : pos + 1], mx.broadcast_to(mask, (7, h))])
    if not ds:
        ctx = norm(lin(taps.reshape(pos, -1), "fc"), "hidden_norm")
    for i in range(3 if ds else 5):
        layer = f"layers.{i}."
        if ds:
            ctx = context(i, layer + "dflare_norm")
        for part in ("attention", "mlp"):
            attention = part == "attention"
            z = norm(
                x,
                layer
                + ("input_layernorm" if attention else "post_attention_layernorm"),
            )
            c = layer + part + "_conv."
            delta = (
                None if ds else lin(z, c + "kernel_projection").reshape(8, 2, 2, 144)
            )
            z = conv(z, c, 0, delta)
            if attention:
                a = layer + "self_attn."
                q = norm(lin(z, a + "q_proj").reshape(8, -1, 128), a + "q_norm")
                k = norm(lin(z, a + "k_proj").reshape(8, 8, 128), a + "k_norm")
                suffix = "_ctx" if ds else ""
                kc = norm(
                    lin(ctx, a + "k_proj" + suffix).reshape(pos, 8, 128),
                    a + "k_norm" + suffix,
                )
                vc = lin(ctx, a + "v_proj" + suffix)
                v = mx.concatenate([vc, lin(z, a + "v_proj")]).reshape(-1, 8, 128)
                y = lin(
                    attn(q, mx.concatenate([kc, k]), v, 1e6 if ds else 1e4, pos),
                    a + "o_proj",
                )
            else:
                m = layer + "mlp."
                y = lin(
                    silu(lin(z, m + "gate_proj")) * lin(z, m + "up_proj"),
                    m + "down_proj",
                )
            x = x + conv(y, c, 1, delta)
    hidden = norm(x, "norm")[1:]
    # Block position 1 predicts the token following the anchor, so its
    # hidden-state target is the teacher's final activation at the anchor.
    target = data["hidden"][pos : pos + 7]
    if ds:
        m = "markov_head."
        f = context(3, m + "dflare_norm")[-1:]
        state = mx.zeros((1, 256))
        rows = []
        previous = p[m + "markov_w1.weight"][prev]
        for j in range(7):
            u = mx.concatenate(
                [state, previous[j : j + 1], hidden[j : j + 1], f], axis=1
            )
            gate, cand, out = mx.split(
                lin(u, m + "rnn_proj") + p[m + "rnn_proj.bias"], 3, axis=1
            )
            gate = mx.sigmoid(gate)
            state = gate * state + (1 - gate) * mx.tanh(cand)
            rows.append(
                hidden[j : j + 1]
                + lin(mx.tanh(out), m + "hidden_out")
                + p[m + "hidden_out.bias"]
            )
        return similarity(mx.concatenate(rows), target) + 0.1 * similarity(
            hidden, target
        )

    # Contrastive selector auxiliary loss using the frozen teacher's top 16.
    # Teacher scores are labels only. They never enter a student layer.
    c = "candidate_selector."
    idx = data["candidates"][pos : pos + 7]
    pred = lin(hidden, c + "hidden_projection") * p[c + "predecessor_codebook"][prev]
    logits = (pred[:, None] * p[c + "successor_codebook"][idx]).sum(-1)
    prob = mx.softmax(data["scores"][pos : pos + 7], axis=-1)
    return similarity(hidden, target) + 0.1 * mx.mean(
        mx.logsumexp(logits, axis=-1) - (prob * logits).sum(-1)
    )
