"""A bidirectional denoiser over future Qwen4 final-mixer vectors."""

import numpy as np


def initialize(width, depth, slots, seed):
    import mlx.core as mx

    if width not in (64, 128, 256, 512) or not 1 <= depth <= 8 or not 1 <= slots <= 7:
        raise ValueError("Unsupported denoiser dimensions")
    rng = np.random.default_rng(seed)

    def weight(m, n):
        return mx.array(
            rng.standard_normal((m, n), dtype=np.float32) / np.sqrt(np.float32(n))
        )

    p = {
        "condition": weight(width, 8192),
        "noise": weight(width, 2048),
        "position": weight(slots, width),
        "time": weight(width, 2),
        "output": weight(2048, width),
    }
    for i in range(depth):
        for name, m, n in [("qkv", 3, 1), ("attn", 1, 1), ("up", 4, 1), ("down", 1, 4)]:
            p[f"{i}.{name}"] = weight(m * width, n * width)
    return p


def norm(x):
    import mlx.core as mx

    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def predict(p, context, noisy, alpha):
    import mlx.core as mx

    b, s, _ = noisy.shape
    width = p["condition"].shape[0]
    condition = norm(context.reshape(b, 4, 2048)).reshape(b, 8192) @ p["condition"].T
    state = condition[:, None, :] + noisy @ p["noise"].T + p["position"]
    state = state + mx.stack([alpha, 1 - alpha], axis=-1) @ p["time"].T
    for i in range((len(p) - 5) // 4):
        qkv = norm(state) @ p[f"{i}.qkv"].T
        q, k, v = [
            x.reshape(b, s, width // 64, 64).transpose(0, 2, 1, 3)
            for x in mx.split(qkv, 3, axis=-1)
        ]
        a = mx.softmax((q @ k.swapaxes(-2, -1)) * 0.125, axis=-1) @ v
        state = state + a.transpose(0, 2, 1, 3).reshape(b, s, width) @ p[f"{i}.attn"].T
        u = norm(state) @ p[f"{i}.up"].T
        state = state + (u * mx.sigmoid(u)) @ p[f"{i}.down"].T
    return norm(state) @ p["output"].T


def fit_prior(context, clean):
    """Shared scalar least-squares weights per slot, fitted on training windows only."""
    x = context.reshape(-1, 4, 2048)[:, [0, 2]].transpose(0, 2, 1).reshape(-1, 2)
    y = clean.transpose(0, 2, 1).reshape(-1, clean.shape[1])
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    if not np.isfinite(w).all():
        raise ValueError("Invalid residual prior")
    return w.T.tolist()


def prior(context, weights, slots):
    import mlx.core as mx

    if weights is None:
        return 0
    if np.shape(weights) != (slots, 2) or not np.isfinite(weights).all():
        raise ValueError("Invalid residual coefficients")
    w = mx.array(weights, mx.float32)
    return (
        w[None, :, :1] * context[:, None, :2048]
        + w[None, :, 1:] * context[:, None, 4096:6144]
    )


def sample(p, context, noise, steps, residual=None):
    """Deterministic DDIM given the starting noise, from alpha=0 to clean."""
    import mlx.core as mx

    if not 1 <= steps <= 16:
        raise ValueError("Use 1 to 16 denoising steps")
    x = noise
    for i in range(steps):
        a = i / steps
        clean = predict(p, context, x, mx.full((len(x), 1), a, mx.float32))
        if i + 1 == steps:
            return (
                clean
                if residual is None
                else clean + prior(context, residual, noise.shape[1])
            )
        eps = (x - a**0.5 * clean) / (1 - a) ** 0.5
        t = (i + 1) / steps
        x = t**0.5 * clean + (1 - t) ** 0.5 * eps


def objective(p, head, context, clean, ids, eps, alpha, residual=None):
    import mlx.core as mx

    base = prior(context, residual, clean.shape[1])
    noisy = (
        mx.sqrt(alpha[..., None]) * (clean - base) + mx.sqrt(1 - alpha[..., None]) * eps
    )
    y = predict(p, context, noisy, alpha) + base
    logits = head(y.astype(mx.bfloat16)).astype(mx.float32)
    logp = mx.take_along_axis(logits, ids[..., None], axis=-1)[..., 0] - mx.logsumexp(
        logits, axis=-1
    )
    # Factorized surrogate. A token earns prefix credit only if every earlier slot matches.
    credit = mx.exp(mx.cumsum(logp, axis=-1))
    weight = 1 / (1 + mx.arange(ids.shape[1], dtype=mx.float32))
    return -mx.mean(logp * weight + credit) + 0.25 * mx.mean((y - clean) ** 2)
