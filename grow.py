import numpy as np

# Width growth on a flat {name: np.ndarray} Qwen3 weight dict (Linear weights are (out, in)).
# The residual stream is copied k times; every matrix that reads it gets W/k per copy plus
# noise that sums to zero across copies, so W'[x; x] = W x exactly while the copies can diverge.


def zero_sum_noise(rng, shape, k, scale):
    n = rng.standard_normal((k,) + shape).astype(np.float32) * scale
    return n - n.mean(axis=0, keepdims=True)


def read_dup(rng, W, k, eps):
    noise = zero_sum_noise(rng, W.shape, k, eps * W.std())
    return np.concatenate([W / k + noise[j] for j in range(k)], axis=1)


def write_dup(W, k):
    return np.concatenate([W] * k, axis=0)


def head_dup_rows(W, k):
    return np.concatenate([W] * k, axis=0)


def ffn_clone(rng, gate, up, down, F_new, eps, counts=None):
    F = gate.shape[0]
    if counts is None:
        counts = np.full(F, F_new // F)
        counts[rng.choice(F, F_new - counts.sum(), replace=False)] += 1
    idx = np.repeat(np.arange(F), counts)
    new_down = np.empty((down.shape[0], F_new), np.float32)
    pos = 0
    for i, c in enumerate(counts):
        noise = zero_sum_noise(rng, (down.shape[0],), c, eps * down.std()) if c > 1 else np.zeros((1, down.shape[0]), np.float32)
        new_down[:, pos:pos + c] = down[:, i:i + 1] / c + noise.T
        pos += c
    return gate[idx], up[idx], new_down, idx


def allocate(scores, F_new):
    F = len(scores)
    share = scores / scores.sum() * (F_new - F)
    extra = np.floor(share).astype(int)
    extra[np.argsort(-(share - extra))[: F_new - F - extra.sum()]] += 1
    return 1 + extra


def ffn_split(rng, gate, up, down, F_new, eps, scores):
    counts = allocate(scores, F_new)
    g, u, d, idx = ffn_clone(rng, gate, up, down, F_new, 0.0, counts)
    pos = 0
    for c in counts:
        if c > 1:
            g[pos:pos + c] += zero_sum_noise(rng, g.shape[1:], c, eps * gate.std())
            u[pos:pos + c] += zero_sum_noise(rng, u.shape[1:], c, eps * up.std())
        pos += c
    return g, u, d, counts


def silu(x):
    return x / (1 + np.exp(-x))


def ffn_act(h, gate, up):
    return silu(h @ gate.T) * (h @ up.T)


def correlation_order(A):
    corr = np.nan_to_num(np.corrcoef(A.T))
    order, seen = [0], np.zeros(len(corr), bool)
    seen[0] = True
    for _ in range(len(corr) - 1):
        row = np.where(seen, -np.inf, corr[order[-1]])
        nxt = int(np.argmax(row))
        order.append(nxt)
        seen[nxt] = True
    return np.array(order)


def ffn_interp(gate, up, down, F_new, h, ridge=1e-2):
    A = ffn_act(h, gate, up).astype(np.float32)
    order = correlation_order(A)
    F = len(order)
    per_gap = np.full(F - 1, (F_new - F) // (F - 1))
    per_gap[: (F_new - F) - per_gap.sum()] += 1
    g_new, u_new, d_new = [], [], []
    for gap, m in enumerate(per_gap):
        a, b = order[gap], order[gap + 1]
        for j in range(1, m + 1):
            t = j / (m + 1)
            g_new.append((1 - t) * gate[a] + t * gate[b])
            u_new.append((1 - t) * up[a] + t * up[b])
            d_new.append((1 - t) * down[:, a] + t * down[:, b])
    G = np.concatenate([gate, np.array(g_new)])
    U = np.concatenate([up, np.array(u_new)])
    X0 = np.concatenate([down.T, np.array(d_new)]).astype(np.float64) * (F / F_new)
    A_all = ffn_act(h, G, U).astype(np.float32)
    Y = A @ down.T.astype(np.float32)
    del A
    gram = (A_all.T @ A_all).astype(np.float64)
    lam = ridge * np.trace(gram) / len(gram)
    gram[np.diag_indices_from(gram)] += lam
    X = np.linalg.solve(gram, (A_all.T @ Y).astype(np.float64) + lam * X0)
    return G.astype(np.float32), U.astype(np.float32), X.T.astype(np.float32), order


def grow(w, cs, cb, method, seed=0, eps=1e-2, calib=None, scores=None, emit=lambda a: a):
    rng = np.random.default_rng(seed)
    k = cb["hidden_size"] // cs["hidden_size"]
    assert cb["hidden_size"] == k * cs["hidden_size"]
    assert cb["num_attention_heads"] == k * cs["num_attention_heads"]
    assert cb["num_key_value_heads"] == k * cs["num_key_value_heads"]
    assert cb["head_dim"] == cs["head_dim"] and cb["num_hidden_layers"] == cs["num_hidden_layers"]
    F_new = cb["intermediate_size"]
    out = {}
    for name in list(w.keys()):
        if name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            continue
        W = w[name].astype(np.float32)
        if name.endswith("embed_tokens.weight"):
            out[name] = emit(np.concatenate([W] * k, axis=1))
        elif name == "lm_head.weight":
            out[name] = emit(read_dup(rng, W, k, eps))
        elif name.endswith("layernorm.weight") or name == "model.norm.weight":
            out[name] = emit(np.concatenate([W] * k))
        elif name.endswith(("q_norm.weight", "k_norm.weight")):
            out[name] = emit(W)
        elif name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
            out[name] = emit(read_dup(rng, head_dup_rows(W, k), k, eps))
        elif name.endswith("o_proj.weight"):
            out[name] = emit(write_dup(read_dup(rng, W, k, eps), k))
        else:
            raise KeyError(name)
    info = {}
    for layer in range(cs["num_hidden_layers"]):
        p = f"model.layers.{layer}.mlp."
        gate, up, down = (w[p + n + "_proj.weight"].astype(np.float32) for n in ("gate", "up", "down"))
        if method == "clone":
            g, u, d, _ = ffn_clone(rng, gate, up, down, F_new, eps)
        elif method == "split":
            assert scores is not None
            g, u, d, counts = ffn_split(rng, gate, up, down, F_new, eps, scores[layer])
            info[layer] = {"max_copies": int(counts.max()), "copied_neurons": int((counts > 1).sum())}
        elif method == "interp":
            assert calib is not None
            g, u, d, _ = ffn_interp(gate, up, down, F_new, calib[layer])
        else:
            raise ValueError(method)
        out[p + "gate_proj.weight"] = emit(read_dup(rng, g, k, eps))
        out[p + "up_proj.weight"] = emit(read_dup(rng, u, k, eps))
        out[p + "down_proj.weight"] = emit(write_dup(d, k))
    return out, info
