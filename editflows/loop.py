r"""What the grammar says about deleting letters from a correct sequence, for the loop study
(`scripts/loop_study.py`, `notebooks/loop-optimization.ipynb`): the flow is fed its own output again and again.

* `window_logp`, `score` - the log-probability of every letter given the two before it; length, forbidden
  windows and log-likelihood of a sequence;
* `removal_gain` - the change of the log-likelihood when one letter is taken out ($-\infty$ if that breaks a
  rule); `letter_rank` - is a letter the most likely (1) ... least likely (5) one its context allows;
* `best_subsequences` - the most likely grammatical subsequence for every number of deletions: the yardstick for
  "optimising by deletion";
* `count_prior`, `count_posterior`, `count_sample` - the exact posterior of the coupling when the number of
  insertions $K$ is not given: what a perfectly informed model reads in a sequence. `ExtendedCoupling` inserts
  $K = \operatorname{round}(n_1 (1 / f - 1))$ letters with $f \sim U(0.5, 0.99)$, so every source has at least
  $\operatorname{round}(0.0101\, n_1)$ insertions, and a perfectly informed model knows that.

The posterior. For a source $x$ and a set of positions called insertions, with $y$ the remaining letters and
$c_g$ the number of insertions in gap $g$,

$$P(x, \text{mask} \mid n_1, K) = P_\text{chain}(y)\; 20^{-K}\; \frac{K!}{\prod_g c_g!}\; (n_1 + 1)^{-K},$$

because the coupling throws its $K$ letters into the $n_1 + 1$ gaps independently and uniformly. The forward
pass below sums $P_\text{chain}(y)\, 20^{-K} \prod_g 1 / c_g!$ over all masks with exactly $k$ insertions, for
every $k$ at once; the hidden state is (insertions so far, insertions in the current gap, last two originals).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

GAP_CAP = 3  # insertions per gap that are counted exactly (more than that never matters for a clean sequence)


# ---- likelihood of a sequence and of a removal -------------------------------------------------------------------


def window_logp(seq: np.ndarray, P: np.ndarray) -> np.ndarray:
    """log P(letter | the two letters before it) for every letter: 0 for the first two, -inf in a forbidden window."""
    seq = np.asarray(seq, dtype=np.int64)
    out = np.zeros(len(seq))
    if len(seq) > 2:
        with np.errstate(divide="ignore"):
            out[2:] = np.log(P[seq[:-2], seq[1:-1], seq[2:]])
    return out


def score(seq: np.ndarray, P: np.ndarray) -> dict:
    """Length, number of forbidden windows and log-likelihood (natural log, summed over the allowed windows; the
    two free letters at the start are left out). With a forbidden window the true likelihood is zero."""
    logp = window_logp(seq, P)
    bad = np.isneginf(logp)
    return {"length": len(logp), "violations": int(bad.sum()), "loglik": float(logp[~bad].sum())}


def removal_gain(seq: np.ndarray, P: np.ndarray) -> np.ndarray:
    """log-likelihood without letter i minus log-likelihood with it, for every i; -inf if the removal creates a
    forbidden window. For sequences without forbidden windows. The first and the last letter can always go."""
    seq = np.asarray(seq, dtype=np.int64)
    n = len(seq)
    logp = np.concatenate([window_logp(seq, P), [0.0, 0.0]])
    i = np.arange(n)
    old = logp[i] + logp[i + 1] + logp[i + 2]  # the windows that end in i, i + 1, i + 2
    new = np.zeros(n)
    with np.errstate(divide="ignore"):
        a = i[(i >= 2) & (i + 1 < n)]  # the new window (i - 2, i - 1, i + 1)
        new[a] += np.log(P[seq[a - 2], seq[a - 1], seq[a + 1]])
        b = i[(i >= 1) & (i + 2 < n)]  # the new window (i - 1, i + 1, i + 2)
        new[b] += np.log(P[seq[b - 1], seq[b + 1], seq[b + 2]])
    return new - old


def letter_rank(seq: np.ndarray, P: np.ndarray) -> np.ndarray:
    """1 if the letter is the most likely one after the two letters before it, ... 5 for the least likely allowed
    one; 0 for the first two letters and for letters in a forbidden window."""
    seq = np.asarray(seq, dtype=np.int64)
    out = np.zeros(len(seq), dtype=np.int8)
    if len(seq) > 2:
        rows = P[seq[:-2], seq[1:-1]]
        p = rows[np.arange(len(seq) - 2), seq[2:]]
        out[2:] = np.where(p > 0, 1 + (rows > p[:, None]).sum(1), 0)
    return out


@njit(cache=True)
def _best(seq, logP, D):
    n_seq, n = len(seq), logP.shape[0]
    NEG = -1e300
    one = np.full((D + 1, n), NEG)  # one letter kept so far
    two = np.full((D + 1, n, n), NEG)  # the last two kept letters
    one_next, two_next = one.copy(), two.copy()
    for i in range(n_seq):
        c = seq[i]
        one_next[:] = NEG
        two_next[:] = NEG
        for d in range(min(i, D) + 1):
            for a in range(n):
                v = one[d, a]
                if v > NEG:
                    if d < D and v > one_next[d + 1, a]:
                        one_next[d + 1, a] = v
                    if v > two_next[d, a, c]:
                        two_next[d, a, c] = v
                for b in range(n):
                    v = two[d, a, b]
                    if v > NEG:
                        if d < D and v > two_next[d + 1, a, b]:
                            two_next[d + 1, a, b] = v
                        step = logP[a, b, c]
                        if step > NEG and v + step > two_next[d, b, c]:
                            two_next[d, b, c] = v + step
        if i <= D and one_next[i, c] < 0.0:
            one_next[i, c] = 0.0  # the first letter that is kept, after i deletions
        one, one_next = one_next, one
        two, two_next = two_next, two
    out = np.full(D + 1, NEG)
    for d in range(D + 1):
        for a in range(n):
            for b in range(n):
                if two[d, a, b] > out[d]:
                    out[d] = two[d, a, b]
    return out


def best_subsequences(seq: np.ndarray, P: np.ndarray, max_deleted: int) -> np.ndarray:
    """out[d] = the largest log-likelihood (as in `score`) of a subsequence without forbidden windows that lacks
    exactly d letters, for d = 0 ... max_deleted; -inf if there is none."""
    with np.errstate(divide="ignore"):
        logP = np.where(P > 0, np.log(P), -1e300)
    best = _best(np.asarray(seq, dtype=np.int64), logP, min(max_deleted, len(seq) - 2))
    out = np.full(max_deleted + 1, -np.inf)
    out[: len(best)] = np.where(best > -1e299, best, -np.inf)
    return out


# ---- the posterior when the number of insertions is not given -----------------------------------------------------


def count_prior(length: int, k_max: int, fraction: tuple[float, float] = (0.5, 0.99), n1_range=None) -> np.ndarray:
    """P(K = k and n_1 = length - k) up to a constant, for k = 0 ... k_max: the coupling inserts
    K = round(n_1 (1 / f - 1)) letters with f uniform over `fraction`, and the target length n_1 is uniform over
    `n1_range` (None: any length)."""
    lo, hi = fraction
    out = np.zeros(k_max + 1)
    for k in range(k_max + 1):
        n1 = length - k
        if n1 < 1 or (n1_range is not None and not n1_range[0] <= n1 <= n1_range[1]):
            continue
        upper = 1.0 if k == 0 else n1 / (n1 + k - 0.5)
        out[k] = max(0.0, min(upper, hi) - max(n1 / (n1 + k + 0.5), lo))
    return out


@njit(cache=True)
def _count_forward(seq, P, M, J):
    """Messages before every token: F0[i, m, j] (no original yet), F1[i, m, j, a], FA[i, m, j, a, b] for m
    insertions so far, j of them in the current gap; `scale[i]` is the log of the factor taken out of them."""
    n_seq, n = len(seq), P.shape[0]
    F0 = np.zeros((n_seq + 1, M + 1, J + 1))
    F1 = np.zeros((n_seq + 1, M + 1, J + 1, n))
    FA = np.zeros((n_seq + 1, M + 1, J + 1, n, n))
    scale = np.zeros(n_seq + 1)
    F0[0, 0, 0] = 1.0
    for i in range(n_seq):
        c = seq[i]
        for m in range(M + 1):
            for j in range(min(m, J) + 1):
                jj = min(j + 1, J)
                w = 1.0 / (n * (j + 1))  # one more insertion in this gap: a uniform letter and the 1 / c! of the gap
                v = F0[i, m, j]
                if v > 0:
                    if m < M:
                        F0[i + 1, m + 1, jj] += v * w
                    F1[i + 1, m, 0, c] += v / n
                for a in range(n):
                    v = F1[i, m, j, a]
                    if v > 0:
                        if m < M:
                            F1[i + 1, m + 1, jj, a] += v * w
                        FA[i + 1, m, 0, a, c] += v / n
                    for b in range(n):
                        v = FA[i, m, j, a, b]
                        if v > 0:
                            if m < M:
                                FA[i + 1, m + 1, jj, a, b] += v * w
                            p = P[a, b, c]
                            if p > 0:
                                FA[i + 1, m, 0, b, c] += v * p
        top = max(F0[i + 1].max(), F1[i + 1].max(), FA[i + 1].max())
        if top <= 0:
            scale[i + 1 :] = -np.inf
            break
        F0[i + 1] /= top
        F1[i + 1] /= top
        FA[i + 1] /= top
        scale[i + 1] = scale[i] + np.log(top)
    return F0, F1, FA, scale


@njit(cache=True)
def _log_z(F0, F1, FA, scale):
    n_seq, M = F0.shape[0] - 1, F0.shape[1] - 1
    out = np.full(M + 1, -np.inf)
    for k in range(M + 1):
        z = F0[n_seq, k].sum() + F1[n_seq, k].sum() + FA[n_seq, k].sum()
        if z > 0:
            out[k] = np.log(z) + scale[n_seq]
    return out


@njit(cache=True)
def _count_backward(seq, P, F0, F1, FA, scale, log_z):
    """marg[k, i] = P(token i is an insertion | the sequence has exactly k insertions)."""
    n_seq, n = len(seq), P.shape[0]
    M, J = F0.shape[1] - 1, F0.shape[2] - 1
    B0 = np.zeros((M + 1, J + 1))  # weight of the rest of the sequence with exactly r more insertions
    B1 = np.zeros((M + 1, J + 1, n))
    BA = np.zeros((M + 1, J + 1, n, n))
    B0[0] = 1.0
    B1[0] = 1.0
    BA[0] = 1.0
    N0, N1, NA = B0.copy(), B1.copy(), BA.copy()
    b_scale = 0.0
    marg = np.zeros((M + 1, n_seq))
    for i in range(n_seq - 1, -1, -1):
        c = seq[i]
        for m in range(M):
            for j in range(min(m, J) + 1):
                jj = min(j + 1, J)
                w = 1.0 / (n * (j + 1))
                v = F0[i, m, j]
                if v > 0:
                    for r in range(M - m):
                        marg[m + 1 + r, i] += v * w * B0[r, jj]
                for a in range(n):
                    v = F1[i, m, j, a]
                    if v > 0:
                        for r in range(M - m):
                            marg[m + 1 + r, i] += v * w * B1[r, jj, a]
                    for b in range(n):
                        v = FA[i, m, j, a, b]
                        if v > 0:
                            for r in range(M - m):
                                marg[m + 1 + r, i] += v * w * BA[r, jj, a, b]
        for k in range(M + 1):
            marg[k, i] = marg[k, i] * np.exp(scale[i] + b_scale - log_z[k]) if log_z[k] > -np.inf else 0.0
        top = 0.0
        for r in range(M + 1):
            for j in range(J + 1):
                jj = min(j + 1, J)
                w = 1.0 / (n * (j + 1))
                N0[r, j] = (w * B0[r - 1, jj] if r > 0 else 0.0) + B1[r, 0, c] / n
                top = max(top, N0[r, j])
                for a in range(n):
                    N1[r, j, a] = (w * B1[r - 1, jj, a] if r > 0 else 0.0) + BA[r, 0, a, c] / n
                    top = max(top, N1[r, j, a])
                    for b in range(n):
                        NA[r, j, a, b] = (w * BA[r - 1, jj, a, b] if r > 0 else 0.0) + P[a, b, c] * BA[r, 0, b, c]
                        top = max(top, NA[r, j, a, b])
        B0, N0 = N0 / top, B0
        B1, N1 = N1 / top, B1
        BA, NA = NA / top, BA
        b_scale += np.log(top)
    return marg


@njit(cache=True)
def _pick(weights, k, u):
    total = 0.0
    for i in range(k):
        total += weights[i]
    target = u * total
    acc = 0.0
    for i in range(k):
        acc += weights[i]
        if acc >= target and weights[i] > 0:
            return i
    for i in range(k - 1, -1, -1):
        if weights[i] > 0:
            return i
    return 0


@njit(cache=True)
def _count_draw(seq, P, k, F0, F1, FA, uniforms):
    """One joint sample of the insertion mask among the masks with exactly k insertions."""
    n_seq, n = len(seq), P.shape[0]
    J = F0.shape[2] - 1
    out = np.zeros(n_seq, dtype=np.bool_)
    block = 1 + n + n * n
    cand = np.zeros(max((J + 1) * block, 2))
    at = 0
    for j in range(J + 1):
        cand[at] = F0[n_seq, k, j]
        at += 1
        for a in range(n):
            cand[at] = F1[n_seq, k, j, a]
            at += 1
        for a in range(n):
            for b in range(n):
                cand[at] = FA[n_seq, k, j, a, b]
                at += 1
    pick = _pick(cand, at, uniforms[n_seq])
    j, r = pick // block, pick % block
    kind, a, b = 0, 0, 0
    if r > n:
        kind, a, b = 2, (r - 1 - n) // n, (r - 1 - n) % n
    elif r > 0:
        kind, a = 1, r - 1
    m = k
    for i in range(n_seq - 1, -1, -1):
        c = seq[i]
        if j > 0:  # the token was an insertion
            out[i] = True
            if j == J:  # the count before it was J - 1, or it already sat at the cap
                for q, jp in enumerate((J - 1, J)):
                    v = F0[i, m - 1, jp] if kind == 0 else (F1[i, m - 1, jp, a] if kind == 1 else FA[i, m - 1, jp, a, b])
                    cand[q] = v / (jp + 1)
                j = J - 1 if _pick(cand, 2, uniforms[i]) == 0 else J
            else:
                j -= 1
            m -= 1
        elif kind == 1:  # the first original
            for jp in range(J + 1):
                cand[jp] = F0[i, m, jp]
            j = _pick(cand, J + 1, uniforms[i])
            kind = 0
        elif kind == 2:  # an original after the context (a', a), or the second original
            q = 0
            for jp in range(J + 1):
                cand[q] = F1[i, m, jp, a] / n
                q += 1
            for ap in range(n):
                p = P[ap, a, c]
                for jp in range(J + 1):
                    cand[q] = FA[i, m, jp, ap, a] * p
                    q += 1
            which = _pick(cand, q, uniforms[i])
            if which <= J:
                kind, j = 1, which
            else:
                which -= J + 1
                b = a
                a = which // (J + 1)
                j = which % (J + 1)
    return out


def _range_of_k(length: int, extra: int, n1_range) -> tuple[int, np.ndarray]:
    """The smallest K the prior allows for this length, and the prior for K up to `extra` more than that."""
    wide = count_prior(length, min(length, 80), n1_range=n1_range)
    if not wide.any():
        raise ValueError(f"no number of insertions is possible for a source of {length} letters")
    k_low = int(np.argmax(wide > 0))
    return k_low, wide[: k_low + extra + 1]


def _posterior_of_k(length: int, log_z: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """P(K = k | sequence) from the forward sums: P(x | k) = Z_k k! (n_1 + 1)^(-k) with n_1 = length - k."""
    k = np.arange(len(log_z))
    with np.errstate(divide="ignore"):
        logw = log_z + np.array([math.lgamma(v + 1) for v in k]) - k * np.log(length - k + 1.0) + np.log(prior)
    if not np.isfinite(logw).any():
        raise ValueError("the sequence cannot be explained with this many insertions")
    w = np.exp(logw - logw[np.isfinite(logw)].max())
    return w / w.sum()


def count_posterior(seq: np.ndarray, P: np.ndarray, *, extra: int = 4, n1_range=None) -> dict:
    """What a perfectly informed model reads in `seq` when it knows the coupling but not the number of insertions:
    `p_k[k]` = P(K = k | sequence) and `q[i]` = P(letter i is an insertion | sequence). K runs up to `extra` more
    than the smallest number the coupling makes for this length (`k_low`)."""
    seq = np.asarray(seq, dtype=np.int64)
    k_low, prior = _range_of_k(len(seq), extra, n1_range)
    M = len(prior) - 1
    F0, F1, FA, scale = _count_forward(seq, P, M, min(M, GAP_CAP))
    log_z = _log_z(F0, F1, FA, scale)
    p_k = _posterior_of_k(len(seq), log_z, prior)
    marg = _count_backward(seq, P, F0, F1, FA, scale, log_z)
    return {"k_low": k_low, "p_k": p_k, "q": p_k @ marg, "expected_k": float(p_k @ np.arange(M + 1))}


def count_sample(seq: np.ndarray, P: np.ndarray, rng: np.random.Generator, *, extra: int = 4, n1_range=None) -> np.ndarray:
    """One exact joint sample of "which letters are insertions" from the posterior of `count_posterior`."""
    seq = np.asarray(seq, dtype=np.int64)
    _, prior = _range_of_k(len(seq), extra, n1_range)
    M = len(prior) - 1
    F0, F1, FA, scale = _count_forward(seq, P, M, min(M, GAP_CAP))
    p_k = _posterior_of_k(len(seq), _log_z(F0, F1, FA, scale), prior)
    k = int(rng.choice(M + 1, p=p_k))
    return _count_draw(seq, P, k, F0, F1, FA, rng.random(len(seq) + 1))


# ---- reading a loop ----------------------------------------------------------------------------------------------


def trajectory(seq: np.ndarray, death: np.ndarray, P: np.ndarray, passes: int) -> dict[str, np.ndarray]:
    """Length, forbidden windows and log-likelihood of one target before the loop (index 0) and after every pass,
    from `death` (the pass in which each letter was deleted, -1 = never)."""
    seq = np.asarray(seq, dtype=np.int64)
    rows = [score(seq, P)] + [score(seq[(death < 0) | (death > p)], P) for p in range(passes)]
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def deletion_events(deleted: np.ndarray, gap: int = 2) -> list[np.ndarray]:
    """The deleted positions of one pass, grouped: two deletions belong to one event if at most `gap` kept letters
    lie between them (the range of the grammar, as for the error clusters)."""
    where = np.flatnonzero(deleted)
    if len(where) == 0:
        return []
    kept_before = np.cumsum(~deleted)[where]
    return np.split(where, np.flatnonzero(np.diff(kept_before) > gap) + 1)
