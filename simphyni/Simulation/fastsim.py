"""
Simulation and scoring for the SimPhyNI 3 null model.

sim_bit_fast   : Numba simulation of the gain/loss process for every trait, tips in
                 tree leaf order, 64 replicates per uint64 word.  Each branch uses the
                 exact two-state CTMC transition probabilities (any number of changes);
                 each word draws its Bernoulli mask by geometric skipping.  Optional
                 per-branch eligibility (used by the pair-region null).
gsc_weights    : Gerstein-Sonnhammer-Chothia tip weights (phylogenetic down-weighting
                 of closely related tips).
anchored_scores: GSC-weighted log odds ratio of every pair, scored as the observed
                 first trait against the second trait's replicates and the reverse;
                 the larger p is reported.  Tails are exact Monte-Carlo counts; beyond
                 the most extreme replicate a generalized Pareto (GPD) tail is fitted
                 (gpd_tail).
run_anchored   : the full test (simulate, score, refine small p with fresh replicates,
                 optional composite pair-region null).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from numba import njit, prange


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _bern_word(p, nbits):
    """uint64 with each of the low nbits set independently with probability p."""
    if p <= 0.0:
        return np.uint64(0)
    if p >= 1.0:
        return np.uint64(0xFFFFFFFFFFFFFFFF) if nbits == 64 else (np.uint64(1) << np.uint64(nbits)) - np.uint64(1)
    w = np.uint64(0)
    if p < 0.3:
        lq = math.log1p(-p)
        k = 0
        while True:
            u = np.random.random()
            k += int(math.log(1.0 - u) / lq)
            if k >= nbits:
                break
            w |= np.uint64(1) << np.uint64(k)
            k += 1
    else:
        for k in range(nbits):
            if np.random.random() < p:
                w |= np.uint64(1) << np.uint64(k)
    return w


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(parallel=True, cache=True)
def _sim_kernel(preorder, parent, bl, leaf_idx, gain_rate, loss_rate, root, n_chunks, last_bits,
                seeds, mult):
    n_nodes = preorder.shape[0]
    n_traits = gain_rate.shape[0]
    out = np.zeros((leaf_idx.shape[0], n_traits, n_chunks), dtype=np.uint64)
    for t in prange(n_traits):
        np.random.seed(seeds[t])
        st = np.zeros((n_nodes, n_chunks), dtype=np.uint64)
        for oi in range(n_nodes):
            v = preorder[oi]
            for c in range(n_chunks):
                nb = 64 if c < n_chunks - 1 else last_bits
                full = np.uint64(0xFFFFFFFFFFFFFFFF) if nb == 64 else (np.uint64(1) << np.uint64(nb)) - np.uint64(1)
                if parent[v] < 0:
                    st[v, c] = full if root[t] else np.uint64(0)
                    continue
                s = st[parent[v], c]
                m = mult[t, v]
                if m <= 0.0:
                    st[v, c] = s
                    continue
                # exact two-state CTMC transition over the branch (any number of
                # changes): P(0->1) = pi (1 - e^{-mu t}), P(1->0) = (1 - pi)(1 - e^{-mu t})
                mu_ = gain_rate[t] + loss_rate[t]
                if mu_ > 0.0:
                    f = 1.0 - math.exp(-mu_ * bl[v] * m)
                    pg = gain_rate[t] / mu_ * f
                    pl = loss_rate[t] / mu_ * f
                else:
                    pg = 0.0
                    pl = 0.0
                g = _bern_word(pg, nb) & ~s
                l = _bern_word(pl, nb) & s
                st[v, c] = ((s | g) & ~l) & full
        for li in range(leaf_idx.shape[0]):
            for c in range(n_chunks):
                out[li, t, c] = st[leaf_idx[li], c]
    return out


TIMINGS: dict = {}       # stage -> seconds for the last run_anchored call
# Null values within TIE_RTOL * max(1, |stat|) of the observed statistic count as ties (as
# extreme). The observed statistic and the null are summed in float32 along different paths, so a
# replicate identical to the observed pattern can differ from it by ~1e-7 relatively; an absolute
# 1e-9 tolerance missed those ties and made p too small. Counting near-ties only raises p.
TIE_RTOL = 1e-5
GPD_FRAC = 0.1           # share of the null used as GPD exceedances (first stage)


class _TreeArr:
    pass


def tree_arrays(tree, branch_cap=None):
    nodes = list(tree.traverse("preorder"))
    idx = {n: i for i, n in enumerate(nodes)}
    ta = _TreeArr()
    ta.preorder = np.arange(len(nodes), dtype=np.int64)
    ta.parent = np.array([-1 if n.up is None else idx[n.up] for n in nodes], dtype=np.int64)
    bl = np.array([0.0 if n.up is None else n.dist for n in nodes])
    ta.bl = bl if branch_cap is None else np.minimum(bl, branch_cap)
    ta.leaf_idx = np.array([idx[l] for l in tree], dtype=np.int64)   # tree leaf order
    ta.nodes = nodes
    return ta


def sim_bit_fast(tree, trait_params, trials, branch_cap=None, seed=None, ta=None, elig=None):
    """(n_tips, n_traits, ceil(trials/64)) uint64, tips in tree leaf order.
    elig : optional (n_traits, n_nodes) bool or float rate multipliers, nodes in
           preorder (0 = no events on that branch)."""
    ta = ta or tree_arrays(tree, branch_cap)
    g = trait_params["gains"].to_numpy(float); l = trait_params["losses"].to_numpy(float)
    gs = trait_params["gain_subsize"].to_numpy(float); ls = trait_params["loss_subsize"].to_numpy(float)
    gr = np.divide(g, gs, out=np.zeros_like(g), where=gs > 0)
    lr = np.divide(l, ls, out=np.zeros_like(l), where=ls > 0)
    root = (trait_params["root_state"].to_numpy() > 0)
    n_chunks = (trials + 63) // 64
    last = trials - 64 * (n_chunks - 1)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=len(g))
    if elig is None:
        elig = np.ones((len(g), len(ta.parent)))
    return _sim_kernel(ta.preorder, ta.parent, ta.bl, ta.leaf_idx, gr, lr, root, n_chunks, last, seeds,
                       np.ascontiguousarray(elig, dtype=np.float64))


def unpack_u8(L, trials):
    n_tips, n_tr, _ = L.shape
    return np.unpackbits(L.view(np.uint8), axis=-1, bitorder="little").reshape(n_tips, n_tr, -1)[:, :, :trials]


# ---------------------------------------------------------------------------
# Vectorised anchored scoring
# ---------------------------------------------------------------------------

def gsc_weights(tree, branch_cap=None):
    """Gerstein-Sonnhammer-Chothia tip weights on capped lengths, scaled to sum to n_tips."""
    leaves = list(tree)
    pos = {l: i for i, l in enumerate(leaves)}
    wts = np.zeros(len(leaves))
    below = {}
    for node in tree.traverse("postorder"):
        bl = 0.0 if node.up is None else (node.dist if branch_cap is None else min(node.dist, branch_cap))
        if node.is_leaf():
            idx = np.array([pos[node]])
            wts[idx] += bl
        else:
            idx = np.concatenate([below.pop(c) for c in node.children])
            cur = wts[idx]
            tot = cur.sum()
            wts[idx] += bl * (cur / tot if tot > 0 else np.full(len(idx), 1.0 / len(idx)))
        below[node] = idx
    if wts.sum() <= 0:
        return np.ones(len(leaves))
    return wts * len(leaves) / wts.sum()



def _lor(a, s1, s2, W, eps=1.0):
    return np.log(((a + eps) * (W - s1 - s2 + a + eps)) / ((s1 - a + eps) * (s2 - a + eps)))


@njit(parallel=True, cache=True, fastmath=True)
def _tail_kernel(co, so_a, sr_b, stat, W, eps):
    """Per entry: counts of null LOR <= / >= stat, and the null mean and variance.
    co, sr_b : (E, N) float32 co-occurrence and partner-replicate sums."""
    E, N = co.shape
    le = np.zeros(E, np.int64); ge = np.zeros(E, np.int64)
    mu = np.zeros(E); var = np.zeros(E)
    for e in prange(E):
        s1 = so_a[e]; st = stat[e]; tol = TIE_RTOL * max(1.0, abs(st))
        l = 0; g = 0; sm = 0.0; sq = 0.0
        for k in range(N):
            a = co[e, k]; s2 = sr_b[e, k]
            v = math.log(((a + eps) * (W - s1 - s2 + a + eps)) / ((s1 - a + eps) * (s2 - a + eps)))
            if v <= st + tol:
                l += 1
            if v >= st - tol:
                g += 1
            sm += v; sq += v * v
        le[e] = l; ge[e] = g
        m = sm / N
        mu[e] = m; var[e] = max(sq / N - m * m, 0.0)
    return le, ge, mu, var


@njit(parallel=True, cache=True, fastmath=True)
def _tail_kernel_idx(C, ai, pj, so_a, srblk, stat, W, eps):
    """As _tail_kernel but reading C[ai[e], pj[e], :] and srblk[pj[e], :] in place."""
    E = ai.shape[0]; N = C.shape[2]
    le = np.zeros(E, np.int64); ge = np.zeros(E, np.int64)
    mu = np.zeros(E); var = np.zeros(E)
    for e in prange(E):
        s1 = so_a[e]; st = stat[e]; x = ai[e]; y = pj[e]; tol = TIE_RTOL * max(1.0, abs(st))
        l = 0; g = 0; sm = 0.0; sq = 0.0
        for k in range(N):
            a = C[x, y, k]; s2 = srblk[y, k]
            v = math.log(((a + eps) * (W - s1 - s2 + a + eps)) / ((s1 - a + eps) * (s2 - a + eps)))
            if v <= st + tol:
                l += 1
            if v >= st - tol:
                g += 1
            sm += v; sq += v * v
        le[e] = l; ge[e] = g
        m = sm / N
        mu[e] = m; var[e] = max(sq / N - m * m, 0.0)
    return le, ge, mu, var


@njit(parallel=True, cache=True, fastmath=True)
def _null_values_idx(C, ai, pj, so_a, srblk, W, eps):
    E = ai.shape[0]; N = C.shape[2]
    out = np.empty((E, N))
    for e in prange(E):
        s1 = so_a[e]; x = ai[e]; y = pj[e]
        for k in range(N):
            a = C[x, y, k]; s2 = srblk[y, k]
            out[e, k] = math.log(((a + eps) * (W - s1 - s2 + a + eps)) / ((s1 - a + eps) * (s2 - a + eps)))
    return out


def gpd_tail(null, stat, frac=GPD_FRAC):
    """Two-sided tail p from a generalized-Pareto fit to each row's exceedances.

    For each side the top frac of the null (ascending for the left side, after
    negation) are exceedances over u; a GPD is fitted by probability-weighted
    moments (Hosking & Wallis 1987) with the shape constrained to xi >= 0
    (exponential or heavier tail, conservative), and
        P(T >= t) = frac * (1 + xi (t - u) / sigma) ** (-1 / xi).
    Where t lies inside the sample the empirical count is used instead.
    Returns two-sided p = min(1, 2 min(left, right)).
    """
    E, N = null.shape
    stat = np.asarray(stat, dtype=np.float64)
    tol = TIE_RTOL * np.maximum(1.0, np.abs(stat))
    if N < 3:                                   # too few replicates to fit a tail
        lo = ((null <= (stat + tol)[:, None]).sum(1) + 1.0) / (N + 1.0)
        hi = ((null >= (stat - tol)[:, None]).sum(1) + 1.0) / (N + 1.0)
        return np.minimum(1.0, 2.0 * np.minimum(lo, hi))
    M = min(max(int(round(frac * N)), 10), N - 1)
    srt = np.sort(null, axis=1)
    for side in (1, -1):
        z = srt[:, ::-1] * 1.0 if side == 1 else -srt                   # descending in the tail
        x = side * stat
        u = z[:, M]                                                     # threshold: (M+1)-th largest
        y = np.sort(z[:, :M] - u[:, None], axis=1)                      # exceedances, ascending
        a0 = y.mean(1)
        pp = (np.arange(1, M + 1) - 0.35) / M
        a1 = ((1 - pp)[None, :] * y).mean(1)
        denom = np.maximum(a0 - 2 * a1, 1e-12)
        k = a0 / denom - 2.0                                            # Hosking-Wallis shape (k = -xi)
        sig = 2.0 * a0 * a1 / denom
        xi = np.clip(-k, 0.0, 0.9)
        sig = np.maximum(a0 * (1.0 - xi), 1e-9)                         # mean excess = sigma / (1 - xi)
        ex = np.maximum(x - u, 0.0)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            base = np.maximum(1.0 + xi * ex / sig, 0.0)
            surv = np.where(np.abs(xi) > 1e-6, base ** (-1.0 / np.where(np.abs(xi) > 1e-6, xi, 1.0)),
                            np.exp(-ex / sig))
            surv = np.nan_to_num(surv, nan=0.0, posinf=1.0)
        pt = (M / N) * surv
        n_ext = (z >= (x - tol)[:, None]).sum(1)
        emp = (n_ext + 1.0) / (N + 1.0)
        # exact Monte-Carlo count wherever any null value is as extreme; the GPD only
        # extrapolates beyond the most extreme simulated value (capped at that floor).
        # Tied exceedances (a discrete or constant tail) carry no tail shape: the fit would
        # extrapolate from zero spread to p ~ 1e-10, so those rows keep the floor 1/(N+1).
        flat = (y[:, -1] - y[:, 0]) <= TIE_RTOL * np.maximum(1.0, np.abs(u))
        tail = np.where((n_ext == 0) & ~flat, np.minimum(pt, emp), emp)
        if side == 1:
            right = tail
        else:
            left = tail
    return np.minimum(1.0, 2.0 * np.minimum(left, right))


def _score_block(C, ai, pj, so_a, srblk, st, W, gpd_below=1, frac=GPD_FRAC):
    """Monte-Carlo p for each entry; entries with fewer than gpd_below null values as
    extreme as the statistic (on the nearer side) go through gpd_tail."""
    N = C.shape[2]
    le, ge, mu, var = _tail_kernel_idx(C, ai, pj, so_a, srblk, st, float(W), 1.0)
    pe = np.minimum(1.0, 2.0 * (np.minimum(le, ge) + 1.0) / (N + 1.0))
    small = np.minimum(le, ge) < gpd_below
    if small.any():
        idx = np.flatnonzero(small)
        for c0 in range(0, idx.size, 20000):
            ii = idx[c0:c0 + 20000]
            nv = _null_values_idx(C, ai[ii], pj[ii], so_a[ii], srblk, float(W), 1.0)
            pe[ii] = gpd_tail(nv, st[ii], frac)
    return pe, mu, np.sqrt(var)


def _score_cells(co, so_a, sr_b, st, W, gpd_below=1, frac=GPD_FRAC):
    co = np.ascontiguousarray(co, dtype=np.float32)
    sr_b = np.ascontiguousarray(sr_b, dtype=np.float32)
    so_a = np.ascontiguousarray(so_a, dtype=np.float64); st = np.ascontiguousarray(st, dtype=np.float64)
    N = co.shape[1]
    le, ge, mu, var = _tail_kernel(co, so_a, sr_b, st, float(W), 1.0)
    pe = np.minimum(1.0, 2.0 * (np.minimum(le, ge) + 1.0) / (N + 1.0))
    small = np.minimum(le, ge) < gpd_below
    if small.any():
        null = _lor(co[small].astype(np.float64), so_a[small][:, None], sr_b[small].astype(np.float64), W)
        pe[small] = gpd_tail(null, st[small], frac)
    return pe, mu, np.sqrt(var)


def _score_masked(U, obs0, valid, w, a, b, frac=GPD_FRAC):
    """Anchored entries with tips missing in either trait removed (per entry)."""
    m = (valid[:, a] & valid[:, b]).astype(np.float32)
    wm = m * w[:, None].astype(np.float32)                        # n x E
    oa, ob = obs0[:, a], obs0[:, b]
    s1 = (wm * oa).sum(0).astype(np.float64)
    We = wm.sum(0).astype(np.float64)
    stat = _lor((wm * oa * ob).sum(0).astype(np.float64), s1, (wm * ob).sum(0).astype(np.float64), We)
    Ub = U[:, b, :].astype(np.float32)                            # n x E x N
    co = np.einsum("te,tek->ek", wm * oa, Ub).astype(np.float64)
    s2 = np.einsum("te,tek->ek", wm, Ub).astype(np.float64)
    null = _lor(co, s1[:, None], s2, We[:, None])
    N = null.shape[1]
    tol = (TIE_RTOL * np.maximum(1.0, np.abs(stat)))[:, None]
    le = (null <= stat[:, None] + tol).sum(1); ge = (null >= stat[:, None] - tol).sum(1)
    pe = np.minimum(1.0, 2.0 * (np.minimum(le, ge) + 1.0) / (N + 1.0))
    small = np.minimum(le, ge) < 1
    if small.any():
        pe[small] = gpd_tail(null[small], stat[small], frac)
    return stat, pe, null.mean(1), null.std(1)


def anchored_entries(U, obs, w, anchors, partners, batch=256, gpd_below=1, frac=GPD_FRAC,
                     dense_min=20000, pblock=256, ablock=256):
    """For each (anchor a, partner b): the observed anchor against b's replicates.

    U   : (n_tips, n_traits, N) uint8 replicates
    obs : (n_tips, n_traits) 0/1 observed, NaN = missing
    gpd_below, frac : tail options of _score_block (frac = GPD exceedance share)
    Small requests gather per batch; large ones (all-vs-all screens) use blocked
    float32 matrix products, observed anchors x partner-replicate blocks.
    Returns stat, two-sided p, mean and sd of the null, per entry.
    """
    n, T, N = U.shape
    obs = np.asarray(obs, dtype=np.float32)
    valid = ~np.isnan(obs)
    has_na = ~valid.all(axis=0)
    if has_na.any():
        # pairwise-complete: entries touching a trait with missing tips are scored
        # with those tips removed (observed statistic and null alike)
        obs0 = np.where(valid, obs, 0.0).astype(np.float32)
        E = len(anchors)
        stat = np.empty(E); p = np.empty(E); mu = np.empty(E); sd = np.empty(E)
        na_e = has_na[anchors] | has_na[partners]
        ok = np.flatnonzero(~na_e)
        if ok.size:
            r = anchored_entries(U, obs0, w, anchors[ok], partners[ok], batch, gpd_below, frac,
                                 dense_min, pblock, ablock)
            stat[ok], p[ok], mu[ok], sd[ok] = r
        bad = np.flatnonzero(na_e)
        for c0 in range(0, bad.size, max(1, batch // 4)):
            e = bad[c0:c0 + max(1, batch // 4)]
            stat[e], p[e], mu[e], sd[e] = _score_masked(U, obs0, valid, w, anchors[e], partners[e], frac)
        return stat, p, mu, sd
    W = float(w.sum())
    Ow = (obs * w[:, None]).astype(np.float32)                   # n x T
    so = Ow.sum(0)                                              # T
    sr = np.einsum("t,tjk->jk", w.astype(np.float32), U, dtype=np.float32)  # T x N replicate sums
    E = len(anchors)
    OO = Ow.T @ obs.astype(np.float32)                           # T x T weighted co-occurrence
    stat = _lor(OO[anchors, partners].astype(np.float64), so[anchors], so[partners], W)
    p = np.empty(E); mu = np.empty(E); sd = np.empty(E)
    if E < dense_min:
        for s in range(0, E, batch):
            e = slice(s, min(E, s + batch))
            a, b = anchors[e], partners[e]
            co = np.einsum("te,tek->ek", Ow[:, a], U[:, b, :].astype(np.float32))
            p[e], mu[e], sd[e] = _score_cells(co, so[a], sr[b], stat[e], W, gpd_below, frac)
        return stat, p, mu, sd
    pb_of = partners // pblock
    order = np.argsort(pb_of, kind="stable")
    bounds = np.searchsorted(pb_of[order], np.arange(0, T // pblock + 2))
    for k in range(len(bounds) - 1):
        idx = order[bounds[k]:bounds[k + 1]]
        if idx.size == 0:
            continue
        p0 = k * pblock; p1 = min(T, p0 + pblock)
        Uf = U[:, p0:p1, :].reshape(n, -1).astype(np.float32)   # n x (pb*N)
        ab = anchors[idx] // ablock
        o2 = np.argsort(ab, kind="stable"); idx = idx[o2]; ab = ab[o2]
        cuts = np.flatnonzero(np.diff(ab)) + 1
        srblk = np.ascontiguousarray(sr[p0:p1])
        for grp in np.split(idx, cuts):
            a0 = (anchors[grp[0]] // ablock) * ablock; a1 = min(T, a0 + ablock)
            C = (Ow[:, a0:a1].T @ Uf).reshape(a1 - a0, p1 - p0, N)
            p[grp], mu[grp], sd[grp] = _score_block(
                C, (anchors[grp] - a0).astype(np.int64), (partners[grp] - p0).astype(np.int64),
                so[anchors[grp]].astype(np.float64), srblk, stat[grp].astype(np.float64), W, gpd_below,
                frac)
    return stat, p, mu, sd


def anchored_scores(U, obs, w, pairs_index, batch=256, gpd_below=1, frac=GPD_FRAC):
    """Anchored p-values for pairs (i, j): the larger p over both anchors (valid if
    either trait's null model is right)."""
    i, j = pairs_index[:, 0], pairs_index[:, 1]
    anchors = np.concatenate([i, j]); partners = np.concatenate([j, i])
    stat, p, mu, sd = anchored_entries(U, obs, w, anchors, partners, batch, gpd_below, frac)
    P = len(i)
    pv = np.maximum(p[:P], p[P:])
    m = 0.5 * (mu[:P] + mu[P:]); s_ = np.sqrt(0.5 * (sd[:P] ** 2 + sd[P:] ** 2))
    st = stat[:P]
    return pd.DataFrame({"p-value": pv, "direction": np.where(st >= m, 1, -1),
                         "effect size": (st - m) / np.maximum(s_, 1e-9), "obs_stat": st,
                         "effect_lor": st - m, "effect_se": s_})


# ---------------------------------------------------------------------------
# Pair-region null (--composite)
# ---------------------------------------------------------------------------

def region_eligibility(ta, obs, root_states, pairs_index, tips_names=None):
    """Union of the MRCA clades of A's and B's non-root-state tips, per pair.
    Returns (n_pairs, n_nodes) bool over preorder nodes and the region's capped length."""
    n_nodes = len(ta.parent)
    L = ta.leaf_idx
    # descendants tip sets via preorder parents
    n_tips = len(L)
    under = np.zeros((n_nodes, n_tips), dtype=bool)
    for r, v in enumerate(L):
        u = v
        while u >= 0:
            under[u, r] = True
            u = ta.parent[u]
    depth = np.zeros(n_nodes)
    for v in ta.preorder:
        if ta.parent[v] >= 0:
            depth[v] = depth[ta.parent[v]] + 1
    def clade(t):
        m = obs[:, t] != root_states[t]
        if not m.any():
            return np.zeros(n_nodes, bool)
        cand = np.flatnonzero(under[:, m].all(axis=1))
        mrca = cand[np.argmax(depth[cand])]
        return ~(under & ~under[mrca]).any(axis=1)
    cl = {}
    E = np.zeros((len(pairs_index), n_nodes), bool)
    for k, (i, j) in enumerate(pairs_index):
        for t in (i, j):
            if t not in cl:
                cl[t] = clade(t)
        E[k] = cl[i] | cl[j]
    region_bl = (E * ta.bl[None, :]).sum(1)
    return E, region_bl


# ---------------------------------------------------------------------------
# Refinement and the full test
# ---------------------------------------------------------------------------

def refine_gpd(tree, ta, trait_params, pairs_index, obs, w, cand, N=32768, frac=0.01,
               rng=None, max_traits=48, batch=4, elig=None):
    """Second stage for candidate pairs: fresh N replicates per trait, anchored
    tails with a GPD fitted to the top `frac` of each null (Knijnenburg et al.
    2009).  Processes candidates in groups of <= max_traits traits.
    elig : optional (n_traits, n_nodes) eligibility, as for sim_bit_fast."""
    rng = rng or np.random.default_rng()
    out = np.empty(len(cand))
    order = np.argsort(pairs_index[cand, 0], kind="stable")
    groups, cur, cur_t = [], [], set()
    for c in order:
        i, j = pairs_index[cand[c]]
        if len(cur_t | {i, j}) > max_traits and cur:
            groups.append(cur); cur, cur_t = [], set()
        cur.append(c); cur_t |= {i, j}
    if cur:
        groups.append(cur)
    for g in groups:
        g = np.array(g)
        pi = pairs_index[cand[g]]
        tr = np.unique(pi)
        loc = {t: k for k, t in enumerate(tr)}
        el = None if elig is None else np.asarray(elig)[tr]
        U = unpack_u8(sim_bit_fast(tree, trait_params.iloc[tr], N, None, int(rng.integers(2**31)), ta, el), N)
        lp = np.array([[loc[a], loc[b]] for a, b in pi])
        r = anchored_scores(U, obs[:, tr], w, lp, batch=batch, gpd_below=10**9, frac=frac)
        out[g] = r["p-value"].to_numpy()
    return out


def run_anchored(tree, trait_params, pairs_index, obs_traits, trials=512, branch_cap=None,
                 seed=None, refine_p=0.01, refine_n=32768, refine_frac=0.01,
                 refine_max_pairs=5000, composite=False, sup_p=0.05, chunk=2000):
    """The default SimPhyNI test: GSC-weighted anchored scores against `trials`
    replicates per trait, then pairs with p < refine_p (at most refine_max_pairs,
    smallest p first) re-tested with refine_n fresh replicates and a GPD tail fitted
    to the top refine_frac of each null.

    composite : also test pairs BH-significant at level sup_p under a null restricted
                to the union of both traits' MRCA clades, and report the larger p.
    obs_traits : (n_tips, n_traits) in tree leaf order, NaN = missing.
    Returns a DataFrame aligned to pairs_index.
    """
    TIMINGS.clear()
    _t = [time.perf_counter()]
    def lap(name):
        now = time.perf_counter(); TIMINGS[name] = TIMINGS.get(name, 0.0) + now - _t[0]; _t[0] = now
    ta = tree_arrays(tree, branch_cap)
    _o = np.asarray(obs_traits, float)
    obs = (np.nan_to_num(_o) > 0.5).astype(np.float32)          # NA -> absent (region model only)
    obs_sc = np.where(np.isnan(_o), np.nan, obs).astype(np.float32)   # NA kept for scoring
    w = gsc_weights(tree, branch_cap).astype(np.float32)
    rng = np.random.default_rng(seed)
    lap("setup")
    U = unpack_u8(sim_bit_fast(tree, trait_params, trials, branch_cap, int(rng.integers(2**31)), ta),
                  trials)
    lap("simulate")
    res = anchored_scores(U, obs_sc, w, pairs_index)
    res["gated"] = False
    res["refined"] = False
    lap("score")
    if refine_p:
        pv_ = res["p-value"].to_numpy()
        cand = np.flatnonzero(pv_ < refine_p)
        if refine_max_pairs and cand.size > refine_max_pairs:
            cand = np.sort(cand[np.argsort(pv_[cand], kind="stable")[:refine_max_pairs]])
        if cand.size:
            res.loc[cand, "p-value"] = refine_gpd(tree, ta, trait_params, pairs_index, obs_sc, w, cand,
                                                  N=int(refine_n), frac=refine_frac, rng=rng)
            res.loc[cand, "refined"] = True
        TIMINGS["refined_pairs_t0"] = int(cand.size)
        lap("refine_t0")

    if composite:
        # Composite null: independence under the whole-tree model OR under the
        # pair-region model; report the supremum p.  BH/BY are monotone (larger
        # p-values never add rejections), so the region null is only needed for
        # pairs BH rejects at level sup_p on the whole-tree p (m = number of
        # pairs, a superset of any rejection set at levels <= sup_p).  Decisions
        # at those levels are exactly those of the full composite test.
        pt = res["p-value"].to_numpy()
        m = len(pt)
        order = np.argsort(pt)
        ok = pt[order] <= sup_p * np.arange(1, m + 1) / m
        kmax = (np.flatnonzero(ok).max() + 1) if ok.any() else 0
        cand = np.sort(order[:kmax])
        res["p_region"] = np.nan
        root = trait_params["root_state"].to_numpy().astype(int)

        def _region_setup(gp):
            E, rbl = region_eligibility(ta, obs, root, gp)
            src = gp.reshape(-1)
            P2 = trait_params.iloc[src].copy()
            rb = np.repeat(rbl, 2)
            P2["gain_subsize"] = rb; P2["loss_subsize"] = rb
            k = np.arange(len(gp))
            return src, P2, np.repeat(E, 2, axis=0), np.stack([2 * k, 2 * k + 1], axis=1)

        pr_all = np.empty(cand.size)
        for c0 in range(0, cand.size, chunk):
            gp = pairs_index[cand[c0:c0 + chunk]]
            src, P2, el, kp = _region_setup(gp)
            Ur = unpack_u8(sim_bit_fast(tree, P2, trials, branch_cap, int(rng.integers(2**31)), ta, el), trials)
            pr_all[c0:c0 + len(gp)] = anchored_scores(Ur, obs_sc[:, src], w, kp)["p-value"].to_numpy()
        if refine_p:
            # refine the region p of at most refine_max_pairs candidates overall
            rc = np.flatnonzero(pr_all < refine_p)
            if refine_max_pairs and rc.size > refine_max_pairs:
                rc = np.sort(rc[np.argsort(pr_all[rc], kind="stable")[:refine_max_pairs]])
            for c0 in range(0, rc.size, chunk):
                sel = rc[c0:c0 + chunk]
                src, P2, el, kp = _region_setup(pairs_index[cand[sel]])
                pr_all[sel] = refine_gpd(tree, ta, P2, kp, obs_sc[:, src], w, np.arange(len(sel)),
                                         N=refine_n, frac=refine_frac, rng=rng, elig=el)
            TIMINGS["composite_refined"] = int(rc.size)
        res.loc[cand, "p_region"] = pr_all
        res.loc[cand, "gated"] = pr_all > res.loc[cand, "p-value"].to_numpy()
        res.loc[cand, "p-value"] = np.maximum(res.loc[cand, "p-value"].to_numpy(), pr_all)
        TIMINGS["composite_pairs"] = int(cand.size)
        lap("composite")
    return res
