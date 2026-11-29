"""
Monte-Carlo p-values with adaptive simulation and early stopping.

The default SimPhyNI p-value integrates a Gaussian KDE fitted to the 64 x 64
cross-pairings of each trait's null replicates.  Those 4,096 values resolve
tail probabilities down to about 2e-4; below that the p-value is the KDE's
extrapolated tail, which is never checked against simulation.  Genome-scale
multiple-testing thresholds sit at 1e-6 to 1e-9, so significance rests on the
extrapolation.

This module replaces the extrapolation with counts.  For a pair (A, B) with
N null replicates per trait, all N x N cross-pairings (A_i, B_j) are scored
with the same log odds ratio as the observed pair, and

    p = min(1, 2 * min(n_le + 1, n_ge + 1) / (N^2 + 1))

where n_le / n_ge count pairings at or below / at or above the observed value
(ties count against the pair).  Under the null, (A_i, B_j) for i != j are
draws from the product of the two marginals, so the counts estimate the
two-sided tail without a density model.  The N^2 pairings are not independent
(each replicate is reused N times), so the estimate has the variance of an
N-sample U-statistic rather than of N^2 draws; its mean is unbiased, and the
+1 keeps it away from zero.

Stages (Besag & Clifford 1991, sequential Monte Carlo): every pair starts
from the 64-replicate stage-1 counts.  A pair continues to the next stage
(N = 256, 1024, 4096 by default) only while its tail count is below ``h``;
pairs with at least ``h`` exceedances already have a p-value known to within
about 1/sqrt(h) relative error and stop.  Each stage draws FRESH replicates,
so the reported p-value is not biased by the selection that sent the pair on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulation import (sim_bit, condition_on_prevalence, condition_on_footprint,
                         pack_observed, _chunk_info)


def two_sided_p(n_le, n_ge, m, includes_observed=False):
    """Two-sided Monte-Carlo p-value from tail counts over m values.

    includes_observed=False : counts are over m null values only;
                              p = 2 (min + 1) / (m + 1)
    includes_observed=True  : counts already include the observed value (and the
                              observed traits' pairings, cross_tail_counts with
                              a_obs/b_obs); p = 2 min / m
    """
    n_le = np.asarray(n_le, float); n_ge = np.asarray(n_ge, float); m = np.asarray(m, float)
    k = np.minimum(n_le, n_ge)
    if np.ndim(includes_observed) == 0:
        includes_observed = np.full(k.shape, bool(includes_observed))
    inc = np.asarray(includes_observed, bool)
    return np.minimum(1.0, 2.0 * np.where(inc, k / m, (k + 1.0) / (m + 1.0)))


def unpack_trials(packed: np.ndarray, trials: int) -> np.ndarray:
    """(n_tips, n_traits, n_chunks) uint64 -> (n_tips, n_traits, trials) bool."""
    n_tips, n_traits, _ = packed.shape
    bits = np.unpackbits(packed.view(np.uint8), axis=-1, bitorder="little")
    return bits.reshape(n_tips, n_traits, -1)[:, :, :trials].astype(bool)


def _lor(a, n1a, n1b, n):
    b = n1a - a
    c = n1b - a
    d = n - n1a - n1b + a
    return np.log((a + 1) * (d + 1) / ((b + 1) * (c + 1)))


def cross_tail_counts(A: np.ndarray, B: np.ndarray, obs: float, a_obs=None, b_obs=None):
    """Tail counts of the log odds ratio over all cross-pairings.

    A : (n_tips, N_a) bool null replicates of the first trait
    B : (n_tips, N_b) bool null replicates of the second trait
    a_obs, b_obs : optional (n_tips,) observed traits.  When both are given the
        counts are over the full (N_a + 1) x (N_b + 1) grid that includes the
        observed traits as replicate 0: the N_a x N_b null block, the N_b
        pairings (a_obs, B_j), the N_a pairings (A_i, b_obs) and the observed
        pair itself (counted once on each side).  That grid is row- and
        column-exchangeable under the null, so  min(n_le, n_ge) / m  is a valid
        one-sided p-value in finite samples; the null block alone is not (see
        refine_pvalues).
    Returns (n_le, n_ge, m) with m = N_a * N_b, or (N_a + 1) * (N_b + 1) with
    the observed traits.
    """
    n = A.shape[0]
    tol = 1e-9
    Af = A.astype(np.float32); Bf = B.astype(np.float32)
    n1a = Af.sum(0).astype(np.float64)
    n1b = Bf.sum(0).astype(np.float64)
    lor = _lor((Af.T @ Bf).astype(np.float64), n1a[:, None], n1b[None, :], n)
    n_le = int((lor <= obs + tol).sum()); n_ge = int((lor >= obs - tol).sum()); m = lor.size
    if a_obs is not None and b_obs is not None:
        ao = np.asarray(a_obs, np.float32); bo = np.asarray(b_obs, np.float32)
        row = _lor((ao @ Bf).astype(np.float64), float(ao.sum()), n1b, n)   # (a_obs, B_j)
        col = _lor((Af.T @ bo).astype(np.float64), n1a, float(bo.sum()), n)  # (A_i, b_obs)
        edge = np.concatenate([row, col])
        n_le += int((edge <= obs + tol).sum()) + 1
        n_ge += int((edge >= obs - tol).sum()) + 1
        m = (A.shape[1] + 1) * (B.shape[1] + 1)
    return n_le, n_ge, m


def simulate_null(tree, params: pd.DataFrame, trials: int, *, seed=None, gain_mask=None,
                  loss_mask=None, emergence='none', emergence_scale=1.0, branch_cap=None,
                  condition='prevalence', oversample=8, obs_prevalence=None, obs_traits=None,
                  gamma=False):
    """Null replicates for ``params``' traits, simulated and conditioned exactly as
    ``simulate_glrates_bit`` does.  Returns (n_tips, n_traits, trials) bool."""
    conditioned = condition in ('prevalence', 'footprint') and oversample > 1
    sim = sim_bit(tree=tree, trait_params=params,
                  trials=trials * oversample if conditioned else trials,
                  gain_mask=gain_mask, loss_mask=loss_mask, gamma=gamma, seed=seed,
                  emergence=emergence, emergence_scale=emergence_scale, branch_cap=branch_cap)
    sub = None if seed is None else seed + 2
    if conditioned and condition == 'prevalence':
        sim = condition_on_prevalence(sim, np.asarray(obs_prevalence, float), trials, seed=sub)
    elif conditioned:
        sim = condition_on_footprint(tree, sim, pack_observed(obs_traits), trials, seed=sub)
    return unpack_trials(sim, trials)


def refine_pvalues(tree, params: pd.DataFrame, pairs: np.ndarray, obs: np.ndarray,
                   n_le0, n_ge0, m0, *, stages=(256, 1024, 4096), h=20,
                   gain_mask=None, loss_mask=None, obs_prevalence=None, obs_traits=None,
                   seed=None, trait_block=64, verbose=True, include_observed=True,
                   **sim_kw) -> pd.DataFrame:
    """Sequential Monte-Carlo refinement of pair p-values.

    params        : trait parameter table (index = trait name), as passed to sim_bit
    pairs         : (P, 2) trait names
    obs           : (P,) observed log odds ratios
    n_le0, n_ge0, m0 : stage-1 tail counts and number of null values per pair
    stages        : replicates per trait at each refinement stage
    h             : stop once min(n_le, n_ge) >= h
    include_observed : score the observed traits against the fresh replicates as
                    well (full (N+1)^2 grid, see cross_tail_counts).  Needs
                    ``obs_traits``.  Default True: the N x N null block alone is
                    anticonservative near its floor because each replicate is
                    reused N times (U-statistic dependence).
    gain_mask / loss_mask : (n_nodes, n_traits) masks aligned to ``params`` rows
    obs_prevalence: (n_traits,) aligned to ``params`` rows
    obs_traits    : (n_tips, n_traits) aligned to ``params`` rows, tree leaf order

    Returns a DataFrame aligned to ``pairs`` with p_mc, n_null, n_tail, stage.
    """
    P = len(pairs)
    n_le = np.asarray(n_le0, np.int64).copy()
    n_ge = np.asarray(n_ge0, np.int64).copy()
    m = np.broadcast_to(np.asarray(m0, np.int64), (P,)).copy()
    stage = np.zeros(P, np.int16)
    inc = np.zeros(P, bool)                         # stage-1 counts are null-block only
    if include_observed and obs_traits is None:
        raise ValueError("include_observed=True needs obs_traits")
    obs_X = None if obs_traits is None else np.nan_to_num(np.asarray(obs_traits, float)) > 0.5
    names = list(params.index)
    col = {t: i for i, t in enumerate(names)}
    pi = np.array([[col[a], col[b]] for a, b in pairs], dtype=np.int64).reshape(-1, 2)

    for s, N in enumerate(stages, start=1):
        active = np.flatnonzero(np.minimum(n_le, n_ge) < h)
        if active.size == 0:
            break
        traits = np.unique(pi[active].ravel())
        if verbose:
            print(f"[adaptive] stage {s}: N={N}, {active.size} pairs, {traits.size} traits", flush=True)
        reps = {}
        for bstart in range(0, traits.size, trait_block):
            tb = traits[bstart:bstart + trait_block]
            kw = dict(sim_kw)
            if gain_mask is not None:
                kw['gain_mask'] = gain_mask[:, tb]; kw['loss_mask'] = loss_mask[:, tb]
            if obs_prevalence is not None:
                kw['obs_prevalence'] = np.asarray(obs_prevalence)[tb]
            if obs_traits is not None:
                kw['obs_traits'] = np.asarray(obs_traits)[:, tb]
            bseed = None if seed is None else int(seed) + 7919 * s + bstart
            X = simulate_null(tree, params.iloc[tb], N, seed=bseed, **kw)
            for j, t in enumerate(tb):
                reps[int(t)] = X[:, j, :]
        for p in active:
            i, j = int(pi[p, 0]), int(pi[p, 1])
            ex = (obs_X[:, i], obs_X[:, j]) if include_observed else (None, None)
            le, ge, mm = cross_tail_counts(reps[i], reps[j], float(obs[p]), *ex)
            n_le[p], n_ge[p], m[p], stage[p], inc[p] = le, ge, mm, s, include_observed

    return pd.DataFrame({"p_mc": two_sided_p(n_le, n_ge, m, inc), "n_null": m,
                         "n_tail": np.minimum(n_le, n_ge), "stage": stage})
