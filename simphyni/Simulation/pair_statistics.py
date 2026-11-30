import numpy as np


class pair_statistics:
    """Observed pair statistic (unweighted log odds ratio with pseudocount 1, over tips
    where both traits are measured).  The test itself uses the GSC-weighted version in
    Simulation/fastsim.py."""

    @staticmethod
    def _log_odds_ratio_statistic(tp: np.ndarray, tq: np.ndarray) -> np.ndarray:
        epsilon = 1
        # Pairwise-complete: only count tips where both traits are measured
        valid = np.isfinite(tp) & np.isfinite(tq)
        tp_v = np.where(valid, tp, 0).astype(bool)
        tq_v = np.where(valid, tq, 0).astype(bool)
        a = (tp_v & tq_v & valid).sum(axis=0) + epsilon
        b = (tp_v & ~tq_v & valid).sum(axis=0) + epsilon
        c = (~tp_v & tq_v & valid).sum(axis=0) + epsilon
        d = (~tp_v & ~tq_v & valid).sum(axis=0) + epsilon

        odds_ratio_values = (a * d) / (b * c)

        return np.log(odds_ratio_values)
