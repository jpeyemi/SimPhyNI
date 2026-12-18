import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree, TreeNode
import statsmodels.stats.multitest as sm
from typing import Literal
from scipy.special import loggamma

from .simulation import flag_uncalibratable_traits, iqr_branch_cap

# traits_io lives in simphyni/scripts/ — add to path for bare import
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from traits_io import get_trait_metadata, load_trait_columns_filtered

class TreeSimulator:

    def __init__(self, tree, pastmlfile, obsdatafile):
        self.treefile = tree  # Initialize the ETE3 Tree object
        self.pastmlfile = pastmlfile
        self.obsdatafile = obsdatafile
        self.leaves = []
        self.node_map = {}
        self.simulation_result: pd.DataFrame = pd.DataFrame()
        self.trait_data: pd.DataFrame = pd.DataFrame()
        self.tree = None
        self._prepare_data()
    
    def _prepare_data(self):
        """
        Prepares necessary data for the simulation.

        pastml is always loaded immediately (small CSV).
        obs data is loaded lazily when the input is a file path: the full matrix
        is deferred until initialize_simulation_parameters() runs, at which point
        the tree is available and we can row-filter to tree leaves before loading
        any trait values (pyarrow predicate pushdown for Parquet).
        """
        # Load pastml (always small)
        if isinstance(self.pastmlfile, pd.DataFrame):
            self.pastml = self.pastmlfile.copy()
        else:
            self.pastml = pd.read_csv(self.pastmlfile, index_col=0, dtype={'gene': str})

        # Validate pastml columns before anything else
        self._check_pastml_data()
        # Index pastml on 'gene' immediately
        self.pastml = self.pastml.set_index('gene')
        # trait names are matched as text (all-numeric names would otherwise become integers)
        self.pastml.index = self.pastml.index.astype(str)

        # Handle observed data
        if isinstance(self.obsdatafile, pd.DataFrame):
            # DataFrame passed directly — use as-is
            self.obsdf = self.obsdatafile.copy()
            self._obs_lazy = False
            self._binarize_obs()
        else:
            # File path — defer full load until tree is known so we can
            # row-filter to tree leaves before decompressing trait values.
            self._obs_path = str(self.obsdatafile)
            self._obs_index_col, self._obs_all_cols = get_trait_metadata(self._obs_path)
            self._obs_lazy = True
            self.obsdf = None   # populated in initialize_simulation_parameters

    def _binarize_obs(self):
        """Binarize and normalize self.obsdf in-place. NaN values are preserved."""
        df = self.obsdf.apply(pd.to_numeric, errors='coerce')
        na_mask = df.isna()
        self.obsdf = (df > 0.5).astype(float)
        self.obsdf[na_mask] = np.nan
        self.obsdf.index = self.obsdf.index.astype(str)
        self.obsdf.columns = self.obsdf.columns.astype(str)

    def _load_obs_filtered_to_leaves(self, leaf_names: set) -> pd.DataFrame:
        """
        Load the obs matrix with row predicate pushdown limited to tree leaves.

        For Parquet: pyarrow skips row groups that contain no matching leaf rows
        before decompressing any data — peak RAM scales with the number of
        matching rows, not the total rows in the file.
        For CSV: loads all rows then filters (no pushdown possible).

        Returns a binarized DataFrame indexed by the obs index column.
        """
        leaf_ids = {str(l) for l in leaf_names}
        df = load_trait_columns_filtered(
            self._obs_path,
            self._obs_all_cols,
            self._obs_index_col,
            row_ids=leaf_ids,
        )
        return df

        

    def _check_pastml_data(self):
        """
        Checks for a well-formed pastml file with all necessary column labels
        [gene, gains, losses, dist]
        """
        assert "gene" in self.pastml, "pastml file should have label `gene`"
        assert "gains" in self.pastml, "pastml file should have label `gains`"
        assert "losses" in self.pastml, "pastml file should have label `losses`"
        assert "dist" in self.pastml, "pastml file should have label `dist`"
        assert "loss_dist" in self.pastml, "pastml file should have label `loss_dist`"

    def initialize_simulation_parameters(self, prevalence_threshold = 0.00, collapse_threshold = 0.000, run_traits = 0, vars = None, targets = None, pre_filter = True):
        """
        Load the tree and observed traits, and enumerate the pairs to test.
        Must be run before each simulation.
        """
        if not self.tree:
            self.tree = Tree(self.treefile, 1)
        assert(type(self.tree) == TreeNode)

        def check_internal_node_names(tree):
            internal_names = set()
            for node in tree.traverse():
                if not node.is_leaf():
                    if node.name in internal_names:
                        return False
                    internal_names.add(node.name)
            return True
        if not check_internal_node_names(self.tree):
            for idx, node in enumerate(self.tree.iter_descendants("levelorder")):
                if not node.is_leaf():
                    name = f"internal_{idx}"
                    node.name = name

        # If obs was deferred, load now — filtered to tree leaves only
        if getattr(self, '_obs_lazy', False) and self.obsdf is None:
            print("Loading obs matrix (filtered to tree leaves) ...", flush=True)
            self.obsdf = self._load_obs_filtered_to_leaves(
                set(self.tree.get_leaf_names())
            )
            self._binarize_obs()

        self.obsdf_modified = self._collapse_tree_tips(collapse_threshold)
        if not vars: vars = self.obsdf_modified.columns
        if not targets: targets = self.obsdf_modified.columns
        if run_traits > 0:
            vars = vars[:run_traits]
            targets = targets[run_traits:]
            self.run_trait_names = list(vars)
        else:
            self.run_trait_names = None
        self.set_pairs(vars,targets, prevalence_threshold=prevalence_threshold, pre_filter = pre_filter)

    def set_pairs(self, vars, targets, prevalence_threshold: float = 0.00, batch_size = 1000, pre_filter = True):
        self.pairs = self._get_pair_data(self.obsdf_modified[vars],self.obsdf_modified[targets], prevalence_threshold=prevalence_threshold,batch_size=batch_size,pre_filter = pre_filter)


    def _collapse_tree_tips(self, threshold):
        """
        Combine leaves i,j of the obeserved trait dataframe, `obsdf`, for all leaves within
        a distacnce of threshold from eachother. Does not mutate original obsdf 

        :param threshold: a fraction of the longest branch length from root to tip.
                          ``threshold <= 0`` (the default) disables collapsing: the tree is
                          only pruned to the samples present in ``obsdf``.
        :returns: new dataframe of combined leaves, rows in tree leaf order
        """
        assert(type(self.tree) == TreeNode)
        tree_leaves = set(self.tree.get_leaf_names())
        keep = [i for i in self.obsdf.index if i in tree_leaves]
        self.tree.prune(keep, preserve_branch_length=True)
        if threshold <= 0:
            # Previously `distance <= 0` still merged sister tips joined by
            # zero-length branches (common in PanX / NJ trees), keeping one
            # tip's traits and discarding the other's, in an order that
            # depended on memory addresses.  Threshold 0 now means "no merge".
            return self.obsdf.loc[self.tree.get_leaf_names()].copy()

        threshold = self.tree.get_distance(self.tree,self.tree.get_farthest_leaf()[0]) * threshold
        obsdf = self.obsdf.copy()
        # Ordered queue (dict keys keep insertion order) so the result is
        # deterministic; a set of nodes iterates in memory-address order.
        node_queue = dict.fromkeys(self.tree.get_leaves())
        to_prune = {}
        while(node_queue):
            current_node: TreeNode = next(iter(node_queue))
            del node_queue[current_node]
            sisters = current_node.get_sisters()
            if not sisters:
                to_prune[current_node] = None
                continue
            sibling: TreeNode = sisters[0]
            if not sibling.is_leaf():
                to_prune[current_node] = None
                continue
            distance = current_node.dist + sibling.dist
            if distance <= threshold:
                if current_node.up:
                    # Choosing first node seen as rep
                    obsdf.loc[current_node.up.name] = obsdf.loc[current_node.name]
                    node_queue[current_node.up] = None
            else:
                to_prune[current_node] = None
                to_prune[sibling] = None
            node_queue.pop(sibling, None)

        self.tree.prune(list(to_prune), preserve_branch_length= True)
        obsdf[obsdf>1]=1
        return obsdf.loc(axis = 0)[[n.name for n in self.tree.get_leaves()]]

    @staticmethod
    def count_unique_pairs(vars, targets) -> int:
        """Number of distinct unordered pairs {a, b}, a != b, with a in vars and b in targets.

        Ordered pairs with a != b number |V||T| - |I| (I = V & T); those with
        both members in I appear twice, so subtract |I|(|I|-1)/2 once more.
        All-vs-all (V == T, n traits) gives n(n-1)/2; disjoint sets give |V||T|.
        """
        n_shared = len(set(vars) & set(targets))
        return len(vars) * len(targets) - n_shared - n_shared * (n_shared - 1) // 2

    def _get_pair_data(self, vars: pd.DataFrame, targets: pd.DataFrame, prevalence_threshold: float = 0.00, batch_size = 1000, pre_filter = False) -> np.ndarray:
        """
        Unordered pairs (var, target), var != target, of traits with prevalence above a
        given threshold (and, with pre_filter, Fisher p < 0.05).  Also sets total_tests.

        :param prevalence_threshold: Minimum prevalence for traits to be included [0,1]
        :returns: (n_pairs, 2) NumPy array of trait names
        """

        # Filter by prevalence
        vars_np = vars.to_numpy()
        targets_np = targets.to_numpy()
        var_cols = np.array(vars.columns)
        target_cols = np.array(targets.columns)

        valid_vars_mask = (np.nansum(vars_np, axis=0) >= prevalence_threshold * vars_np.shape[0])
        valid_targets_mask = (np.nansum(targets_np, axis=0) >= prevalence_threshold * targets_np.shape[0])

        valid_vars = var_cols[valid_vars_mask]
        valid_targets = target_cols[valid_targets_mask]

        if valid_vars.size == 0 or valid_targets.size == 0:
            return np.array([])

        def fisher_significant_pairs(vars: pd.DataFrame, targets: pd.DataFrame, valid_vars, valid_targets, pval_threshold: float = 0.05):
            X_raw = vars.to_numpy()
            Y_raw = targets.to_numpy()
            X_valid = np.isfinite(X_raw)
            Y_valid = np.isfinite(Y_raw)
            X = np.where(X_valid, X_raw > 0, False)
            Y = np.where(Y_valid, Y_raw > 0, False)

            # Per-pair jointly-valid tip counts
            n = X_valid.astype(np.float64).T @ Y_valid.astype(np.float64)
            a = X.astype(np.float64).T @ Y.astype(np.float64)
            # Marginals restricted to jointly-valid tips
            sX_valid = X.astype(np.float64).T @ Y_valid.astype(np.float64)
            sY_valid = X_valid.astype(np.float64).T @ Y.astype(np.float64)

            b = sX_valid - a
            c = sY_valid - a

            row1 = a + b
            row2 = n - row1
            col1 = a + c

            def logC(n, k):
                return loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1)

            logp_obs = logC(row1, a) + logC(row2, col1 - a) - logC(n, col1)
            p_obs = np.exp(logp_obs)

            p_two = np.minimum(1.0, 2 * p_obs)
            p_two[~np.isfinite(p_two)] = 1.0

            sig_mask = p_two < pval_threshold

            i_idx, j_idx = np.where(sig_mask)

            sig_pairs = np.column_stack((valid_vars[i_idx], valid_targets[j_idx]))
            sig_pvals = p_two[i_idx, j_idx]

            return sig_pairs, sig_pvals
        
        # Filter by fishers exact test if prefilter enabled
        if pre_filter:
            pairs, pvals = fisher_significant_pairs(vars[valid_vars],targets[valid_targets],valid_vars,valid_targets)
        else:
            X, Y = np.meshgrid(valid_vars, valid_targets, indexing='ij')
            pairs = np.column_stack((X.ravel(), Y.ravel()))
        
        keep, seen = [], set()
        for a, b in pairs:
            if a == b or (b, a) in seen:
                continue
            seen.add((a, b))
            keep.append((a, b))
        pairs = np.array(keep)

        self.total_tests = self.count_unique_pairs(valid_vars, valid_targets)

        if len(pairs) == 0:
            return np.array([])
        return pairs

    def run_simulation(self, cores=-1, include_flagged=True, seed=None, trials=512,
                       refine_p=0.01, refine_max_pairs=5000, refine_n=32768, composite=False):
        """
        Simulate each trait's null and test every pair (results in self.result).

        The null: each trait evolves on the tree with its marginal-reconstruction
        rates (exact two-state transitions on every branch, branch lengths capped at
        the IQR bound used for the rate denominators), ``trials`` replicates per trait.
        Pairs are scored with the GSC-weighted anchored test (fastsim.run_anchored).

        :param cores: unused (kept for call compatibility; Numba uses all cores).
        :param include_flagged: If True (default), pairs involving traits whose null
                                distribution may be miscalibrated are tested normally and
                                marked null_calibrated=False.  If False, those pairs are
                                excluded from the results (and counted as p=1 in
                                multiple-testing correction).
        :param seed: Optional int for reproducible results.
        :param trials: Null replicates per trait.
        :param refine_p: Pairs with p below this are re-tested with refine_n fresh
                         replicates and a GPD tail (0 or None disables).
        :param refine_max_pairs: At most this many smallest-p pairs are re-tested.
        :param refine_n: Replicates per trait when re-testing.
        :param composite: Also require significance under a null confining both traits to
                          the union of their MRCA clades (reports the larger p).
        """
        self._trials = trials
        self._refine_n = refine_n
        self._anchored_opts = dict(trials=trials, refine_p=refine_p or None,
                                   refine_max_pairs=refine_max_pairs, refine_n=refine_n,
                                   composite=composite)
        self._simulate_and_evaluate(include_flagged=include_flagged, seed=seed)

    def _simulate_and_evaluate(self, alpha=0.05, include_flagged=True, seed=None):
        traits_to_simulate = np.unique(self.pairs.flatten())

        # The reconstruction skips constant traits (< 2 unique states), so they are absent
        # from self.pastml. Drop any pairs where either trait is missing so that
        # those pairs fall into the p=1 bucket in _multiple_test_correction.
        pastml_traits = set(self.pastml.index)
        missing = [t for t in traits_to_simulate if t not in pastml_traits]
        if missing:
            import warnings
            preview = missing[:5]
            warnings.warn(
                f"{len(missing)} trait(s) absent from the ancestral reconstruction (likely constant) "
                f"and will be skipped: {preview}{'...' if len(missing) > 5 else ''}"
            )
            valid_mask = (
                np.isin(self.pairs[:, 0], list(pastml_traits)) &
                np.isin(self.pairs[:, 1], list(pastml_traits))
            )
            self.pairs    = self.pairs[valid_mask]
            traits_to_simulate = np.unique(self.pairs.flatten())

        if len(self.pairs) == 0:
            self._no_pairs("no trait pair has both traits in the ancestral reconstruction")
            return

        traits_to_simulate_pastml = self.pastml.loc[traits_to_simulate]

        # ------------------------------------------------------------------
        # Detect traits whose Poisson null distribution is systematically
        # miscalibrated (sparse events + subsize asymmetry).
        #
        # include_flagged=True (default): simulate normally but annotate
        #   results with null_calibrated=False so users can distinguish them.
        # include_flagged=False: remove their pairs from the results; they
        #   fall into the p=1 bucket in _multiple_test_correction.
        # ------------------------------------------------------------------
        self.flagged_traits = flag_uncalibratable_traits(
            traits_to_simulate_pastml, n_tips=len(self.obsdf_modified))
        if not self.flagged_traits.empty:
            flagged_genes = set(self.flagged_traits['gene'])
            n_flagged = len(flagged_genes)
            if not include_flagged:
                print(
                    f"[SimPhyNI] Flagging {n_flagged} trait(s) with miscalibrated "
                    f"null distributions. --no-include-flagged is set: their pairs are "
                    f"excluded from the results (p=1 in correction). "
                    f"Access via Sim.flagged_traits for details."
                )
                keep_pairs = (
                    ~np.isin(self.pairs[:, 0], list(flagged_genes)) &
                    ~np.isin(self.pairs[:, 1], list(flagged_genes))
                )
                self.pairs         = self.pairs[keep_pairs]
                if len(self.pairs) == 0:
                    self._no_pairs("every pair involves a flagged trait and --no-include-flagged is set")
                    return
                traits_to_simulate = np.unique(self.pairs.flatten())
                traits_to_simulate_pastml = self.pastml.loc[traits_to_simulate]
            else:
                print(
                    f"[SimPhyNI] Flagging {n_flagged} trait(s) with miscalibrated "
                    f"null distributions. Their pairs are simulated and marked "
                    f"null_calibrated=False in the results. "
                    f"Access via Sim.flagged_traits for details."
                )
        else:
            self.flagged_traits = pd.DataFrame()  # empty but consistent

        # Track which pairs involve a flagged trait so we can annotate results
        # after simulation when include_flagged=True.
        if include_flagged and not self.flagged_traits.empty:
            _fg = set(self.flagged_traits['gene'])
            self._flagged_pair_mask = (
                np.isin(self.pairs[:, 0], list(_fg)) |
                np.isin(self.pairs[:, 1], list(_fg))
            )
        else:
            self._flagged_pair_mask = np.zeros(len(self.pairs), dtype=bool)

        from .fastsim import run_anchored
        mapping = {t: k for k, t in enumerate(traits_to_simulate_pastml.index)}
        names = np.asarray(traits_to_simulate_pastml.index)
        pairs_index = np.vectorize(mapping.__getitem__)(self.pairs) if len(self.pairs) else \
            np.zeros((0, 2), dtype=int)
        obs_traits = self.obsdf_modified.reindex(index=[l.name for l in self.tree],
                                                 columns=traits_to_simulate_pastml.index).to_numpy()
        res = run_anchored(self.tree, traits_to_simulate_pastml, pairs_index, obs_traits,
                           branch_cap=iqr_branch_cap(self.tree), seed=seed, **self._anchored_opts)
        res.insert(0, 'second', names[pairs_index[:, 1]])
        res.insert(0, 'first', names[pairs_index[:, 0]])
        self.simulation_result = res
        self.simulation_result['T1'] = self.simulation_result['first']
        self.simulation_result['T2'] = self.simulation_result['second']

        # Annotate rows for flagged-trait pairs when include_flagged=True
        self.simulation_result['null_calibrated'] = ~self._flagged_pair_mask

        self._multiple_test_correction(alpha)
    
    def _no_pairs(self, why):
        """No pair can be tested: keep an empty result so the output tables are still written."""
        print(f"[SimPhyNI] Warning: no trait pairs to test ({why}). Writing empty result tables. "
              f"Check the prevalence filters (--min-prev/--max-prev), --run-traits and that at "
              f"least two traits vary across the tree.")
        self.simulation_result = pd.DataFrame()
        self.result = pd.DataFrame(columns=['T1', 'T2', 'direction', 'effect size', 'prevalence_T1',
                                            'prevalence_T2', 'pval_naive', 'pval_bh', 'pval_by',
                                            'pval_bonf', 'null_calibrated'])

    def _multiple_test_correction(self,alpha = 0.05):
        # get uncorrected results
        res = self.simulation_result
        prev = self.obsdf_modified.mean()
        res['prevalence_T1'] = res['first'].map(prev)
        res['prevalence_T2'] = res['second'].map(prev)
        res['effect size'] = abs(res['effect size'])

        # ---- corrections ----
        pvals = res['p-value'].values 
        simulated_pairs = len(pvals)
        filtered_pairs = self.total_tests - len(pvals)
        pvals = np.concatenate((np.array(pvals),np.full(filtered_pairs, 1.0)))

        # Benjamini-Hochberg
        res['pval_bh'] = sm.multipletests(pvals, alpha=alpha, method='fdr_bh')[1][:simulated_pairs]

        # Benjamini-Yekutieli
        res['pval_by'] = sm.multipletests(pvals, alpha=alpha, method='fdr_by')[1][:simulated_pairs]

        # Bonferroni
        res['pval_bonf'] = sm.multipletests(pvals, alpha=alpha, method='bonferroni')[1][:simulated_pairs]

        # Naive (just keep the original p-value)
        res['pval_naive'] = res.loc[:,'p-value'][:simulated_pairs]

        base_cols = ['T1','T2','direction','effect size',
                     'prevalence_T1','prevalence_T2',
                     'pval_naive','pval_bh','pval_by','pval_bonf']
        if 'null_calibrated' in res.columns:
            base_cols.append('null_calibrated')
        if 'effect_lor' in res.columns:
            # Empirical-Bayes shrinkage of effect sizes (adaptive shrinkage):
            # posterior mean effect and local false sign rate, for ordering.
            from .shrinkage import shrink
            m_, sd_, lfsr_, _ = shrink(res['effect_lor'].to_numpy(), res['effect_se'].to_numpy())
            res['effect_shrunk'] = m_
            res['lfsr'] = lfsr_
        base_cols += [c for c in ('obs_stat', 'effect_lor', 'effect_se', 'effect_shrunk', 'lfsr',
                                  'gated', 'p_region', 'refined') if c in res.columns]
        self.result = res[base_cols]
        

    # ------------------------------------------------------------------
    # Output tables
    # ------------------------------------------------------------------
    COMPACT_COLUMNS = ['T1', 'T2', 'direction', 'effect_shrunk', 'lfsr', 'pval_bh', 'pval_by',
                       'prevalence_T1', 'prevalence_T2', 'n_both', 'co_confined', 'null_calibrated']
    LONG_COLUMNS = ['T1', 'T2', 'direction', 'n_tips', 'n_both', 'n_T1_only', 'n_T2_only',
                    'n_neither', 'prevalence_T1', 'prevalence_T2', 'weighted_lor', 'null_mean',
                    'null_sd', 'effect_lor', 'effect_z', 'effect_shrunk', 'lfsr', 'pval_naive',
                    'pval_bh', 'pval_by', 'pval_bonf', 'refined', 'n_null', 'null_calibrated',
                    'confined_T1', 'confined_T2', 'co_confined', 'changes_T1', 'changes_T2']
    TRAIT_COLUMNS = ['trait', 'n_tips', 'n_present', 'prevalence', 'est_gains', 'est_losses',
                     'root_state', 'confined', 'cover_frac', 'cover_clades', 'null_calibrated',
                     'n_pairs_tested', 'n_significant_pos', 'n_significant_neg']

    def build_outputs(self, confinement_max_frac=0.35):
        """Return (long, compact, traits) DataFrames.

        long    : one row per tested pair with every field (see the user guide)
        compact : the fields needed to select and rank associations
        traits  : one row per tested trait
        """
        from .confinement import trait_confinement, pair_co_confined
        if getattr(self, 'result', None) is None or len(self.result) == 0:
            return (pd.DataFrame(columns=self.LONG_COLUMNS),
                    pd.DataFrame(columns=self.COMPACT_COLUMNS),
                    pd.DataFrame(columns=self.TRAIT_COLUMNS))
        res = self.result.copy()
        t1 = res['T1'].astype(str).to_numpy(); t2 = res['T2'].astype(str).to_numpy()
        obs = self.obsdf_modified.copy()
        obs.columns = obs.columns.astype(str)
        traits = sorted(set(t1) | set(t2))
        V = obs[traits].notna().to_numpy()                       # tip has a value
        X = (obs[traits].to_numpy() > 0.5)
        col = {t: k for k, t in enumerate(traits)}
        i = np.array([col[a] for a in t1]); j = np.array([col[b] for b in t2])
        n1 = X.sum(0)
        # pairwise-complete 2x2 tables: tips missing either trait are left out
        Xf, Vf = X.astype(np.float32), V.astype(np.float32)
        n_both = np.empty(len(res), np.int64); n_pair = np.empty(len(res), np.int64)
        n1_pair = np.empty(len(res), np.int64); n2_pair = np.empty(len(res), np.int64)
        if len(traits) <= 8000:
            n_both[:] = np.rint((Xf.T @ Xf)[i, j]); n_pair[:] = np.rint((Vf.T @ Vf)[i, j])
            XV = Xf.T @ Vf
            n1_pair[:] = np.rint(XV[i, j]); n2_pair[:] = np.rint(XV[j, i])
        else:
            for c0 in range(0, len(res), 200_000):
                sl = slice(c0, c0 + 200_000)
                a_, b_ = i[sl], j[sl]
                n_both[sl] = (X[:, a_] & X[:, b_]).sum(0); n_pair[sl] = (V[:, a_] & V[:, b_]).sum(0)
                n1_pair[sl] = (X[:, a_] & V[:, b_]).sum(0); n2_pair[sl] = (X[:, b_] & V[:, a_]).sum(0)
        long = pd.DataFrame({'T1': t1, 'T2': t2})
        long['direction'] = res['direction'].to_numpy()
        long['n_tips'] = n_pair
        long['n_both'] = n_both
        long['n_T1_only'] = n1_pair - n_both
        long['n_T2_only'] = n2_pair - n_both
        long['n_neither'] = n_pair - n1_pair - n2_pair + n_both
        long['prevalence_T1'] = res['prevalence_T1'].to_numpy()
        long['prevalence_T2'] = res['prevalence_T2'].to_numpy()
        if 'obs_stat' in res.columns:
            long['weighted_lor'] = res['obs_stat'].to_numpy()
            long['null_mean'] = (res['obs_stat'] - res['effect_lor']).to_numpy()
            long['null_sd'] = res['effect_se'].to_numpy()
            long['effect_lor'] = res['effect_lor'].to_numpy()
        long['effect_z'] = (res['effect size'].abs() * res['direction']).to_numpy()
        for c in ('effect_shrunk', 'lfsr'):
            long[c] = res[c].to_numpy() if c in res.columns else np.nan
        for c in ('pval_naive', 'pval_bh', 'pval_by', 'pval_bonf'):
            long[c] = res[c].to_numpy()
        if 'refined' in res.columns:
            long['refined'] = res['refined'].fillna(False).astype(bool).to_numpy()
            long['n_null'] = np.where(long['refined'], getattr(self, '_refine_n', 32768),
                                      getattr(self, '_trials', 512))
        if 'p_region' in res.columns:
            long['p_region'] = res['p_region'].to_numpy()
            long['gated'] = res['gated'].fillna(False).astype(bool).to_numpy()
        long['null_calibrated'] = res['null_calibrated'].to_numpy() if 'null_calibrated' in res.columns else True
        # descriptive lineage confinement
        conf, cover = trait_confinement(self.tree, obs[traits], max_frac=confinement_max_frac)
        cmap = dict(zip(conf['trait'], conf['confined']))
        long['confined_T1'] = [cmap.get(a, False) for a in t1]
        long['confined_T2'] = [cmap.get(b, False) for b in t2]
        long['co_confined'] = pair_co_confined(conf, cover, t1, t2)
        # estimated number of changes per trait (ancestral reconstruction)
        P = self.pastml
        ch = (P['gains'] + P['losses']) if {'gains', 'losses'} <= set(P.columns) else pd.Series(dtype=float)
        ch.index = ch.index.astype(str)
        long['changes_T1'] = ch.reindex(t1).to_numpy()
        long['changes_T2'] = ch.reindex(t2).to_numpy()
        # order: significance, then size of the shrunken effect
        key = long['effect_shrunk'].abs() if long['effect_shrunk'].notna().any() else long['effect_z'].abs()
        long = long.assign(_k=-key).sort_values(['pval_bh', '_k'], kind='stable').drop(columns='_k').reset_index(drop=True)
        compact = long[[c for c in self.COMPACT_COLUMNS if c in long.columns]].copy()
        if compact['effect_shrunk'].isna().all():
            compact['effect_shrunk'] = long['effect_z']
        # per-trait table
        sig = long[long['pval_bh'] < 0.05]
        def _count(df, d):
            s1 = df[df['direction'] == d]
            return pd.concat([s1['T1'], s1['T2']]).value_counts()
        pos, neg = _count(sig, 1), _count(sig, -1)
        tested = pd.concat([long['T1'], long['T2']]).value_counts()
        flagged = set(self.get_flagged_traits()['gene']) if not self.get_flagged_traits().empty else set()
        tt = pd.DataFrame({'trait': traits})
        tt['n_tips'] = V.sum(0)
        tt['n_present'] = n1
        tt['prevalence'] = n1 / np.maximum(V.sum(0), 1)
        tt['est_gains'] = P['gains'].reindex(traits).to_numpy() if 'gains' in P else np.nan
        tt['est_losses'] = P['losses'].reindex(traits).to_numpy() if 'losses' in P else np.nan
        tt['root_state'] = P['root_state'].reindex(traits).to_numpy() if 'root_state' in P else np.nan
        tt = tt.merge(conf, on='trait', how='left')
        tt['null_calibrated'] = ~tt['trait'].isin(flagged)
        tt['n_pairs_tested'] = tested.reindex(traits).fillna(0).astype(int).to_numpy()
        tt['n_significant_pos'] = pos.reindex(traits).fillna(0).astype(int).to_numpy()
        tt['n_significant_neg'] = neg.reindex(traits).fillna(0).astype(int).to_numpy()
        tt = tt.sort_values(['n_significant_pos', 'n_significant_neg'], ascending=False).reset_index(drop=True)
        return long, compact, tt

    def write_outputs(self, outdir, fmt='csv', prefix='simphyni'):
        """Write <prefix>_results (compact), <prefix>_results_long and <prefix>_traits."""
        from pathlib import Path
        outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
        long, compact, traits = self.build_outputs()
        ext = 'parquet' if fmt == 'parquet' else 'csv'
        paths = {}
        for name, df in (('results', compact), ('results_long', long), ('traits', traits)):
            f = outdir / f'{prefix}_{name}.{ext}'
            if ext == 'parquet':
                df.to_parquet(f, index=False)
            else:
                df.to_csv(f, index=False)
            paths[name] = f
        self._outputs = (long, compact, traits)
        return paths

    def get_results(self):
        return self.get_top_results(top = len(self.result['T1']))

    def get_flagged_traits(self) -> pd.DataFrame:
        """
        Return traits excluded from simulation due to miscalibrated null
        distributions (subsize asymmetry or rate inflation).

        Returns an empty DataFrame if no traits were flagged, or if
        run_simulation() has not been called yet.
        """
        return getattr(self, 'flagged_traits', pd.DataFrame())
    
    def get_top_results(self, top = 15, direction: Literal[-1,0,1]=0, by: Literal['p-value','effect size']='effect size'):
        res = self.result
        if direction != 0:
            res = res[res['direction'] == direction]
        return res.sort_values(by=(by if (by != 'p-value') else 'pval_naive'), ascending=(by == 'p-value')).head(top)
    


