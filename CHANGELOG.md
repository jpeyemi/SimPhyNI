# Changelog

## 3.0.1

Bug-fix release. On the example data the results are identical to 3.0.0; the fixes below change
results only in the situations they describe.

### Fixed: wrong or stale results

- **Reruns into an existing output directory** used the old trait table or tree when a new or edited
  file was given under the same sample name (the copy in `<outdir>/inputs/` was never refreshed), and
  ignored changes to `--plot`, `--include-flagged`, `--save-object` and the prefilter. Inputs are now
  refreshed whenever their content differs, and every result-changing option is tracked, so the
  sample reruns.
- **`--refine-p 0`, `--seed 0` and `--trials 0`** were treated as unset (`--refine-p 0` ran as 0.01;
  `--seed 0` ran unseeded).
- **Batch mode** ignored `--min-prev`, `--max-prev` and `--run-traits`; batch files without those
  columns (or with blank cells) now take the command-line values. Relative `Tree`/`Traits` paths are
  looked up next to the batch file first (then in the current folder, as before), and repeated
  `Sample` names are rejected.
- **Tree tips missing from the trait table** were kept as unknown tips in the ancestral
  reconstruction but pruned in the simulation, so rates were estimated on a different tree from the
  one simulated (gain and loss rates biased low). The reconstruction now uses the pruned tree.
- **Ties with the observed statistic.** Null replicates identical to the observed pattern differed
  from it by float32 rounding (~1e-7) and were not counted as ties, which made p too small, mostly
  for rare traits on small trees. Ties now use a relative tolerance (counting a near-tie only raises
  p). When the most extreme null values are all tied, the tail fit no longer extrapolates to
  p ~ 1e-10; it keeps the Monte-Carlo floor 1/(N+1).
- **Binarization** counted every value above 0 as present; it now uses the documented rule
  (above 0.5). Non-numeric values are treated as missing, with a warning.
- **Trait names** were rewritten (`gene,with,comma` became `genewithcomma`, `génè` became `gn`, and
  non-Latin names became empty and were dropped). Names are now kept exactly as given.

### Fixed: crashes

- All-numeric trait names (e.g. `1000`, `1001`) dropped every trait and crashed.
- Runs with no testable pairs (e.g. every pair flagged under `--no-include-flagged`) crashed instead
  of writing empty tables.
- `--trials` or `--refine-n` of 10 or fewer crashed the tail fit.

### Added: input checks

`simphyni run` checks the inputs before starting Snakemake and reports problems in one line: missing
files, a trait table that is not `.csv`/`.parquet`, repeated tip or trait names, fewer than two
traits, invalid `--min-prev`/`--max-prev` or `--run-traits`, too few tree tips matching the table,
and out-of-range `--trials`, `--refine-n`, `--refine-p` and `--cores`. It warns about unmatched tips,
an unrooted tree and missing branch lengths. When fewer than two traits pass the prevalence filter
the run stops with that message instead of "No traits were successfully reconstructed".

### Changed

- `--config use_pastml=...` and `--config reconstruction=...` (removed in 3.0) are now rejected, as
  the user guide states, instead of being silently ignored.
- `--dry-run` reports "Dry run finished" instead of "completed successfully".
- Tree files with any extension (`.tre`, `.tree`) are accepted.
- The bioconda recipe (`conda-recipe/bioconda/meta.yaml`) lists only the dependencies 3.0 uses; the
  3.0.0 bioconda build still carried the 2.x list, including an exact `scipy 1.14.0` pin.

## 3.0.0

The code is trimmed to the 3.0 default pipeline. Results are unchanged: the regression test
(`tests/test_golden.py`) reproduces the 3.0.0rc1 output tables and ancestral-reconstruction columns
exactly. Removed code remains in the git history (tag v3.0.0rc1).

### Removed (breaking)

- **2.x null model.** `--null legacy` and its options (`--condition`, `--oversample`, `--emergence`,
  `--eligibility`). In Python: `sim_bit`, `simulate_glrates_bit`, `compres`, `build_clade_mask` and the
  KDE, conditioning and phylogroup helpers. To reproduce 2.x results, install SimPhyNI 2.x.
- **Experimental null variants.** `--lineage`, `--null anchored`, `--gate-p`, `--combine`,
  `--branch-cap`, and the hidden-accessibility models (`Simulation/hidden.py`,
  `Simulation/uncertainty.py`). `run_simulation()` now takes `trials`, `refine_p`,
  `refine_max_pairs`, `refine_n` and `composite`.
- **PastML engine.** `--config use_pastml=True`, the PastML CLI rules and scripts, sharded
  reconstruction, and `--config reconstruction=JOINT|MPPA`. The reconstruction always uses the fast
  engine and computes both the joint and the marginal reconstruction.
- **ACR output.** The reconstruction CSV has only the 12 columns the pipeline reads (`gene`, `count`,
  `gains`, `losses`, `root_state`, `gains_flow`, `losses_flow`, `gain_subsize_marginal`,
  `loss_subsize_marginal`, `dist_marginal`, `loss_dist_marginal`, `root_prob`).
  `build_sim_params()` supports only FLOW counting with the default denominators.
- **Pair statistics.** `TreeSimulator.obspairs` and the alternative statistics in `pair_statistics`
  (only the log odds ratio remains).

### Fixed

- **Cluster profile.** `cluster_profile/config.yaml` names the current rules.
- **`--use-conda`.** `envs/simphyni.yaml` holds only dependencies, and each rule runs the installed
  SimPhyNI, so `--use-conda` runs the same version as the CLI.
- **Snakemake options.** Options passed after `--` (`simphyni run ... -- --use-conda`) reach Snakemake.
- **`--config` passthrough.** `simphyni run ... -- --config KEY=VALUE` (e.g. `acr_mode=empirical`) was
  silently ignored, because Snakemake keeps only the last `--config` and the CLI passes its own. User
  entries are now merged into the CLI's and take precedence.
- **Duplicate column.** The reconstruction CSV no longer has a duplicate `gene` column.

### Dependencies

- Removed: pastml, itolapi, biopython, pydantic, jinja2, joblib, seaborn and scikit-learn.
- Added: `six`, which ete3 needs but does not declare.

## 3.0.0rc1 (release candidate for 3.0.0)

Major release: the default null model, the result files and parts of the CLI changed, so results and
downstream scripts written for 2.x need updating. The full documentation is in
[docs/USER_GUIDE.md](docs/USER_GUIDE.md).

### Statistical method (changes results)

- **Weighted statistic.** The association statistic is a log odds ratio with phylogenetic tip weights
  (Gerstein–Sonnhammer–Chothia). A clade inherited from one gain counts about once rather than once
  per tip.
- **Anchored null.** Each observed trait is scored against its partner's simulated replicates in both
  directions, and the larger p is reported. That p is valid if either trait's model is right. No
  replicates are discarded: prevalence/footprint replicate selection is gone.
- **Exact simulator.** Each branch uses the exact two-state transition with any number of changes.
  The previous model allowed at most one change per branch.
- **Calibrated tails.** p-values come from exact Monte-Carlo counts. Beyond the most extreme replicate
  a generalized Pareto tail is used, so p-values are never extrapolated to zero. The Gaussian-KDE
  tail of 2.x was badly anticonservative below ~10⁻⁵ at genome scale.
- **Refinement.** Pairs with p < 0.01 (at most 5,000 per run) are re-tested with 32,768 fresh
  replicates.
- **Effect sizes.** New empirical-Bayes shrunken effect sizes (`effect_shrunk`) and local false sign
  rates (`lfsr`).
- **Benchmark results** (11 PanX species, BH q < 0.05):
  - synthetic recall 0.36 (2.0.0: about 0.24) with 0 false discoveries;
  - at genome scale (*E. coli*, 10.1 M pairs), no false calls among 8.3 M known-null pairs;
  - about 10× faster.

### Outputs (breaking)

- **Three tables** in csv or parquet (`--output-format`):
  - `simphyni_results`: compact columns `T1`, `T2`, `direction`, `effect_shrunk`, `lfsr`, `pval_bh`,
    `pval_by`, `prevalence_T1`, `prevalence_T2`, `n_both`, `co_confined`, `null_calibrated`;
  - `simphyni_results_long`: every field, including the 2×2 tip counts, weighted log odds ratio, null
    mean/SD, `effect_lor`, `effect_z`, `pval_naive` and `pval_bonf`, refinement, confinement and
    estimated changes;
  - `simphyni_traits`: one row per trait.
- **Column moves and renames.** `effect size` (unsigned) is replaced by `effect_z` (signed) in the long
  table. `pval_naive` and `pval_bonf` moved to the long table.
- **Sorting.** Rows are sorted by `pval_bh`, then by |`effect_shrunk`|.
- **New `co_confined` flag:** both traits confined to the same small part of the tree. It is
  descriptive, so p-values are unchanged.
- **New plots** (`--plot`): genome-scale volcano, clustered heatmap of the most-connected traits,
  p-value histogram, top traits, and per-query volcanoes. They replace the per-correction heatmaps.

### Missing values

- Blank/`NA` trait values are kept as missing (from the dev-branch NA support). The anchored test and
  the output tables use pairwise-complete data: tips missing either trait are left out of that pair's
  observed statistic, null and 2×2 counts.

### Command line

- **`--null`.** `--null default|legacy`; `legacy` reproduces the 2.x null.
- **New options:** `--output-format`, `--refine-p`, `--refine-max-pairs`, `--refine-n`, `--trials`,
  `--composite`. `--min-prev`/`--max-prev` now also accept the dashed form; the underscore form still
  works.
- **Hidden options.** Legacy-null and developer options (`--condition`, `--oversample`, `--emergence`,
  `--eligibility`, `--lineage`, …) are still accepted but hidden from `--help`.
- **Version.** `simphyni.__version__` is now defined (the conda recipe test relied on it); the version
  is set in `simphyni/_version.py`.

### Installation

- **pip on Apple Silicon.** `simphyni run` now passes `--scheduler greedy` to Snakemake (unless you
  choose a scheduler yourself). The default ILP scheduler called the CBC solver bundled with PyPI's
  `pulp`, which is an x86-only binary on macOS and failed with "Bad CPU type" on Apple Silicon Macs
  without Rosetta. The greedy scheduler needs no solver and changes nothing for SimPhyNI's workflow.
- **conda recipe.** `conda-recipe/meta.yaml` builds again: all dependencies are conda packages
  (conda-forge, plus `pastml` and `itolapi` from bioconda; conda-build does not accept a `pip:`
  block), Python 3.11–3.12 as in `pyproject.toml`, and the recipe test runs `snakemake --version`.

### Performance

- **Ancestral-reconstruction statistics** are vectorised, and Numba kernels are cached (about 2× faster).
- **Simulation and scoring** use fused Numba kernels and blocked BLAS: about 36,000 pairs/s for the
  screen.

### Migrating from 2.x

- **Selecting pairs:** use `pval_bh < 0.05` in `simphyni_results` (or `pval_by` for small analyses of
  lineage-confined genes).
- **Ranking:** use `effect_shrunk` instead of `effect size`.
- **Raw p-values** (`pval_naive`) are in `simphyni_results_long`.
- **Reproducing 2.x results:** install SimPhyNI 2.x (`--null legacy` was removed in 3.0.0).
