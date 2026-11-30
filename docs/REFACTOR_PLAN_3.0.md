# Refactor plan: trim SimPhyNI to the 3.0 default pipeline

Branch `refactor/trim-3.0`, off `release/v3.0.0rc1` (`c1c7a36`). Goal: keep the top-benchmarked
3.0 functionality and remove legacy and prototype code. Older behaviour stays available from git
history (tags `v2.0.0`, `v1.0.x`). The result is released as **3.0.0rc2**.

## What stays (the default path)

```
simphyni run  →  Snakefile: reformat_csv → reformat_tree → ancestral_reconstruction → SimPhyNI
  ACR:   fast_binary_acr (Numba F81, ML) + _vectorized_stats → FLOW marginal rates
  null:  TreeSimulator → fastsim.run_anchored: sim_bit_fast (exact two-state), anchored
         GSC-weighted scoring, exact counts + GPD tail, refinement (p < 0.01, 32,768 replicates),
         NA support (_score_masked)
  out:   shrinkage (effect_shrunk, lfsr), confinement (co_confined), plotting,
         simphyni_results / _long / _traits (csv | parquet)
```

Also kept:
- **Options:** `--composite`, `--include-flagged` (`flag_uncalibratable_traits`), `--branch-cap iqr`,
  `--trials`, `--refine-*`, `--seed`, `--run-traits`, `--min-prev`/`--max-prev`, `--output-format`,
  `--save-object`, `--plot`, `--profile`.
- **Infrastructure:** prefilter code, ACR `acr_mode=empirical`, `download-examples`,
  `download-cluster-profile`.
- **API:** `TreeSimulator` and `build_sim_params(counting, subsize)` as documented in the user guide §9.

## Removals

| Step | What | ~Lines |
|---|---|---|
| A | Dead code: `Simulation/Utils.py`; `TreeSimulator.plot_results/plot_effect_size/plot_volcano/plot_heatmap_subset/_get_pair_data2`; `fastsim._kde_tails`; `fast_binary_acr.configure_numba_threads/_get_physical_cores/joint_states_series`; ACR `prefiltering()` and `--summary_file` | 450 |
| B1 | Legacy PastML CLI pipeline: Snakefile rules `pastml`/`aggregatepastml`, `reconstruction_method`; `run_pastml.py`, `GL_tab.py`, `countgainloss_tab.py` | 450 |
| B2 | PastML engine inside the ACR script (`--pastml`/`use_pastml`, `reconstruct_trait`, path mask, process pool, `SIMPHYNI_ACR_LOOP`, `count_joint_stats`, `count_all_marginal_stats`, `--short`, JOINT/MPPA-only modes), and unused ACR columns (markov, entropy, nofilter, thresh, `_p`, `_path`). Kept columns: gains, losses, count, root_state, gains_flow, losses_flow, gain/loss_subsize_marginal, dist_marginal, loss_dist_marginal, root_prob | 900 |
| B3 | `--null legacy`: `sim_bit`, `simulate_glrates_bit` legacy body, `compres`, `process_batch`, KDE helpers and bit-shift kernels, `condition_on_prevalence/footprint`, `fitch_changes_packed`, `build_clade_mask`, phylogroup masks; emergence/eligibility/condition/oversample/gamma/mask plumbing in `tree_simulator`, `runSimPhyNI`, the Snakefile and the CLI; non-FLOW tables in `build_sim_params` | 1,500 |
| B4 | Prototype nulls: `uncertainty.py` (move `gsc_weights` into `fastsim`), `hidden.py`, unreachable `fastsim` branches (hidden*/sup/soft_adaptive/dist/adaptive lineage, `refine_mode='mc'`, `tail='kde'`, `refine_tiers`, `confined_traits`), `testable_filter`; `simulate_glrates_bit` becomes a thin call to `run_anchored` | 1,250 |
| B6 | Sharded ACR: `split_traits.py`, the `acr_shard_size` Snakefile block (also probably broken: two rules write the same output) | 130 |
| C | Non-default null options (default chosen, user had no preference): `--null anchored` and `--gate-p` (`overlap_gate`, `nn_similarity`, `_nearest`, `tip_distance_matrix`; `--composite` threshold fixed at 0.05), `--combine mean`, `--branch-cap none`, `--lineage soft_auto/soft/mrca` (`choose_tau`, `lineage_multipliers`, `trait_clades`, `node_distances`, `clade_spread`, `scale_subsizes`) | 250 |
| API | Legacy exports from `simphyni/__init__.py` (`sim_bit`, `compres`, `build_clade_mask`, `pair_statistics` beyond `_log_odds_ratio_statistic`), `collapse_threshold` | — |
| Deps | `pastml`, `itolapi`, `biopython`, `pydantic`, `pydantic-core`, `annotated-types`, `jinja2`, `markupsafe`, `joblib`, `seaborn`, `scikit-learn`; `setuptools`/`wheel` as runtime deps (pyproject.toml, conda recipe) | — |
| Move | `benchmarks_large/`, `candidates/` to the `dev` branch; untrack `.DS_Store` | 1,400 |

Estimate: `simphyni/` goes from about 8,900 to about 4,100 lines, and `tests/` from about 4,700 to about
2,400 (legacy-only tests deleted, formula tests ported). About 8,500 of 16,500 tracked lines are
removed in total.

## Bugs fixed on the way

1. `cluster_profile/config.yaml` sets resources for `pastml`/`aggregatepastml`, not the rule that
   runs (`ancestral_reconstruction`), so on SLURM the ACR rule gets the defaults.
2. `simphyni/envs/simphyni.yaml` pins `simphyni==1.0.1`, so `--use-conda` runs would execute 1.0.1.
3. Hidden flags under the default null: `--condition`/`--oversample` and most `--emergence` modes are
   ignored, and `--eligibility`/`--emergence mrca` rescale `gain_subsize` without passing their masks
   to `run_anchored`. These flags are removed in B3/C.

## Safety net

1. **Golden outputs before any change** (current HEAD, fresh `pip install -e .`, `--cores 4`). The
   S. epidermidis example with `--seed 1` in these variants: default, `--composite`, `-r 2`,
   `--output-format parquet`, `--no-include-flagged`, and an NA-injected copy of the trait table.
2. **Regression test** (pytest, marked `slow`). It calls the ACR and `runSimPhyNI` mains directly
   and compares all three tables and the kept ACR columns: integers, booleans and pair order exactly,
   floats at rtol 1e-9.
3. **ACR equivalence test** pinning `_vectorized_stats` against `count_joint_stats` and
   `count_all_marginal_stats`, written while those still exist. The formula tests (flow, subsize,
   dist_marginal) are then ported to `_vectorized_stats`.
4. **Full test suite** after every commit.
5. **mgwas-bench:** smoke and quick tiers with `SIMPHYNI_SRC=<this checkout>`. Metrics must match the
   3.0.0rc1 results.

## Commits (in order of risk)

1. `test:` golden fixtures, regression test, ACR equivalence test, a direct `run_anchored` smoke test
2. `chore:` dead code (A)
3. `fix:` cluster profile rule names; env yaml pin
4. `refactor(pipeline):` legacy PastML CLI rules and scripts (B1)
5. `refactor(acr):` PastML engine, loop, short mode, JOINT/MPPA-only modes, unused columns (B2); port tests
6. `refactor(acr):` sharded ACR (B6)
7. `refactor(null):` `--null legacy` and its plumbing (B3); delete or port tests
8. `refactor(null):` prototype nulls (B4); explicit imports instead of `import *` in `tree_simulator`
9. `refactor(options):` C removals; CLI help, user guide §11–12
10. `refactor:` `pair_statistics` down to one function; skip the unused obspairs computation
11. `build:` dependencies; version 3.0.0rc2 (pyproject, `_version.py`, recipe)
12. `docs:` README, user guide, CHANGELOG (3.0.0rc2), module docstrings
13. `chore:` move `benchmarks_large/` and `candidates/` to `dev`; untrack `.DS_Store`

Every commit must leave the golden-output test passing and the full suite green.
