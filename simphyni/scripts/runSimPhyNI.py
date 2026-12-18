#!/usr/bin/env python
import pickle
from pathlib import Path
import argparse
import pandas as pd
from simphyni import TreeSimulator
from simphyni.Simulation.simulation import build_sim_params


def main():
    # ----------------------
    # Argument Parsing
    # ----------------------
    parser = argparse.ArgumentParser(description="Run the SimPhyNI simulation and association test.")
    parser.add_argument("-p", "--pastml", required=True, help="Ancestral reconstruction CSV (run_ancestral_reconstruction.py)")
    parser.add_argument("-s", "--systems", required=True, help="Path to input traits CSV")
    parser.add_argument("-t", "--tree", required=True, help="Path to rooted Newick tree")
    parser.add_argument("-o", "--outdir", required=True, help="Output path to save the Sim object")
    parser.add_argument("-r", "--run_traits", type=int, default=0,
                        help="First run_traits traits against the rest")
    parser.add_argument("-c", "--cores", type=int, default=-1, help="number of cores for parallelization")
    parser.add_argument(
            "--prefilter",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable or disable prefiltering (default: enabled)",
        )
    parser.add_argument(
            "--plot",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Enable or disable plotting of results (default: disabled)",
        )
    parser.add_argument("--save-object", action=argparse.BooleanOptionalAction, default=False,
                        help="Saves parsable python object containing the complete analysis of each sample (Default: disabled)")
    parser.add_argument(
        "--include-flagged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Test traits whose null distribution may be miscalibrated (sparse events "
            "with highly asymmetric eligible regions). Their pairs are simulated "
            "normally and marked null_calibrated=False in the output. "
            "--no-include-flagged drops them from the results instead. "
            "(Default: enabled)"
        ),
    )
    parser.add_argument("--trials", type=int, default=512,
                        help="Null replicates per trait (default: 512)")
    parser.add_argument("--composite", action=argparse.BooleanOptionalAction, default=False,
                        help="Composite null: report max(p_whole-tree, p_pair-region) (valid if either null holds)")
    parser.add_argument("--refine-p", type=float, default=0.01,
                        help="Re-test pairs with p below this with --refine-n fresh replicates and a "
                             "GPD tail fitted to the top 1%% (default: 0.01; 0 disables)")
    parser.add_argument("--refine-max-pairs", type=int, default=5000,
                        help="At most this many smallest-p pairs are refined (default: 5000)")
    parser.add_argument("--refine-n", type=int, default=32768,
                        help="Replicates per trait in the refinement stage (default: 32768)")
    parser.add_argument("--output-format", choices=["csv", "parquet"], default="csv",
                        help="File format of the result tables (default: csv)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible simulations (default: unseeded)")
    args = parser.parse_args()

    # ----------------------
    # Load & normalise ACR parameters
    # ----------------------
    # Read without index_col so 'gene' is always a plain column.
    # gene names are text even when every trait name looks like a number (e.g. 1000, 1001)
    pastml_df = pd.read_csv(args.pastml, dtype={'gene': str})

    # If 'gene' ended up as the index name rather than a column (e.g. read with
    # index_col=0 elsewhere), promote it back to a column.
    if 'gene' not in pastml_df.columns and pastml_df.index.name == 'gene':
        pastml_df = pastml_df.reset_index()

    # Rates come from the marginal reconstruction (FLOW counting), fixed here rather than
    # exposed as an option:
    #   gains/losses = Σ max(0, P(child=1) − P(parent=1)) (and the reverse) over branches,
    #   with a P(parent=0)-weighted, IQR-capped branch-length denominator and dist_marginal
    #   as the emergence threshold.
    # FLOW needs the marginal columns written by run_ancestral_reconstruction.py; fail clearly
    # (instead of with a KeyError) on a CSV from another source.
    if 'gains_flow' not in pastml_df.columns:
        raise SystemExit(
            "SimPhyNI needs the marginal ancestral reconstruction columns (gains_flow missing); "
            "produce the ACR CSV with run_ancestral_reconstruction.py.")
    pastml_df = build_sim_params(pastml_df, counting='FLOW', subsize='ORIGINAL', no_threshold=False)

    # ----------------------
    # Simulation Setup
    # ----------------------
    Sim = TreeSimulator(
        tree=args.tree,
        pastmlfile=pastml_df,
        obsdatafile=args.systems
    )

    print("Initializing SimPhyNI...")

    Sim.initialize_simulation_parameters(
        run_traits=args.run_traits,
        pre_filter=args.prefilter
    )

    # ----------------------
    # Run Simulation
    # ----------------------
    print("Running SimPhyNI analysis...")
    Sim.run_simulation(include_flagged=args.include_flagged, seed=args.seed,
                       trials=args.trials, refine_p=args.refine_p,
                       refine_max_pairs=args.refine_max_pairs, refine_n=args.refine_n,
                       composite=args.composite)

    # ----------------------
    # Save Outputs
    # ----------------------
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.save_object:
        with open(output_dir / 'simphyni_object.pkl', 'wb') as f:
            pickle.dump(Sim, f)

    paths = Sim.write_outputs(output_dir, fmt=args.output_format)
    print("Simulation completed. Wrote " + ", ".join(str(p) for p in paths.values()))

    if args.plot and len(Sim._outputs[0]) == 0:
        print("No pairs were tested; skipping plots.")
    elif args.plot:
        from simphyni.plotting import summary_plots
        long, _, traits = Sim._outputs
        query = list(Sim.run_trait_names) if args.run_traits > 0 and getattr(Sim, 'run_trait_names', None) else None
        made = summary_plots(long, traits, output_dir, query_traits=query)
        print("Plots: " + ", ".join(str(m) for m in made))


if __name__ == '__main__':
    main()
