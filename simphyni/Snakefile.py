##########################
# SNAKEFILE FOR SimPhyNI #
##########################

import os
import sys
import pandas as pd
import shutil
import filecmp
from importlib import resources

# Pre-Snakemake

with resources.as_file(resources.files("simphyni") / "scripts") as scripts_dir:
    SCRIPTS_DIRECTORY = str(scripts_dir)

with resources.as_file(resources.files("simphyni") / "envs") as envs_dir:
    ENVIRONMENT_DIRECTORY = str(envs_dir)

# Directory that contains the running simphyni package. Each rule puts it on PYTHONPATH, so a
# --use-conda run (envs/simphyni.yaml holds only the dependencies) executes the same SimPhyNI
# version as the CLI that launched it.
with resources.as_file(resources.files("simphyni")) as pkg_dir:
    PKG_ROOT = str(pkg_dir.parent)

# config keys of features removed in 3.0 (USER_GUIDE section 12): fail instead of ignoring them
_removed = {"use_pastml": "the PastML engine", "reconstruction": "JOINT/MPPA partial reconstructions"}
_used = [k for k in _removed if k in config]
if _used:
    sys.exit("Error: --config " + ", ".join(f"{k} ({_removed[k]})" for k in _used)
             + " was removed in SimPhyNI 3.0; see the user guide, section 12.")

samples_file = config.get("samples")
if samples_file is None:
    raise ValueError("Must specify samples=... via --config")

samples = pd.read_csv(samples_file)
required_cols = {"Sample", "Traits", "Tree"}
missing_cols = required_cols - set(samples.columns)
if missing_cols:
    sys.exit(f"Samples file is missing column(s): {', '.join(sorted(missing_cols))}")
samples["Sample"] = samples["Sample"].astype(str)
dup = samples["Sample"][samples["Sample"].duplicated()].unique()
if len(dup):
    sys.exit(f"Sample names must be unique; repeated: {', '.join(dup)}")

outdir = config.get("directory")
base_tmp = config.get('temp_dir', './tmp')
prefilter = 'prefilter' if str(config.get('prefilter')).lower() == 'true' else 'no-prefilter'
plot = 'plot' if str(config.get('plot')).lower() == 'true' else 'no-plot'
save_object = 'save-object' if str(config.get('save_object')).lower() == 'true' else 'no-save-object'
def _opt(key, default):
    """Config value as a string, or the default when unset or blank. 0 is a valid value."""
    v = config.get(key)
    v = "" if v is None else str(v).strip()
    return v if v and v.lower() != "none" else default
_seed = _opt('seed', '')
null_flags = (f"--trials {int(_opt('trials', '512'))} "
              + ("--composite " if str(config.get('composite', False)).lower() == 'true' else "")
              + f"--refine-p {float(_opt('refine_p', '0.01'))} "
              + f"--refine-max-pairs {int(_opt('refine_max_pairs', '5000'))} --refine-n {int(_opt('refine_n', '32768'))} "
              + f"--output-format {_opt('output_format', 'csv')} ")
RES_EXT = 'parquet' if _opt('output_format', 'csv') == 'parquet' else 'csv'
seed_flag = f'--seed {int(_seed)}' if _seed else ''
include_flagged = 'no-include-flagged' if str(config.get('include_flagged', True)).lower() == 'false' else 'include-flagged'
# Every option that changes the results is passed through params, so Snakemake's params trigger
# reruns a sample when one of them changes on an existing output directory.
RUN_FLAGS = f"--{prefilter} --{plot} --{save_object} --{include_flagged} " + null_flags + seed_flag

samples["MinPrev"] = samples.get("MinPrev", 0.05)
samples["MaxPrev"] = samples.get("MaxPrev", 0.95)
samples["MinPrev"] = samples["MinPrev"].fillna(0.05)
samples["MaxPrev"] = samples["MaxPrev"].fillna(0.95)

SAMPLE_ls = samples['Sample']
OBS_ls = samples['Traits']
TREE_ls = samples['Tree']


TRAITS_ls_raw = samples.get("run_traits", pd.Series("ALL", index=samples.index))

def parse_trait_cols(val):
    """Convert a comma-separated string to a list of ints; use [] as default."""
    if pd.isna(val) or str(val).strip() == "" or str(val).strip().upper() == "ALL":
        return []
    try:
        return [int(x) for x in str(val).split(",")]
    except ValueError:
        sys.exit(f"trait_cols must be ALL or a comma-separated list of integers, got: {val}")

TRAITS_ls = TRAITS_ls_raw.apply(parse_trait_cols)

run_dict = dict(zip(SAMPLE_ls, TRAITS_ls))
prev_dict = dict(zip(SAMPLE_ls, list(zip(samples['MinPrev'], samples['MaxPrev']))))

def copy_files_to_inputs(file_paths, names, ext=None):
    """Copy each input to <outdir>/inputs/<sample><ext>.

    The copy is refreshed whenever its content differs from the source, so a new or edited
    trait table or tree under a reused sample name is picked up (its newer mtime makes
    Snakemake rerun the sample). An identical copy is left untouched, so reruns stay cached.
    """
    input_dir = os.path.join(outdir, "inputs")
    os.makedirs(input_dir, exist_ok=True)
    for file_path, n in zip(file_paths, names):
        if not os.path.isfile(file_path):
            sys.exit(f"Input file not found for sample '{n}': {file_path}")
        destination_path = os.path.join(input_dir, f"{n}{ext or os.path.splitext(file_path)[1]}")
        if os.path.exists(destination_path) and filecmp.cmp(file_path, destination_path, shallow=False):
            continue
        shutil.copy(file_path, destination_path)
        print(f"Copied {file_path} to {destination_path}")

copy_files_to_inputs(OBS_ls, SAMPLE_ls)
# the reformat_tree rule reads <sample>.nwk whatever the tree file's extension (.tre, .tree, ...)
copy_files_to_inputs(TREE_ls, SAMPLE_ls, ext=".nwk")

# Map each sample to the file extension of its raw traits file (.csv or .parquet).
# Used by the reformat_csv rule input so both formats are accepted.
ext_dict = {
    sample: os.path.splitext(obs)[1]
    for sample, obs in zip(SAMPLE_ls, OBS_ls)
}

# Snakemake Rules

rule all:
    input:
        expand(f"{outdir}/{{sample}}/simphyni_results.{RES_EXT}", sample=SAMPLE_ls),

rule reformat_csv:
    threads: 1
    input:
        inp=lambda w: f"{outdir}/inputs/{w.sample}{ext_dict[w.sample]}"
    output:
        out=f'{base_tmp}/{{sample}}/0-formatting/{{sample}}.parquet'
    params:
        min_prev=lambda w: prev_dict.get(w.sample, (0.05, 0.95))[0],
        max_prev=lambda w: prev_dict.get(w.sample, (0.05, 0.95))[1],
        run_cols=lambda w: ",".join(map(str, run_dict.get(w.sample,[])))
    conda:
        f"{ENVIRONMENT_DIRECTORY}/simphyni.yaml"
    shell:
        # Quote script path, input, output, and string parameters
        'PYTHONPATH="{PKG_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" python "{SCRIPTS_DIRECTORY}/reformat_csv.py" "{input.inp}" "{output.out}" {params.min_prev} {params.max_prev} "{params.run_cols}"'

rule reformat_tree:
    threads: 1
    input:
        inp=f"{outdir}/inputs/{{sample}}.nwk"
    output:
        out=f"{base_tmp}/{{sample}}/0-formatting/{{sample}}.nwk"
    conda:
        f"{ENVIRONMENT_DIRECTORY}/simphyni.yaml"
    shell:
        'PYTHONPATH="{PKG_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" python "{SCRIPTS_DIRECTORY}/reformat_tree.py" "{input.inp}" "{output.out}"'

# acr_mode: optimisation mode of the fast ACR engine (fast_binary_acr).
# 'ml' (default) jointly optimises the rate scale and π₁.
# 'empirical' fixes π₁ = observed frequency (~12x faster, slightly less accurate).
# Override with:  --config acr_mode=empirical
acr_mode = config.get('acr_mode', 'ml')

rule ancestral_reconstruction:
    threads: 64
    input:
        inputsFile=rules.reformat_csv.output.out,
        tree=rules.reformat_tree.output.out
    output:
        annotation=f"{base_tmp}/{{sample}}/1-PastML-api/pastmlout.csv"
    params:
        runtype=lambda w: len(run_dict.get(w.sample, [])),
        acr_mode=acr_mode,
        prefilter=prefilter,
    conda:
        f"{ENVIRONMENT_DIRECTORY}/simphyni.yaml"
    shell:
        'PYTHONPATH="{PKG_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" python "{SCRIPTS_DIRECTORY}/run_ancestral_reconstruction.py" '
        '--inputs_file "{input.inputsFile}" '
        '--tree_file "{input.tree}" '
        '--output_csv "{output.annotation}" '
        '-r {params.runtype} '
        '--{params.prefilter} '
        '--acr_mode {params.acr_mode}'

rule SimPhyNI:
    threads: 64
    input:
        pastml=f"{base_tmp}/{{sample}}/1-PastML-api/pastmlout.csv",
        systems=rules.reformat_csv.output.out,
        tree=rules.reformat_tree.output.out
    output:
        annotation=f"{outdir}/{{sample}}/simphyni_results.{RES_EXT}"
    params:
        outdir=f"{outdir}/{{sample}}/",
        runtype=lambda w: len(run_dict.get(w.sample, [])),
        threads=lambda wildcards, threads: threads,
        flags=RUN_FLAGS,
    conda:
        f"{ENVIRONMENT_DIRECTORY}/simphyni.yaml"
    shell:
        'PYTHONPATH="{PKG_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" python "{SCRIPTS_DIRECTORY}/runSimPhyNI.py" '
        '-p "{input.pastml}" '
        '-s "{input.systems}" '
        '-t "{input.tree}" '
        '-o "{params.outdir}" '
        '-r {params.runtype} '
        '-c {params.threads} '
        '{params.flags}'