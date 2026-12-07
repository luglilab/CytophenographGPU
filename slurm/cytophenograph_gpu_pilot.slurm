#!/bin/bash
#SBATCH --job-name=CytoGPU_pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/lugli/spuccio/Projects/SP026_dev_cytophenograph/TestCytophenopraphGPU/logs/cytovi_pilot_%j.out
#SBATCH --error=/home/lugli/spuccio/Projects/SP026_dev_cytophenograph/TestCytophenopraphGPU/logs/cytovi_pilot_%j.err

set -eo pipefail

PROJECT_ROOT="/home/lugli/spuccio/PycharmProjects/CytophenographGPU"
DATA_ROOT="/home/lugli/spuccio/Projects/SP055_Breakfast/Analisi1"
EXCLUDED_MARKERS="/home/lugli/spuccio/Projects/SP055_Breakfast/Analisi2/Phenograph_K_sweep/markers_excluded.txt"
OUTPUT_ROOT="/home/lugli/spuccio/Projects/SP026_dev_cytophenograph/TestCytophenopraphGPU"
RUN_DIR="${OUTPUT_ROOT}/pilot_${SLURM_JOB_ID:-manual}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

source /home/lugli/spuccio/anaconda3/etc/profile.d/conda.sh
conda activate CytophenographGPU
set -u

for path in \
    "${DATA_ROOT}/CSV" \
    "${DATA_ROOT}/InfoFile/infofile.xlsx" \
    "${EXCLUDED_MARKERS}" \
    "${PROJECT_ROOT}/cytophenograph_gpu/__main__.py"; do
    if [[ ! -e "$path" ]]; then
        echo "Required input does not exist: $path" >&2
        exit 2
    fi
done

if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing to reuse output directory: $RUN_DIR" >&2
    exit 2
fi
mkdir -p "$RUN_DIR" "${OUTPUT_ROOT}/logs"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-manual}"
echo "Python: $(python --version)"
nvidia-smi

# Select two treatment-matched samples from different EXP batches for a small
# technical pilot. The pilot checks software/GPU execution; it is not biological
# evidence and does not estimate full-cohort integration quality.
python - "${DATA_ROOT}" "${EXCLUDED_MARKERS}" "$RUN_DIR" <<'PY'
import sys
from pathlib import Path

import pandas as pd

data_root, excluded_path, run_dir = map(Path, sys.argv[1:])
metadata = pd.read_excel(data_root / "InfoFile/infofile.xlsx", dtype=str)
required = {"Sample", "EXP", "ID", "Condition", "Count"}
missing = required.difference(metadata.columns)
if missing:
    raise ValueError(f"InfoFile missing columns: {sorted(missing)}")

# T2 samples from EXP 2 and EXP 3 share same time point and treatment label.
candidates = metadata.loc[
    metadata["Sample"].str.contains("_T2_", na=False)
    & metadata["EXP"].isin(["2", "3"])
    & metadata["Condition"].eq("chemo+FMD")
].copy()
pilot = (
    candidates.sort_values(["EXP", "Sample"])
    .drop_duplicates("EXP", keep="first")
)
if pilot["EXP"].nunique() != 2 or len(pilot) != 2:
    raise ValueError(
        "Expected exactly one T2 sample from EXP 2 and EXP 3; "
        f"found {len(pilot)} rows across {pilot['EXP'].nunique()} batches"
    )
if pilot["Condition"].nunique() != 1:
    raise ValueError("Pilot samples have different treatment conditions")

csv_dir = data_root / "CSV"
pilot["Path"] = pilot["Sample"].map(lambda sample: str(csv_dir / f"{sample}.csv"))
missing_files = [path for path in pilot["Path"] if not Path(path).is_file()]
if missing_files:
    raise FileNotFoundError(f"CSV files missing: {missing_files}")
manifest = pd.DataFrame({
    "Sample": pilot["Sample"],
    "Path": pilot["Path"],
    "Batch": pilot["EXP"],
    "Donor": pilot["ID"],
    "Condition": pilot["Condition"],
})
manifest.to_csv(run_dir / "manifest.tsv", sep="\t", index=False)

header = pd.read_csv(manifest.iloc[0]["Path"], nrows=0).columns.astype(str)
excluded = {
    line.strip() for line in excluded_path.read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
}
marker_labels = {
    name: name.rsplit(" :: ", maxsplit=1)[-1].strip()
    for name in header
}
present_labels = set(marker_labels.values())
markers = [name for name in header if marker_labels[name] not in excluded]
if not markers:
    raise ValueError("No markers remain after applying exclusion list")
missing_excluded = sorted(excluded.difference(present_labels))
if missing_excluded:
    raise ValueError(f"Excluded marker labels absent from CSV panel: {missing_excluded}")
(run_dir / "markers.txt").write_text("\n".join(markers) + "\n")
print(f"Pilot samples ({len(manifest)}): {', '.join(manifest['Sample'])}")
print(f"EXP batches: {', '.join(sorted(manifest['Batch'].unique()))}")
print(f"Markers kept: {len(markers)}; excluded: {len(excluded)}")
print(f"Output: {run_dir}")
PY

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    python -m cytophenograph_gpu \
    --manifest "$RUN_DIR/manifest.tsv" \
    --markers "$RUN_DIR/markers.txt" \
    --output "$RUN_DIR/results" \
    --cofactor 5 \
    --max-epochs 30 \
    --neighbors 30 \
    --resolution 1.0

echo "GPU pilot completed: $RUN_DIR/results"
