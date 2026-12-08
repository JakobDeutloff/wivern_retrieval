#!/bin/bash
#SBATCH --job-name=olr_extract
#SBATCH --partition=shared
#SBATCH --account=bu1562
#SBATCH --cpus-per-task=32
#SBATCH --mem=30G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/extract_%A_%a.log

# Hourly OLR of one model (array task) -> $ZARR. Resubmitting continues an
# unfinished store. Submit through submit.sh (array tasks = models, see common.sh).
set -o errexit -o nounset -o pipefail
source /home/m/m301049/wivern_retrieval/scripts/toocan/common.sh

mkdir -p "$OLR_DIR"
echo "$(date) extract $MODEL -> $ZARR ($START .. $END)"
$PY_EXTRACT -I -u "$HERE/extract_olr.py" "$MODEL" "$ZARR" "$START" "$END"
echo "$(date) done"
