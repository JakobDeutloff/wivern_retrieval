#!/bin/bash
# Submit the OLR extraction and, once each model's OLR is complete, its TOOCAN
# run, for the models (Slurm array tasks, see common.sh) given as argument:
#   ./submit.sh 3        hsc0021 only
#   ./submit.sh 0-2      the three hackathon runs (ICON, IFS, NICAM)
# A finished OLR store is skipped, but TOOCAN overwrites an existing run.
# Settings in common.sh; override them from the environment for a test, e.g.
#   OUT_ROOT=/work/.../toocan_test START=2020-03-01T01 END=2020-03-04T00 VOLUME=24 TRACK_SPLIT=period ./submit.sh 3
set -o errexit -o nounset -o pipefail
ARRAY=${1:?usage: ./submit.sh <array tasks, e.g. 3 or 0-3>}
cd /home/m/m301049/wivern_retrieval/scripts/toocan
mkdir -p logs
JID=$(sbatch --parsable --array="$ARRAY" extract_olr.sh)
echo "extraction: $JID"
# aftercorr: task i of TOOCAN starts when task i of the extraction succeeded
sbatch --parsable --array="$ARRAY" --dependency=aftercorr:$JID run_toocan.sh | sed 's/^/toocan: /'
