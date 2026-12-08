#!/bin/bash
# Submit the OLR extraction (hackathon env) and, once each model's OLR is
# complete, its TOOCAN run (toocan env). Settings in common.sh; override them
# from the environment for a test, e.g.
#   OUT_ROOT=/work/.../toocan_test START=2020-03-01T01 END=2020-03-04T00 VOLUME=24 TRACK_SPLIT=period ./submit.sh
# The OLR extraction alone: sbatch extract_olr.sh; TOOCAN after a running extraction:
#   sbatch --dependency=aftercorr:<extract job id> run_toocan.sh
set -o errexit -o nounset -o pipefail
cd /home/m/m301049/wivern_retrieval/scripts/toocan
mkdir -p logs
JID=$(sbatch --parsable extract_olr.sh)
echo "extraction: $JID"
# aftercorr: task i of TOOCAN starts when task i of the extraction succeeded
sbatch --parsable --dependency=aftercorr:$JID run_toocan.sh | sed 's/^/toocan: /'
