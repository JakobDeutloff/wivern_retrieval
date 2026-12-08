#!/bin/bash
#SBATCH --job-name=toocan
#SBATCH --partition=shared
#SBATCH --account=bu1562
#SBATCH --array=0-2
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/toocan_%A_%a.log

# TOOCAN on the hourly OLR of one model (array task): segmentation of
# $START .. $END over 40S-40N, then one tracking file per month.
# Submit through submit.sh.
#
# Resume an interrupted segmentation: RESUME=<date already written, e.g. the
# start of the last complete volume in the log> sbatch --array=<i> run_toocan.sh
set -o errexit -o nounset -o pipefail
source /home/m/m301049/wivern_retrieval/scripts/toocan/common.sh
export PYTHONPATH=$TOOCAN_ROOT

TRACK_SPLIT=${TRACK_SPLIT:-monthly}
STORE=$OUTDIR/TOOCAN_${EXP}_${START:0:4}_nside512.zarr

# parameter files of this run, kept next to the output
mkdir -p "$OUTDIR/config"
P_TOOCAN=$OUTDIR/config/fileparam_TOOCAN_$EXP.dat
P_GEO=$OUTDIR/config/fileparam_GEO_$EXP.dat
sed -e "s|@OUTDIR@|$OUTDIR|" -e "s|@VOLUME@|$VOLUME|" -e "s|@OVERLAP@|$OVERLAP|" "$HERE/fileparam_TOOCAN_hackathon.dat" > "$P_TOOCAN"
sed -e "s|@ZARR@|$ZARR|" -e "s|@EXP@|$EXP|" -e "s|@MODEL@|$NAME|" "$HERE/fileparam_GEO_hackathon.dat" > "$P_GEO"

# ISO hour (2020-03-01T01) -> "2020-03-01 01:00" for date, and "YYYY MM DD HH MM" for TOOCAN
iso() { echo "${1/T/ }:00"; }
d() { date -u -d "$1" "+%Y %m %d %H %M"; }
SEG_START=$(d "$(iso "${RESUME:-$START}")")
SEG_END=$(d "$(iso "$END")")
# tracking: from the first day of the first month to the hour before END
TRACK_START=$(date -u -d "${START:0:7}-01 00:00" "+%Y %m %d %H %M")
TRACK_END=$(d "$(iso "$END") 1 hour ago")

[ -d "$ZARR" ] || { echo "ERROR: no OLR store $ZARR"; exit 1; }
cd "$TOOCAN_ROOT/toocan"

echo "$(date) segmentation $EXP: $SEG_START -> $SEG_END ${RESUME:+(resume of $STORE)}"
# shellcheck disable=SC2086
$PY_TOOCAN -u run_toocan.py "$P_TOOCAN" "$P_GEO" $SEG_START $SEG_END -180 180.5 -40 40 \
    ${RESUME:+"$STORE"}

echo "$(date) tracking $EXP: $TRACK_START -> $TRACK_END"
# shellcheck disable=SC2086
$PY_TOOCAN -u run_write_filetracking.py "$P_TOOCAN" "$P_GEO" $TRACK_START $TRACK_END \
    "$STORE" split="$TRACK_SPLIT"
echo "$(date) done"
