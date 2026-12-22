#!/bin/bash
#SBATCH --job-name=toocan_mergir
#SBATCH --partition=compute
#SBATCH --account=mh0731
#SBATCH --time=08:00:00
#SBATCH --output=logs/toocan_mergir_%j.log

# TOOCAN on the observed MERGIR Tb (scripts/data_prep/mergir_to_healpix.py) with
# the settings of the model runs (run_toocan.sh, fileparam_TOOCAN_hackathon.dat):
# hourly steps (full hours of the half-hourly store, mergir_hourly.py), zoom 9,
# 40S-40N, 10-day volumes with 6 h overlap, monthly tracking files. Tb is used
# as it is (olr_to_bt = False). About 4 h for the 2.5 years on one compute node.
#
# Submit after the MERGIR download (it stops if a day is missing), e.g.
#   sbatch --dependency=afterany:<download jobs> run_toocan_mergir.sh
# Short test (settings can be overridden from the environment):
#   OUT_ROOT=/work/mh0731/m301049/obs/mergir/toocan_test START=2024-06-01T00 \
#   END=2024-06-05T23 VOLUME=24 TRACK_SPLIT=period ALLOW_INCOMPLETE=1 sbatch run_toocan_mergir.sh
set -o errexit -o nounset -o pipefail

HERE=/home/m/m301049/wivern_retrieval/scripts/toocan
TOOCAN_ROOT=/home/m/m301049/toocan-python
PY_TOOCAN=/home/m/m301049/.conda/envs/toocan/bin/python
PY_H3=/home/m/m301049/.conda/envs/hackathon3/bin/python

EXP=mergir
NAME=MERGIR
OUT_ROOT=${OUT_ROOT:-/work/mh0731/m301049/obs/toocan}
START=${START:-2024-06-01T00}
END=${END:-2026-12-18T23}
VOLUME=${VOLUME:-240}       # time steps (hours) per TOOCAN volume, as for the models
OVERLAP=${OVERLAP:-6}
TRACK_SPLIT=${TRACK_SPLIT:-monthly}
OUTDIR=$OUT_ROOT/$EXP
# hourly store of hard links; must be on the same file system as the MERGIR store
ZARR=${ZARR:-/work/mh0731/m301049/obs/mergir/mergir_Tb_PT1H_z9.zarr}
STORE=$OUTDIR/TOOCAN_${EXP}_${START:0:4}_nside512.zarr
export PYTHONNOUSERSITE=1 PYTHONPATH=$TOOCAN_ROOT

echo "$(date) hourly store $ZARR"
$PY_H3 -u "$HERE/mergir_hourly.py" "$ZARR" ${ALLOW_INCOMPLETE:+--allow-incomplete}

mkdir -p "$OUTDIR/config"
P_TOOCAN=$OUTDIR/config/fileparam_TOOCAN_$EXP.dat
P_GEO=$OUTDIR/config/fileparam_GEO_$EXP.dat
sed -e "s|@OUTDIR@|$OUTDIR|" -e "s|@VOLUME@|$VOLUME|" -e "s|@OVERLAP@|$OVERLAP|" \
    "$HERE/fileparam_TOOCAN_hackathon.dat" > "$P_TOOCAN"
sed -e "s|@ZARR@|$ZARR|" -e "s|@EXP@|$EXP|" -e "s|@MODEL@|$NAME|" \
    -e "s|^variable .*|variable       = Tb|" -e "s|^olr_to_bt .*|olr_to_bt      = False|" \
    -e "s|^#.*Global hackathon run.*|############ Observed MERGIR Tb, full hours, zoom 9 (mergir_hourly.py) ############|" \
    "$HERE/fileparam_GEO_hackathon.dat" > "$P_GEO"

iso() { echo "${1/T/ }:00"; }
d() { date -u -d "$1" "+%Y %m %d %H %M"; }
SEG_START=$(d "$(iso "$START")")
SEG_END=$(d "$(iso "$END")")
cd "$TOOCAN_ROOT/toocan"

echo "$(date) segmentation $EXP: $SEG_START -> $SEG_END"
# shellcheck disable=SC2086
$PY_TOOCAN -u run_toocan.py "$P_TOOCAN" "$P_GEO" $SEG_START $SEG_END -180 180.5 -40 40

echo "$(date) tracking $EXP: $SEG_START -> $SEG_END"
# shellcheck disable=SC2086
$PY_TOOCAN -u run_write_filetracking.py "$P_TOOCAN" "$P_GEO" $SEG_START $SEG_END \
    "$STORE" split="$TRACK_SPLIT"
echo "$(date) done"
