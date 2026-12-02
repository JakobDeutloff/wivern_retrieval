#!/bin/bash
#SBATCH --job-name=toocan_jed0001
#SBATCH --output=toocan%j.out
#SBATCH --error=toocan%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --mem=0
#SBATCH --partition=compute
#SBATCH --account=bu1562

# Usage (from the repo root): sbatch --chdir=scripts/toocan scripts/toocan/run_toocan.sh
set -o errexit -o nounset -o pipefail -o xtrace

PY=/home/m/m301049/.conda/envs/toocan/bin/python
TOOCAN_ROOT=/home/m/m301049/toocan-python
HERE=/home/m/m301049/wivern_retrieval/scripts/toocan
ZARR_IN=/work/mh0731/m301049/icon/experiments/jed0001/outdata/jed0001_rlut_hp.zarr
OUTDIR=/work/mh0731/m301049/icon/experiments/jed0001/outdata/toocan

export PYTHONNOUSERSITE=1
export PYTHONPATH=$TOOCAN_ROOT

# 0) rlut -> Zarr (only once)
if [ ! -d "$ZARR_IN" ]; then
    $PY -u $HERE/extract_rlut.py $ZARR_IN
fi
mkdir -p $OUTDIR

cd $TOOCAN_ROOT/toocan

# 1) segmentation, 40S-40N
$PY -u run_toocan.py $HERE/fileparam_TOOCAN_jed0001.dat $HERE/fileparam_GEO_jed0001.dat \
    1979 01 02 00 00  1979 01 03 00 00  -180 180.5 -40 40

# 2) tracking files, one file for the whole period
$PY -u run_write_filetracking.py $HERE/fileparam_TOOCAN_jed0001.dat $HERE/fileparam_GEO_jed0001.dat \
    1979 01 02 00 00  1979 01 03 00 00 \
    $OUTDIR/TOOCAN_jed0001_1979_nside1024.zarr split=period
