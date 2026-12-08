# Settings shared by extract_olr.sh and run_toocan.sh (sourced, not run).
# Every variable can be overridden from the environment, e.g. for a short test:
#   OUT_ROOT=/path/test START=2020-03-01T01 END=2020-03-04T00 VOLUME=24 ./submit.sh

HERE=/home/m/m301049/wivern_retrieval/scripts/toocan
TOOCAN_ROOT=/home/m/m301049/toocan-python
PY_TOOCAN=/home/m/m301049/.conda/envs/toocan/bin/python
PY_HACKATHON=/home/m/m301049/.conda/envs/hackathon/bin/python

OUT_ROOT=${OUT_ROOT:-/work/mh0731/m301049/hackathon/toocan}
START=${START:-2020-03-01T01}   # first full hour of NICAM
END=${END:-2021-03-01T00}
VOLUME=${VOLUME:-240}           # time steps per TOOCAN volume (10 days)
OVERLAP=${OVERLAP:-6}           # time steps shared by two volumes
OLR_DIR=${OLR_DIR:-$OUT_ROOT/olr}

# one array task per model
MODELS=(icon ifs nicam)
EXPS=(icon_d3hp003 ifs_tco3999_rcbmf nicam_gl11)
NAMES=(ICON IFS NICAM)

I=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task (0=icon, 1=ifs, 2=nicam)}
MODEL=${MODELS[$I]}
EXP=${EXPS[$I]}
NAME=${NAMES[$I]}
ZARR=$OLR_DIR/${EXP}_rlut_PT1H_z9.zarr
OUTDIR=$OUT_ROOT/$EXP

export PYTHONNOUSERSITE=1
