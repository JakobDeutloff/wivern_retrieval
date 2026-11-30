import os

os.chdir("/home/m/m301049/wivern_retrieval/scripts/regrid")

in_path = "/work/mh0731/m301049/icon/experiments/jed0001/work/run_19790101T000000-19790102T235920/"
out_path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"

files = [
    "jed0001_atm_2d_all_19790102T000000Z.nc",
    "jed0001_atm_3d_wind_19790102T000000Z.nc",
    "jed0001_atm_3d_cloud_19790102T000000Z.nc",
    "jed0001_atm_3d_termo_19790102T000000Z.nc",
    "jed0001_atm_2d_all_19790103T000000Z.nc",
    "jed0001_atm_3d_wind_19790103T000000Z.nc",
    "jed0001_atm_3d_cloud_19790103T000000Z.nc",
    "jed0001_atm_3d_termo_19790103T000000Z.nc",
]

for f in files:
    os.system(f"sbatch submit.sh {in_path}{f} {out_path}{f.replace('.nc', '_hp.nc')}")
