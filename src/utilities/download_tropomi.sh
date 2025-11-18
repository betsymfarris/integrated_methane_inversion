#!/bin/bash

#SBATCH --job-name=download_tropomi
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --time=10:00:00
#SBATCH --output=download_tropomi.log
#SBATCH --mail-type=BEGIN,END,FAIL

module load anaconda

conda activate imi_env

python download_TROPOMI.py 20240301 20250801 /scratch/alpine/befa4441/imi/IMI_inputs/ch4/tropomi/
#./download_data.py log.dryrun2 washu
