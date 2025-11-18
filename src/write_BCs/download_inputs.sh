#!/bin/bash

#SBATCH --job-name=download_GC
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --time=10:00:00
#SBATCH --output=download.log
#SBATCH --mail-type=BEGIN,END,FAIL

module load anaconda

conda activate imi_env

./download_data.py log.dryrun2 washu
