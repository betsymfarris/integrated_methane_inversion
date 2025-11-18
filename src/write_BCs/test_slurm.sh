#!/bin/bash
##SBATCH --ntasks=1 # you get 3.75 GB RAM per ntask
#SBATCH -c 4
##SBATCH --mem=96000
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --output=test_%j.log
#SBATCH --job-name=geoschem
#SBATCH --mail-type=END

echo "Hello from job $SLURM_JOB_ID running on node(s): $SLURM_NODELIST"
echo "Number of tasks: $SLURM_NTASKS"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE MB"
echo "This job will run for up to $SLURM_TIMELIMIT"

