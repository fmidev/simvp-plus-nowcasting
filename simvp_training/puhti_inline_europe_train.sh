#!/bin/bash
#SBATCH --job-name=INLINE_europe_Model_training
#SBATCH --account=project_2004998
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=5
#SBATCH --mem=320G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:v100:4,nvme:1700

source /appl/opt/csc-cli-utils/allas-cli-utils/allas_conf -f -k $OS_PROJECT_NAME

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 a-get inline_europe/odyssey_radar_composites.tar.gz -d $LOCAL_SCRATCH

module load pytorch/2.4
export PYTHONUSERBASE=/projappl/project_2004998/inline
pip install --user optuna-integration[pytorch_lightning]
pip install --user h5py
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 tar xzf ${LOCAL_SCRATCH}/odyssey_radar_composites.tar.gz -C $LOCAL_SCRATCH


srun python3 train_europe_model_radar_only_15min.py $LOCAL_SCRATCH
