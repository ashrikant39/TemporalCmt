#!/bin/bash

#SBATCH --job-name=train_qtnet_simple_5
#SBATCH --mail-user=ashri@umich.edu
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=2
#SBATCH --account=hunseok0
#SBATCH --partition=spgpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-task=4
#SBATCH --time=00-02:00:00
#SBATCH --nodelist=gl[1500,1502,1503,1505,1511,1518,1519,1521,1526]
#SBATCH --output=/home/%u/TemporalCmt/job_logs/training/%x-%j.log

# #SBATCH --nodelist=gl[1500,1502,1503,1505,1511,1518,1519,1521,1526]


#   salloc --nodes=1 --account=hunseok2  --partition=spgpu --gpus-per-node=1 --ntasks-per-node=1 --mem-per-gpu=48GB --cpus-per-task=4 --time=00-00:10:00
set -e

# conda init bash
# source ~/.bashrc
# conda activate cmt

export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
echo "CPUS: $SRUN_CPUS_PER_TASK"
echo "GPUS: $SLURM_GPUS_ON_NODE"
echo "NODES: $SLURM_NNODES"

export LOGLEVEL=INFO

echo "Nodes List : $SLURM_NODELIST"
echo "Job Nodes List: $SLURM_JOB_NODELIST"

master_node=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
echo "Master node is $master_node"

ip=$(getent hosts $master_node | awk '{ print $1 }')

# Set RDZV_ENDPOINT for PyTorch Distributed or any other use
export RDZV_ENDPOINT="${ip}:29500"

project_dir="/home/ashri/TemporalCmt"
export PYTHONPATH=$project_dir

cd $project_dir
srun -N $SLURM_NNODES -n $SLURM_NNODES bash scripts/prepare_nuscenes_cmt.sh

config_path="projects/QtNet_only_configs/qtnet_simple_cfg.py"
work_dir="work_dir/train_qtnet_simple_frames_5_repeat_exp"
# work_dir="work_dir/train_qtnet_simple_frames_5_improve2_epochs10"
# load_ckpt="work_dir/train_qtnet_simple_frames_4_improve/use_epoch_10.pth"
load_ckpt="work_dir/train_qtnet_simple_frames_5_improve2_epochs10/latest.pth"
num_gpus=$SLURM_GPUS_ON_NODE

epochs=20
workers=4

cd $project_dir
# Training LIDAR only
srun torchrun \
    --nproc_per_node=$SLURM_GPUS_ON_NODE \
    --nnodes=$SLURM_NNODES \
    --node_rank=$SLURM_NODEID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$RDZV_ENDPOINT \
    tools/train.py \
    $config_path \
    --auto-resume \
    --work-dir $work_dir \
    --gpu-id 0 \
    --no-validate \
    --cfg-options data.workers_per_gpu=$workers \
    --cfg-options total_epochs=$epochs \
    --launcher pytorch

# python tools/train.py projects/QtNet_only_configs/qtnet_cfg.py --work-dir "work_dir/check" --gpu-id 0 --cfg-options data.workers_per_gpu=4 --cfg-options total_epochs=1 --cfg-options load_from=work_dir/train_qtnet_simple_frames_4_improve_epochs30/use_epoch_30.pth