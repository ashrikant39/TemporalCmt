#!/bin/bash

#SBATCH --job-name=test_dist_temporal_cmt_qtnet
#SBATCH --mail-user=ashri@umich.edu
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=2
#SBATCH --account=hunseok2
#SBATCH --partition=spgpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-task=4
#SBATCH --time=00-01:30:00
#SBATCH --output=/home/%u/TemporalCmt/job_logs/testing/%x-%j.log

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
export RDZV_ENDPOINT="${ip}"

echo "RDZV_ENDPOINT=$RDZV_ENDPOINT"
project_dir="/home/ashri/TemporalCmt"
export PYTHONPATH=$project_dir

cd $project_dir
srun -N $SLURM_NNODES -n $SLURM_NNODES bash scripts/prepare_nuscenes_updated.sh
num_gpus=$SLURM_GPUS_ON_NODE

export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_DEBUG=INFO

project_dir="/home/ashri/TemporalCmt"
config_path="projects/temporal_cmt_qtnet_configs/temporal_cmt_qtnet_poses_frames5_q300.py"
checkpoint_path="work_dir/train_temporal_cmt_qtnet_no_dn_lr1e5/epoch_1.pth"
export PYTHONPATH=$project_dir

cd $project_dir
# python tools/test.py \
#     $config_path \
#     $checkpoint_path \
#     --fuse-conv-bn \
#     --gpu-collect \
#     --eval bbox \
#     --cfg-options data.workers_per_gpu=4

srun torchrun \
    --nproc_per_node=$SLURM_GPUS_ON_NODE \
    --nnodes=$SLURM_NNODES \
    --node_rank=$SLURM_NODEID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$RDZV_ENDPOINT \
    tools/test.py \
    $config_path \
    $checkpoint_path \
    --fuse-conv-bn \
    --gpu-collect \
    --eval bbox \
    --launcher pytorch

# python tools/test.py projects/cmt_mini_configs/fusion/cmt_voxel0075_vov_1600x640_cbgs.py work_dir/cmt_weights/weights/voxel0075_vov_1600x640_epoch20.pth --fuse-conv-bn --gpu-collect --eval bbox --cfg-options data.workers_per_gpu=0
# gl[1504-1506,1519]

# export RANK=0
# export WORLD_SIZE=$num_gpus*$num_nodes
# export LOCAL_RANK=0
# export MASTER_ADDR=$master_node
# export MASTER_PORT=29500
