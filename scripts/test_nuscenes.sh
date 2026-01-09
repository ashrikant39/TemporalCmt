#!/bin/bash

#SBATCH --job-name=test_replacement
#SBATCH --mail-user=ashri@umich.edu ##MODIFY THIS LINE!
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=1
#SBATCH --account=hunseok2
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-gpu=4
#SBATCH --time=00-03:00:00
#SBATCH --output=/home/%u/TemporalCmt/job_logs/testing/%x-%j.log

# conda init bash
# source ~/.bashrc
# conda activate cmt

project_dir="/home/ashri/TemporalCmt"
config_path="projects/cmt_query_guidance_exps/cmt_box_query_guidance.py"
checkpoint_path="work_dir/cmt_weights/weights/voxel0075_vov_1600x640_epoch20.pth"
export PYTHONPATH=$project_dir

cd $project_dir
source scripts/prepare_nuscenes_updated.sh

# cd $project_dir

python tools/test.py \
    $config_path \
    $checkpoint_path \
    --fuse-conv-bn \
    --gpu-collect \
    --eval bbox \
    --cfg-options data.workers_per_gpu=4

# python tools/test.py projects/cmt_mini_configs/fusion/cmt_voxel0075_vov_1600x640_cbgs.py work_dir/cmt_weights/weights/voxel0075_vov_1600x640_epoch20.pth --fuse-conv-bn --gpu-collect --eval bbox --cfg-options data.workers_per_gpu=0
# gl[1504-1506,1519]

# export RANK=0
# export WORLD_SIZE=$num_gpus*$num_nodes
# export LOCAL_RANK=0
# export MASTER_ADDR=$master_node
# export MASTER_PORT=29500