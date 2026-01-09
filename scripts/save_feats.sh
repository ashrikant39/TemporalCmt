#!/bin/bash

#SBATCH --job-name=save_feats
#SBATCH --mail-user=ashri@umich.edu ##MODIFY THIS LINE!
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=1
#SBATCH --account=hunseok2
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-gpu=4
#SBATCH --time=00-05:00:00
#SBATCH --nodelist=gl[1511,1517-1519,1504-1505,1523-1524,1502,1512,1524,1526]
#SBATCH --output=/home/%u/TemporalCmt/job_logs/saving/%x-%j.log

project_dir="/home/ashri/TemporalCmt"
config_path="projects/cmt_no_augment_configs/cmt_voxel0075_vov_1600x640_cbgs.py"
checkpoint_path="work_dir/cmt_weights/weights/voxel0075_vov_1600x640_epoch20.pth"
export PYTHONPATH=$project_dir

cd $project_dir
python tools/save.py $config_path $checkpoint_path --eval bbox --fuse-conv-bn