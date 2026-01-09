#!/bin/bash

#SBATCH --job-name=train_mini
#SBATCH --mail-user=ashri@umich.edu ##MODIFY THIS LINE!
#SBATCH --mail-type=END,FAILED
#SBATCH --nodes=1
#SBATCH --account=hunseok2
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=48GB
#SBATCH --cpus-per-gpu=4
#SBATCH --time=00-10:00:00
#SBATCH --nodelist=gl[1511,1517-1519,1504-1505,1523-1524,1502,1512,1524,1526]
#SBATCH --output=/home/%u/TemporalCmt/job_logs/training/%x-%j.log

project_dir="/home/ashri/CMT"
config_path="projects/dsvt_configs_mini/dsvt_cmt_guidance_nuscenes.py"
work_dir="work_dir/mini_overfit"
export PYTHONPATH=$project_dir

cd $project_dir

python tools/train.py $config_path --work-dir $work_dir --auto-resume --gpu-id 0 --cfg-options data.workers_per_gpu=4 --cfg-options data.samples_per_gpu=2