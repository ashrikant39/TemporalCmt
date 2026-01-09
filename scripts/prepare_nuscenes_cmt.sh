#!/bin/bash

project_dir="/home/$USER/TemporalCmt"
source_dir="/tmpssd/$USER/datasets/nuscenes-full"
data_dir="/tmpssd/$USER/datasets/nuscenes-temporal-cmt"
link_dir=$project_dir/data
query_dir="/home/ashri/hunseok-datasets/object-detection-datasets/nuscenes-cmt-queryFeats"

export PYTHONPATH=$project_dir
set -e

if [ ! -d $source_dir ];    then
    bash scripts/copy_and_extract_nuscenes.sh
fi

# if [ -f "$data_dir/all_files_exist.txt" ];  then
#     rm -rf "$data_dir/all_files_exist.txt"
# fi

if [ ! -f "$data_dir/all_files_exist.txt" ]; then

    if [ ! -d $data_dir ];   then
        mkdir -p $data_dir
    fi

    cd $data_dir

    if [ ! -L "maps" ];   then
        ln -s $source_dir/maps/ maps
    fi

    if [ ! -L "samples" ];   then
        ln -s $source_dir/samples/ samples
    fi
    
    if [ ! -L "sweeps" ];   then
        ln -s $source_dir/sweeps/ sweeps
    fi

    rsync -ah $source_dir/v1.0-trainval .
    rsync -ah $source_dir/v1.0-test .
    rsync -ah $source_dir/LICENSE .
    rsync -ah $query_dir .

    cd $project_dir
    
    if [ ! -L "./data/nuscenes" ];  then
        ln -s $data_dir ./data/nuscenes
    fi
    
    python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data/nuscenes\
    --extra-tag nuscenes --version "v1.0"
    
    touch $data_dir/all_files_exist.txt
fi
