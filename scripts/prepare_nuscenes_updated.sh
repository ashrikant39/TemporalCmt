#!/bin/bash

project_dir="/home/$USER/TemporalCmt"
source_dir="/tmpssd/$USER/datasets/nuscenes-full"
data_dir="/tmpssd/$USER/datasets/nuscenes-temporal-cmt"
link_dir=$project_dir/data
query_dir="/home/ashri/hunseok-datasets/object-detection-datasets/nuscenes-cmt-queryFeats"
zipped_data_dir="/scratch/hunseok_root/hunseok2/ashri/nuscenes-full"

if [ ! -f $data_dir/all_files_exist.txt ]; then
    export PYTHONPATH=$project_dir
    set -e

    if [ ! -d "$source_dir" ];    then
        mkdir -p "$source_dir"
    fi

    cd "$source_dir"
    rsync -ah "$zipped_data_dir/maps" .
    rsync -ah "$zipped_data_dir/v1.0-test" .
    rsync -ah "$zipped_data_dir/v1.0-trainval" .
    tar -xzf "$zipped_data_dir/samples.tar.gz" -C . --skip-old-files
    tar -xzf "$zipped_data_dir/sweeps.tar.gz" -C . --skip-old-files

    if [ ! -d $data_dir ];   then
        mkdir -p $data_dir
    fi

    cd $data_dir

    if [ ! -L "samples" ];  then
        ln -sfn "$source_dir/samples" samples
    fi

    if [ ! -L "sweeps" ];  then
        ln -sfn "$source_dir/sweeps" sweeps
    fi

    if [ ! -L "maps" ];  then
        ln -sfn "$source_dir/maps" maps
    fi

    if [ ! -L "v1.0-test" ];  then
        ln -sfn "$source_dir/v1.0-test" v1.0-test
    fi

    if [ ! -L "v1.0-trainval" ];  then
        ln -sfn "$source_dir/v1.0-trainval" v1.0-trainval
    fi

    rsync -ah $zipped_data_dir/*.pkl .
    rsync -ah $zipped_data_dir/*.json .
    rsync -ah $query_dir .
    tar -xzf "$zipped_data_dir/nuscenes_gt_database_temporal_cmt.tar.gz" -C . --skip-old-files

    touch $data_dir/all_files_exist.txt
    
    cd $project_dir

    if [ ! -L "./data/nuscenes" ];  then
        ln -sfn $data_dir ./data/nuscenes
    fi
fi