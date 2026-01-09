#!/bin/bash

set -e
source_dir="/nfs/turbo/coe-hunseok/dataset/object-detection-datasets/nuscenes-full"
data_dir="/tmpssd/$USER/datasets/nuscenes-full"

echo "Preparing from start..."

if [ ! -d $data_dir ]; then
    mkdir -p $data_dir
fi

# if [ -f $data_dir/all_files_copied.txt ];   then
#     rm -rf $data_dir/all_files_copied.txt
# fi

if [ ! -f $data_dir/all_files_copied.txt ]; then

    echo "Preparing Nuscenes Dataset"
    echo "Copying Meta Data to $data_dir"

    for file in $source_dir/*_meta.tgz
    do
        rsync -ah $file $data_dir/
    done

    cd "$data_dir" || { echo "Failed to change directory to $data_dir"; exit 1; }

    for file in *_meta.tgz
    do
        echo "Extracting file: $file"
        tar -xzf $file
        rm $file
    done

    echo "Copying Dataset Files to $data_dir"

    for file in $source_dir/*_blobs.tgz
    do
        rsync -ah $file $data_dir/
    done

    cd "$data_dir" || { echo "Failed to change directory to $data_dir"; exit 1; }
    for file in $data_dir/*_blobs.tgz
    do
        echo "Extracting file: $file"
        tar -xzf $file
        rm $file
    done

    touch $data_dir/all_files_copied.txt
fi
