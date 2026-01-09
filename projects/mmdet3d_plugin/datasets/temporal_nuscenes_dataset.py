# ------------------------------------------------------------------------
# Copyright (c) 2023 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
import mmcv
import numpy as np
from mmdet3d.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion
import torch
import os
from mmcv.parallel.data_container import DataContainer


@DATASETS.register_module()
class TemporalNuScenesFeatureDataset(NuScenesDataset):
    r"""NuScenes Dataset.

    This datset only add camera intrinsics and extrinsics to the results.
    """

    def __init__(self, num_frames, *args, features_root=None, return_gt_info=False, **kwargs):
        
        super(TemporalNuScenesFeatureDataset, self).__init__(*args, **kwargs)
        
        self.return_gt_info = return_gt_info
        self.num_frames = num_frames
        self.features_root = features_root
        # self.pred_result_root = pred_result_root
        # self.pred_range_root = pred_range_root
        # self.reference_root=reference_root
        self.multi_frames_enable = self.num_frames >= 1
        self.load_interval=1
        
        if self.multi_frames_enable:
            self.token_index_map = dict()
   
        if self.multi_frames_enable:
            for i in range(len(self.data_infos)):
                self.token_index_map[self.data_infos[i]['token']] = i

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """        
        if self.test_mode:
            data = self.prepare_test_data(idx)
            
            if self.multi_frames_enable:
                
                for i in range(len(data['img_metas'])):
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        
                        data_list_dict[key] = [
                            data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'][i].data['sample_idx']
                        prev_data = self.prepare_test_data(self.token_index_map[prev_token])
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                prev_data[key][i])
                        cur_data = prev_data
                    for key in keys:
                        if key == 'queries':
                            data[key][i] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                              axis=0)
                        elif key=='range_image':
                            range_image= np.concatenate(
                                            [data_list_dict[key][0]['row_indices'], 
                                            data_list_dict[key][0]['col_indices'], 
                                            data_list_dict[key][0]['depth']], axis=1)
                            data[key][i] = DataContainer(torch.tensor(np.expand_dims(range_image, axis=0), dtype=torch.float32))
                        else:
                            data['img_metas'][i].data['prev_' + key] = data_list_dict[key][1:]
            return data
        
        while True:
            
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            keys = list(data.keys())
            
            if self.multi_frames_enable:
                if isinstance(data['img_metas'], list):
                    for i in range(len(data['img_metas'])):
                        data_list_dict = dict()
                        data['gt_labels_3d']=[data['gt_labels_3d']]
                        for key in keys:
                            data_list_dict[key] = [
                                data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                        cur_data = data
                        for _ in range(self.num_frames - 1):
                            prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                            if prev_token == '':
                                prev_token = cur_data['img_metas'][i].data['sample_idx']
                            if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                            else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                            if prev_data is None:
                                prev_data = cur_data
                            for key in keys:
                                data_list_dict[key].append(
                                    prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                    prev_data[key][i])
                            cur_data = prev_data
                        for key in keys:
                            if key == 'queries':
                                data[key][i] = np.stack(data_list_dict[key], axis=0)
                            elif key == 'pred_results':
                                for key2 in ['boxes', 'scores', 'labels']:
                                    data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                              axis=0)
                            elif key=='range_image':
                                range_image = np.concatenate(
                                            [data_list_dict[key][0]['row_indices'], 
                                            data_list_dict[key][0]['col_indices'], 
                                            data_list_dict[key][0]['depth']], axis=1)
                                data[key][i] = DataContainer(torch.tensor(np.expand_dims(range_image, axis=0), dtype=torch.float32))
                                

                            else:
                                data['img_metas'][i].data['prev_' + key] = data_list_dict[key][1:]
                                
                else:
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        data_list_dict[key] = [data[key].data if isinstance(data[key], DataContainer) else data[key]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'].data['sample_idx']
                    #print("prev_token")
                    #print(prev_token)
                    #print(self.token_index_map[prev_token])
                        #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                        if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                        else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
        
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key].data if isinstance(prev_data[key], DataContainer) else prev_data[key])
                        #print(data_list_dict)
                        cur_data = prev_data
                    for key in keys:
                        if key == 'queries':
                            data[key] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]], axis=0)
                        elif key=='range_image':
                            range_image = np.concatenate(
                                        [data_list_dict[key][0]['row_indices'], 
                                        data_list_dict[key][0]['col_indices'], 
                                        data_list_dict[key][0]['depth']], axis=1)
                            data[key] = DataContainer(torch.tensor(np.expand_dims(range_image, axis=0), dtype=torch.float32))
                        else:
                            data['img_metas'].data['prev_' + key] = data_list_dict[key][1:]
            return data
        
    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data \
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations \
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocal modified from SECOND.Pytorch
        #print(info.keys())
        if self.test_mode:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                prev_sample_idx=info['prev'],
            )
        else:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                gt_boxes=info['gt_boxes'],
                # gt_names=info['gt_names'],
                prev_sample_idx=info['prev'],
            )
        #
        # if self.multi_frames_enable:
        assert self.features_root is not None
        if self.modality['use_lidar']:
            modal_path = info['lidar_path']
        else:
            modal_path = info['cams']['CAM_FRONT']['data_path']
        #adding memory

        features_filename = os.path.join(self.features_root, modal_path.split('/')[-1].split('.')[0] + '.npz')
        
        # pred_results_filename = self.pred_result_root + modal_path.split('/')[-1].split('.')[0] + '.bin'
        
        # pred_range_filename = self.pred_range_root + modal_path.split('/')[-1].split('.')[0] + '.bin'
        # reference_root_filename=self.reference_root + modal_path.split('/')[-1].split('.')[0] + '.bin.npy'

        lidar2ego = transform_matrix(
                info['lidar2ego_translation'], Quaternion(info['lidar2ego_rotation'])
        )
        ego2global = transform_matrix(
                info['ego2global_translation'], Quaternion(info['ego2global_rotation'])
        )
        poses = dict(lidar2ego=lidar2ego.astype(np.float32), ego2global=ego2global.astype(np.float32))
    
    
        input_dict['features_filename'] = features_filename
        # input_dict['pred_results_filename'] = pred_results_filename
        # input_dict['range_image_filename'] = pred_range_filename
        # input_dict['reference_root_filename'] =reference_root_filename
        input_dict['poses'] = poses
        input_dict['scene_token']=info['scene_token']
        #print("poses")
        #print(input_dict['poses'])
        if self.return_gt_info:
            input_dict['info'] = info

        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            lidar2cam_rts = []
            cam_intrinsics = []
            img_timestamp = []
            for cam_type, cam_info in info['cams'].items():
                img_timestamp.append(cam_info['timestamp'] / 1e6)
                image_paths.append(cam_info['data_path'])
                # obtain lidar to image transformation matrix
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info[
                    'sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                lidar2img_rts.append(lidar2img_rt)

                cam_intrinsics.append(viewpad)
                lidar2cam_rts.append(lidar2cam_rt.T)

            input_dict.update(
                dict(
                    img_timestamp=img_timestamp,
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsics,
                    lidar2cam=lidar2cam_rts,
                ))

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos 
        
        return input_dict


@DATASETS.register_module()
class TemporalNuScenesDataset(NuScenesDataset):
    r"""NuScenes Dataset.

    This datset only add camera intrinsics and extrinsics to the results.
    """

    def __init__(self, num_frames, *args, features_root=None, return_gt_info=False, **kwargs):
        
        super(TemporalNuScenesDataset, self).__init__(*args, **kwargs)
        
        self.return_gt_info = return_gt_info
        self.num_frames = num_frames
        self.multi_frames_enable = self.num_frames >= 1
        self.load_interval=1
        self.features_root = features_root
        
        if self.multi_frames_enable:
            self.token_index_map = dict()
            
            for i in range(len(self.data_infos)):
                self.token_index_map[self.data_infos[i]['token']] = i

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """        
        if self.test_mode:
            data = self.prepare_test_data(idx)
            
            if self.multi_frames_enable:
                for i in range(len(data['img_metas'])):
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        
                        data_list_dict[key] = [
                            data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'][i].data['sample_idx']
                        prev_data = self.prepare_test_data(self.token_index_map[prev_token])
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                prev_data[key][i])
                        cur_data = prev_data
                    
                    for key in keys:
                        if key == 'img':
                            data[key][0] = np.stack(data_list_dict[key], axis=0)
                        elif key in ['queries', 'reference']:
                            data[key][i] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                              axis=0)
                        elif key == 'img_metas':
                            data['img_metas'][0].data['prev_' + key] = data_list_dict[key][1:]
                        elif key == 'points':
                            data[key][0] = DataContainer(data_list_dict[key])
                        elif key == 'gt_bboxes_3d':
                            data[key][0] = DataContainer(data_list_dict[key], cpu_only=True)
                        else:
                            data[key][0] = DataContainer(data_list_dict[key])
            return data
        
        while True:
            
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            if self.multi_frames_enable:
                # import pdb; pdb.set_trace()
                if isinstance(data['img_metas'], list): # False
                    for i in range(len(data['img_metas'])):
                        data_list_dict = dict()
                        keys = list(data.keys())
                        data['gt_labels_3d']=[data['gt_labels_3d']]
                        for key in keys:
                            data_list_dict[key] = [
                                data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                        cur_data = data
                        for _ in range(self.num_frames - 1):
                            prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                            if prev_token == '':
                                prev_token = cur_data['img_metas'][i].data['sample_idx']
                            if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                            else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                            if prev_data is None:
                                prev_data = cur_data
                            for key in keys:
                                data_list_dict[key].append(
                                    prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                    prev_data[key][i])
                            cur_data = prev_data
                        
                        for key in keys:
                            if key == 'img':
                                data[key] = np.stack(data_list_dict[key], axis=0)
                            elif key in ['queries', 'reference']:
                                data[key][i] = np.stack(data_list_dict[key], axis=0)
                            elif key == 'pred_results':
                                for key2 in ['boxes', 'scores', 'labels']:
                                    data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                                axis=0)
                            elif key == 'img_metas':
                                data['img_metas'].data['prev_' + key] = data_list_dict[key][1:]
                            elif key == 'points':
                                data[key] = DataContainer(data_list_dict[key])
                            elif key == 'gt_bboxes_3d':
                                data[key] = DataContainer(data_list_dict[key], cpu_only=True)
                            else:
                                data[key] = DataContainer(data_list_dict[key])
                                
                else:
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        data_list_dict[key] = [data[key].data if isinstance(data[key], DataContainer) else data[key]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'].data['sample_idx']
                    #print("prev_token")
                    #print(prev_token)
                    #print(self.token_index_map[prev_token])
                        #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                        if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                        else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
        
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key].data if isinstance(prev_data[key], DataContainer) else prev_data[key])
                        #print(data_list_dict)
                        cur_data = prev_data
                    
                    for key in keys:
                        if key in ['img', 'queries', 'reference']:
                            data[key] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]], axis=0)
                        elif key == 'img_metas':
                            data['img_metas'].data['prev_' + key] = data_list_dict[key][1:]
                        elif key == 'points':
                            data[key] = DataContainer(data_list_dict[key])
                        elif key == 'gt_bboxes_3d':
                            data[key] = DataContainer(data_list_dict[key], cpu_only=True)
                        else:
                            data[key] = DataContainer(data_list_dict[key])
            return data
        
    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data \
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations \
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocal modified from SECOND.Pytorch
        #print(info.keys())
        if self.test_mode:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                prev_sample_idx=info['prev'],
            )
        else:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                gt_boxes=info['gt_boxes'],
                # gt_names=info['gt_names'],
                prev_sample_idx=info['prev'],
            )
        
        if self.features_root is not None:
            if self.modality['use_lidar']:
                modal_path = info['lidar_path']
            else:
                modal_path = info['cams']['CAM_FRONT']['data_path']
            features_filename = os.path.join(self.features_root, modal_path.split('/')[-1].split('.')[0] + '.npz')
        else:
            features_filename = None

        lidar2ego = transform_matrix(
                info['lidar2ego_translation'], Quaternion(info['lidar2ego_rotation'])
        )
        ego2global = transform_matrix(
                info['ego2global_translation'], Quaternion(info['ego2global_rotation'])
        )
        poses = dict(lidar2ego=lidar2ego.astype(np.float32), ego2global=ego2global.astype(np.float32))
        
        input_dict['features_filename'] = features_filename
        input_dict['poses'] = poses
        input_dict['scene_token']=info['scene_token']
        #print("poses")
        #print(input_dict['poses'])
        if self.return_gt_info:
            input_dict['info'] = info

        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            lidar2cam_rts = []
            cam_intrinsics = []
            img_timestamp = []
            for cam_type, cam_info in info['cams'].items():
                img_timestamp.append(cam_info['timestamp'] / 1e6)
                image_paths.append(cam_info['data_path'])
                # obtain lidar to image transformation matrix
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info[
                    'sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                lidar2img_rts.append(lidar2img_rt)

                cam_intrinsics.append(viewpad)
                lidar2cam_rts.append(lidar2cam_rt.T)

            input_dict.update(
                dict(
                    img_timestamp=img_timestamp,
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsics,
                    lidar2cam=lidar2cam_rts,
                ))

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos 
        
        return input_dict


@DATASETS.register_module()
class TemporalNuScenesGTDataset(NuScenesDataset):
    r"""NuScenes Dataset.

    This datset only add camera intrinsics and extrinsics to the results.
    """

    def __init__(self, num_frames, *args, features_root=None, return_gt_info=False, **kwargs):
        
        super(TemporalNuScenesGTDataset, self).__init__(*args, **kwargs)
        
        self.return_gt_info = return_gt_info
        self.num_frames = num_frames
        self.multi_frames_enable = self.num_frames >= 1
        self.load_interval=1
        self.features_root = features_root
        
        if self.multi_frames_enable:
            self.token_index_map = dict()
            
            for i in range(len(self.data_infos)):
                self.token_index_map[self.data_infos[i]['token']] = i

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """        
        if self.test_mode:
            data = self.prepare_test_data(idx)
            
            if self.multi_frames_enable:
                for i in range(len(data['img_metas'])):
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        
                        data_list_dict[key] = [
                            data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'][i].data['sample_idx']
                        prev_data = self.prepare_test_data(self.token_index_map[prev_token])
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                prev_data[key][i])
                        cur_data = prev_data
                    
                    for key in keys:
                        if key == 'img':
                            data[key][0] = np.stack(data_list_dict[key], axis=0)
                        elif key in ['queries', 'reference']:
                            data[key][i] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                              axis=0)
                        elif key == 'img_metas':
                            data['img_metas'][0].data['prev_' + key] = data_list_dict[key][1:]
                        elif key == 'points':
                            data[key][0] = DataContainer(data_list_dict[key])
                        elif key == 'gt_bboxes_3d':
                            data[key][0] = DataContainer(data_list_dict[key], cpu_only=True)
                        else:
                            data[key][0] = DataContainer(data_list_dict[key])
            return data
        
        while True:
            
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            if self.multi_frames_enable:
                # import pdb; pdb.set_trace()
                if isinstance(data['img_metas'], list): # False
                    for i in range(len(data['img_metas'])):
                        data_list_dict = dict()
                        keys = list(data.keys())
                        data['gt_labels_3d']=[data['gt_labels_3d']]
                        for key in keys:
                            data_list_dict[key] = [
                                data[key][i].data if isinstance(data[key][i], DataContainer) else data[key][i]]
                        cur_data = data
                        for _ in range(self.num_frames - 1):
                            prev_token = cur_data['img_metas'][i].data['prev_sample_idx']
                            if prev_token == '':
                                prev_token = cur_data['img_metas'][i].data['sample_idx']
                            if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                            else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                            if prev_data is None:
                                prev_data = cur_data
                            for key in keys:
                                data_list_dict[key].append(
                                    prev_data[key][i].data if isinstance(prev_data[key][i], DataContainer) else
                                    prev_data[key][i])
                            cur_data = prev_data
                        
                        for key in keys:
                            if key == 'img':
                                data[key] = np.stack(data_list_dict[key], axis=0)
                            elif key in ['queries', 'reference']:
                                data[key][i] = np.stack(data_list_dict[key], axis=0)
                            elif key == 'pred_results':
                                for key2 in ['boxes', 'scores', 'labels']:
                                    data[key][i][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]],
                                                                axis=0)
                            elif key == 'img_metas':
                                data['img_metas'].data['prev_' + key] = data_list_dict[key][1:]
                            elif key == 'points':
                                data[key] = DataContainer(data_list_dict[key])
                            elif key == 'gt_bboxes_3d':
                                data[key] = DataContainer(data_list_dict[key], cpu_only=True)
                            else:
                                data[key] = DataContainer(data_list_dict[key])
                                
                else:
                    data_list_dict = dict()
                    keys = list(data.keys())
                    for key in keys:
                        data_list_dict[key] = [data[key].data if isinstance(data[key], DataContainer) else data[key]]
                    cur_data = data
                    for _ in range(self.num_frames - 1):
                        prev_token = cur_data['img_metas'].data['prev_sample_idx']
                        if prev_token == '':
                            prev_token = cur_data['img_metas'].data['sample_idx']
                    #print("prev_token")
                    #print(prev_token)
                    #print(self.token_index_map[prev_token])
                        #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                        if prev_token not in self.token_index_map:
                                #prev_data = self.prepare_train_data(self.token_index_map[prev_token])
                                #prev_data['gt_labels_3d']=[prev_data['gt_labels_3d']]
                                prev_data=cur_data
                        else:
                                prev_data = self.prepare_train_data(self.token_index_map[prev_token])
        
                        if prev_data is None:
                            prev_data = cur_data
                        for key in keys:
                            data_list_dict[key].append(
                                prev_data[key].data if isinstance(prev_data[key], DataContainer) else prev_data[key])
                        #print(data_list_dict)
                        cur_data = prev_data
                    
                    for key in keys:
                        if key in ['img', 'queries', 'reference']:
                            data[key] = np.stack(data_list_dict[key], axis=0)
                        elif key == 'pred_results':
                            for key2 in ['boxes', 'scores', 'labels']:
                                data[key][key2] = np.stack([data_list[key2] for data_list in data_list_dict[key]], axis=0)
                        elif key == 'img_metas':
                            data['img_metas'].data['prev_' + key] = data_list_dict[key][1:]
                        elif key == 'points':
                            data[key] = DataContainer(data_list_dict[key])
                        elif key == 'gt_bboxes_3d':
                            data[key] = DataContainer(data_list_dict[key], cpu_only=True)
                        else:
                            data[key] = DataContainer(data_list_dict[key])
            return data
        
    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data \
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations \
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocal modified from SECOND.Pytorch
        #print(info.keys())
        if self.test_mode:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                prev_sample_idx=info['prev'],
                gt_boxes=info['gt_boxes']
            )
        else:
            input_dict = dict(
                sample_idx=info['token'],
                pts_filename=info['lidar_path'],
                sweeps=info['sweeps'],
                timestamp=info['timestamp'] / 1e6,
                img_sweeps=None if 'img_sweeps' not in info else info['img_sweeps'],
                radar_info=None if 'radars' not in info else info['radars'],
                scene_token=info['scene_token'],
                gt_boxes=info['gt_boxes'],
                prev_sample_idx=info['prev'],
            )
        
        if self.features_root is not None:
            if self.modality['use_lidar']:
                modal_path = info['lidar_path']
            else:
                modal_path = info['cams']['CAM_FRONT']['data_path']
            features_filename = os.path.join(self.features_root, modal_path.split('/')[-1].split('.')[0] + '.npz')
        else:
            features_filename = None

        lidar2ego = transform_matrix(
                info['lidar2ego_translation'], Quaternion(info['lidar2ego_rotation'])
        )
        ego2global = transform_matrix(
                info['ego2global_translation'], Quaternion(info['ego2global_rotation'])
        )
        poses = dict(lidar2ego=lidar2ego.astype(np.float32), ego2global=ego2global.astype(np.float32))
        
        input_dict['features_filename'] = features_filename
        input_dict['poses'] = poses
        input_dict['scene_token']=info['scene_token']
        #print("poses")
        #print(input_dict['poses'])
        if self.return_gt_info:
            input_dict['info'] = info

        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            lidar2cam_rts = []
            cam_intrinsics = []
            img_timestamp = []
            for cam_type, cam_info in info['cams'].items():
                img_timestamp.append(cam_info['timestamp'] / 1e6)
                image_paths.append(cam_info['data_path'])
                # obtain lidar to image transformation matrix
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info[
                    'sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                lidar2img_rts.append(lidar2img_rt)

                cam_intrinsics.append(viewpad)
                lidar2cam_rts.append(lidar2cam_rt.T)

            input_dict.update(
                dict(
                    img_timestamp=img_timestamp,
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsics,
                    lidar2cam=lidar2cam_rts,
                ))

        annos = self.get_ann_info(index)
        input_dict['ann_info'] = annos 
        
        return input_dict
