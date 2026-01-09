# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------

import mmcv
import copy, pdb
import torch, pdb, os
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from mmcv.runner import force_fp32, auto_fp16
from mmdet.core import multi_apply
from mmdet.models import DETECTORS
from mmdet.models.builder import build_backbone

from mmdet3d.models.builder import build_head
from mmdet3d.core import (Box3DMode, Coord3DMode, bbox3d2result,
                          merge_aug_bboxes_3d, show_result)
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector

from projects.mmdet3d_plugin.models.utils.grid_mask import GridMask
from projects.mmdet3d_plugin import SPConvVoxelization
from einops import rearrange
from mmcv.runner import load_checkpoint
import mmcv


def get_points_in_box(
    points,
    boxes,
    margin = 1.0,
    scale_box_sizes = 1.0
    ):
    """
    points -> num_points, 11 (N, 5)
    box -> num_boxes, 11 (M, 11)
    mask_shape -> num_points, num_boxes
    """
    
    N, _ = points.shape
    M, _ = boxes.shape

    x, y, z = points[:, [0]], points[:, [1]], points[:, [2]] # N,1
    cx, cy, cz = boxes[:, 0][None], boxes[:, 1][None], boxes[:, 2][None] # (1, M)
    dx, dy, dz, rz = boxes[:, 3][None], boxes[:, 4][None], boxes[:, 5][None], boxes[:, 6][None] # (1, M)
    
    dx *= scale_box_sizes
    dy *= scale_box_sizes
    dz *= scale_box_sizes
    
    shift_x, shift_y, shift_z = x - cx, y - cy, z - cz # (N, M)
    
    cosa, sina = torch.cos(-rz), torch.sin(-rz)
    local_x = shift_x * cosa + shift_y * (-sina)
    local_y = shift_x * sina + shift_y * cosa

    geom_mask = torch.logical_and(abs(shift_z) <= dz / 2.0, 
                        torch.logical_and(abs(local_x) <= dx / 2.0 + margin, 
                                        abs(local_y) <= dy / 2.0 + margin))
    
    return geom_mask


@DETECTORS.register_module()
class TemporalCmtDetector(MVXTwoStageDetector):

    def __init__(self,
                 use_grid_mask=False,
                 temporal_head=None,
                 query_feat_dim=256,
                 **kwargs):
        pts_voxel_cfg = kwargs.get('pts_voxel_layer', None)
        kwargs['pts_voxel_layer'] = None
        super(TemporalCmtDetector, self).__init__(**kwargs)
        
        self.temporal_head = build_head(temporal_head) if temporal_head is not None else None
        self.use_grid_mask = use_grid_mask
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)
            

    def init_weights(self):
        """Initialize model weights."""
        init_ckpt = self.init_cfg.get('model_init', None)
        
        if init_ckpt is not None:
            load_checkpoint(self, init_ckpt, map_location='cpu', strict=True)
            
        self.freeze_modules = [
            "pts_voxel_layer",
            "img_backbone",
            "img_neck",
            "pts_voxel_encoder",
            "pts_middle_encoder",
            "pts_backbone",
            "pts_neck",
            ]
        
        for module in self.freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            
    
    def extract_feat(self, points, img, img_metas):
        """Extract features from images and points."""
        points = [point[0] for point in points] # take t=0
        img = img[:,0,...].contiguous() 
        img_feats = self.extract_img_feat(img, img_metas)
        pts_feats = self.extract_pts_feat(points)
        return (img_feats, pts_feats)

    @auto_fp16(apply_to=('img'), out_fp32=True) 
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        if self.with_img_backbone and img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_(0)
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img.float())
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        return img_feats

    @force_fp32(apply_to=('pts', 'img_feats'))
    def extract_pts_feat(self, pts):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors,
                                                )
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x
    
    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      reference=None,
                      queries=None,
                      pred_results=None,
                      gt_bboxes_ignore=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        
        
        for module in self.freeze_modules:
            module = getattr(self, module)
            module.eval()
            
        img_feats, pts_feats = self.extract_feat(points, img, img_metas)
        
        losses = dict()
        if pts_feats or img_feats:
            
            losses_pts = self.forward_pts_train(pts_feats, img_feats, gt_bboxes_3d,
                                                gt_labels_3d, img_metas,reference, queries, pred_results,
                                                gt_bboxes_ignore)
            losses.update(losses_pts)
                    
        return losses

    @force_fp32(apply_to=('pts_feats', 'img_feats'))
    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          reference,
                          queries,
                          pred_results,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
            
        num_frames = queries.shape[1]
        queries = [queries[:, i] for i in range(num_frames)]
        for key in pred_results.keys():
            pred_results[key] = [pred_results[key][:, i] for i in range(num_frames)]
            
        outs, _, _ = self.pts_bbox_head(pts_feats, img_feats, img_metas, [reference], [queries], [pred_results])
        
        gt_bboxes_3d_curr = [all_boxes[0] for all_boxes in gt_bboxes_3d]
        gt_labels_3d_curr = [all_labels[0] for all_labels in gt_labels_3d]

        loss_inputs = [gt_bboxes_3d_curr, gt_labels_3d_curr, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     reference=None,
                     queries=None,
                     pred_results=None,
                     img=None, **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        if points is None:
            points = [None]
        if img is None:
            img = [None]
        for var, name in [(points, 'points'), (img, 'img'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
                
        return self.simple_test(reference[0], queries[0], pred_results[0], points[0], img_metas[0], img[0], **kwargs)
    
    
    @force_fp32(apply_to=('x', 'x_img'))
    def simple_test_pts(self, reference, queries, pred_results, x, x_img, img_metas, rescale=False):
        """Test function of point cloud branch."""
        
        queries = [queries[:, i] for i in range(queries.shape[1])]
        pred = dict()
        for key in pred_results.keys():
            pred[key] = [pred_results[key][:, i] for i in range(pred_results[key].shape[1])]
            
        outs, _, _ = self.pts_bbox_head(x, x_img, img_metas, [reference], [queries], [pred])
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    def simple_test(self, reference, queries, pred_results, points, img_metas, img=None, rescale=False):
        img_feats, pts_feats = self.extract_feat(
            points, img=img, img_metas=img_metas)
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        bbox_list = [dict() for i in range(len(img_metas))]
        if (pts_feats or img_feats) and self.with_pts_bbox:
            bbox_pts = self.simple_test_pts(reference, queries, pred_results, pts_feats, img_feats, img_metas, rescale=rescale)
            
            for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
                result_dict['pts_bbox'] = pts_bbox
                
        if img_feats and self.with_img_bbox:
            bbox_img = self.simple_test_img(img_feats, img_metas, rescale=rescale)
            
            for result_dict, img_bbox in zip(bbox_list, bbox_img):
                result_dict['img_bbox'] = img_bbox
                
        return bbox_list


@DETECTORS.register_module()
class CmtGuidanceDetector(MVXTwoStageDetector):

    def __init__(self,
                 use_grid_mask=False,
                 temporal_head=None,
                 qtnet_bbox_thresh=0.75,
                 **kwargs):
        pts_voxel_cfg = kwargs.get('pts_voxel_layer', None)
        kwargs['pts_voxel_layer'] = None
        super(CmtGuidanceDetector, self).__init__(**kwargs)
        
        self.temporal_head = build_head(temporal_head) if temporal_head is not None else None
        self.use_grid_mask = use_grid_mask
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.qtnet_bbox_thresh = qtnet_bbox_thresh
        
        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)
            

    def init_weights(self):
        """Initialize model weights."""
    
        if self.init_cfg is not None:
            for key, ckpt in self.init_cfg.items():
                load_checkpoint(getattr(self, key), ckpt, strict=False)
            
        self.freeze_modules = [
            ""
            "img_backbone",
            "img_neck",
            "pts_backbone",
            "pts_neck",
            "pts_bbox_head"
            ]
        
        for module in self.freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            
    
    def extract_feat(self, points, img, img_metas):
        """Extract features from images and points."""
        points = [point[0] for point in points] # take t=0
        img = img[:,0,...].contiguous() 
        img_feats = self.extract_img_feat(img, img_metas)
        pts_feats = self.extract_pts_feat(points)
        return (img_feats, pts_feats)
    
    def extract_guided_feat(self, points, img, img_metas, pred_results):
        """Extract features from images and points."""
        points = [point[0] for point in points] # take t=0
        img = img[:,0,...].contiguous() 
        img_feats = self.extract_img_feat(img, img_metas)
        pts_feats = self.extract_guided_pts_feat(points, pred_results)
        return (img_feats, pts_feats)

    @auto_fp16(apply_to=('img'), out_fp32=True) 
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        if self.with_img_backbone and img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_(0)
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img.float())
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        return img_feats

    @force_fp32(apply_to=('pts', 'img_feats'))
    def extract_pts_feat(self, pts):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x
    
    @force_fp32(apply_to=('pts', 'img_feats'))
    def extract_guided_pts_feat(self, pts, pred_results):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None
        voxels, num_points, coors = self.voxelize_with_guidance(pts, pred_results)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x
    
    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    
    @torch.no_grad()
    @force_fp32()
    def voxelize_with_guidance(self, points, pred_results):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        guidance_boxes = pred_results['boxes'][:, 0, ...]
        guidance_scores = pred_results['scores'][:, 0, ...]
        
        voxels, coors, num_points = [], [], []
        for idx, (res, boxes, scores) in enumerate(zip(points, guidance_boxes, guidance_scores)):
            
            thresh_indices = torch.where(scores >= self.qtnet_bbox_thresh)[0]
            selected_boxes = boxes[thresh_indices]
            points_in_box_mask = get_points_in_box(res, selected_boxes)
            guidance_vector = torch.any(points_in_box_mask, dim=1, keepdim=True)

            final_res = torch.cat([res, guidance_vector], dim=1)
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(final_res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
            
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      reference=None,
                      queries=None,
                      pred_results=None,
                      gt_bboxes_ignore=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
            
        pred_results: dict(
            'boxes' (4,5,900,9), 
            'scores' (4,5,900), 
            'labels', (4,5,900))
            4 -> bs
            5 -> Ts
        """        
        for module in self.freeze_modules:
            module = getattr(self, module)
            module.eval()
            
        img_feats, pts_feats = self.extract_guided_feat(points, img, img_metas, pred_results)
        
        losses = dict()
        if pts_feats or img_feats:
            
            losses_pts = self.forward_pts_train(pts_feats, img_feats, gt_bboxes_3d,
                                                gt_labels_3d, img_metas,reference, queries, pred_results,
                                                gt_bboxes_ignore)
            losses.update(losses_pts)
                    
        return losses

    @force_fp32(apply_to=('pts_feats', 'img_feats'))
    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          reference,
                          queries,
                          pred_results,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
            
        num_frames = queries.shape[1]
        queries = [queries[:, i] for i in range(num_frames)]
        for key in pred_results.keys():
            pred_results[key] = [pred_results[key][:, i] for i in range(num_frames)]
            
        outs, _, _ = self.pts_bbox_head(pts_feats, img_feats, img_metas)
        
        gt_bboxes_3d_curr = [all_boxes[0] for all_boxes in gt_bboxes_3d]
        gt_labels_3d_curr = [all_labels[0] for all_labels in gt_labels_3d]

        loss_inputs = [gt_bboxes_3d_curr, gt_labels_3d_curr, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     reference=None,
                     queries=None,
                     pred_results=None,
                     img=None, **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        if points is None:
            points = [None]
        if img is None:
            img = [None]
        for var, name in [(points, 'points'), (img, 'img'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
                
        return self.simple_test(reference[0], queries[0], pred_results[0], points[0], img_metas[0], img[0], **kwargs)
    
    
    @force_fp32(apply_to=('x', 'x_img'))
    def simple_test_pts(self, reference, queries, pred_results, x, x_img, img_metas, rescale=False):
        """Test function of point cloud branch."""
        
        queries = [queries[:, i] for i in range(queries.shape[1])]
        pred = dict()
        for key in pred_results.keys():
            pred[key] = [pred_results[key][:, i] for i in range(pred_results[key].shape[1])]
            
        outs, _, _ = self.pts_bbox_head(x, x_img, img_metas)
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    def simple_test(self, reference, queries, pred_results, points, img_metas, img=None, rescale=False):
        img_feats, pts_feats = self.extract_guided_feat(points, img, img_metas, pred_results)
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        bbox_list = [dict() for i in range(len(img_metas))]
        if (pts_feats or img_feats) and self.with_pts_bbox:
            bbox_pts = self.simple_test_pts(reference, queries, pred_results, pts_feats, img_feats, img_metas, rescale=rescale)
            
            for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
                result_dict['pts_bbox'] = pts_bbox
                
        if img_feats and self.with_img_bbox:
            bbox_img = self.simple_test_img(img_feats, img_metas, rescale=rescale)
            
            for result_dict, img_bbox in zip(bbox_list, bbox_img):
                result_dict['img_bbox'] = img_bbox
                
        return bbox_list



@DETECTORS.register_module()
class TemporalCmtGTDetector(MVXTwoStageDetector):

    def __init__(self,
                 use_grid_mask=False,
                 temporal_head=None,
                 query_feat_dim=256,
                 **kwargs):
        pts_voxel_cfg = kwargs.get('pts_voxel_layer', None)
        kwargs['pts_voxel_layer'] = None
        super(TemporalCmtGTDetector, self).__init__(**kwargs)
        
        self.temporal_head = build_head(temporal_head) if temporal_head is not None else None
        self.use_grid_mask = use_grid_mask
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)
            
        self.freeze_modules = [
            "pts_voxel_layer",
            "img_backbone",
            "img_neck",
            "pts_voxel_encoder",
            "pts_middle_encoder",
            "pts_backbone",
            "pts_neck",
            ]
        
        for module in self.freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            

    def init_weights(self):
        """Initialize model weights."""
        init_ckpt = self.init_cfg.get('model_init', None)
        
        if init_ckpt is not None:
            load_checkpoint(self, init_ckpt, map_location='cpu', strict=True)
            
        freeze_modules = []
        
        for module in freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            
    
    def extract_feat(self, points, img, img_metas):
        """Extract features from images and points."""
        points = [point[0] for point in points] # take t=0
        img = img[:,0,...].contiguous() 
        img_feats = self.extract_img_feat(img, img_metas)
        pts_feats = self.extract_pts_feat(points)
        return (img_feats, pts_feats)

    @auto_fp16(apply_to=('img'), out_fp32=True) 
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        if self.with_img_backbone and img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_(0)
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img.float())
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        return img_feats

    @force_fp32(apply_to=('pts', 'img_feats'))
    def extract_pts_feat(self, pts):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors,
                                                )
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x
    
    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      reference=None,
                      queries=None,
                      pred_results=None,
                      gt_bboxes_ignore=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # bbox_shapes = [metas['gt_bboxes_3d'].data.tensor.shape for metas in img_metas]
        # gt_bboxes_3d_curr = [all_boxes[0].tensor.shape for all_boxes in gt_bboxes_3d]
        
        # pdb.set_trace()
        for module in self.freeze_modules:
            module = getattr(self, module)
            module.eval()
        
        img_feats, pts_feats = self.extract_feat(points, img, img_metas)
        
        losses = dict()
        if pts_feats or img_feats:
            
            losses_pts = self.forward_pts_train(pts_feats, img_feats, gt_bboxes_3d,
                                                gt_labels_3d, img_metas,reference, queries, pred_results,
                                                gt_bboxes_ignore)
            losses.update(losses_pts)
                    
        return losses

    @force_fp32(apply_to=('pts_feats', 'img_feats'))
    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          reference,
                          queries,
                          pred_results,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
            
        num_frames = queries.shape[1]
        queries = [queries[:, i] for i in range(num_frames)]
        for key in pred_results.keys():
            pred_results[key] = [pred_results[key][:, i] for i in range(num_frames)]
            
        outs, _, _ = self.pts_bbox_head(pts_feats, img_feats, img_metas, [reference], [queries], [pred_results], [gt_bboxes_3d])
        
        gt_bboxes_3d_curr = [all_boxes[0] for all_boxes in gt_bboxes_3d]
        gt_labels_3d_curr = [all_labels[0] for all_labels in gt_labels_3d]
        
        loss_inputs = [gt_bboxes_3d_curr, gt_labels_3d_curr, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     reference=None,
                     queries=None,
                     pred_results=None,
                     gt_bboxes_3d=None,
                     img=None, **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        if points is None:
            points = [None]
        if img is None:
            img = [None]
        for var, name in [(points, 'points'), (img, 'img'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
                
        return self.simple_test(reference[0], queries[0], pred_results[0], points[0], img_metas[0], img[0], gt_bboxes_3d=gt_bboxes_3d, **kwargs)
    
    
    @force_fp32(apply_to=('x', 'x_img'))
    def simple_test_pts(self, reference, queries, pred_results, x, x_img, img_metas, rescale=False, gt_bboxes_3d=None):
        """Test function of point cloud branch."""
        
        queries = [queries[:, i] for i in range(queries.shape[1])]
        pred = dict()
        for key in pred_results.keys():
            pred[key] = [pred_results[key][:, i] for i in range(pred_results[key].shape[1])]
        
        outs, _, _ = self.pts_bbox_head(x, x_img, img_metas, [reference], [queries], [pred])
        # outs, _, _ = self.pts_bbox_head(x, x_img, img_metas, [reference], [queries], [pred], gt_bboxes_3d)
        bs = len(x[0])
        total_gt_boxes = [len(gt_bboxes_3d[0][idx][0].tensor) for idx in range(bs)]
        
        data = mmcv.load("query_gt_counts.pkl")
        data['gt'].extend(total_gt_boxes)
        mmcv.dump(data, "query_gt_counts.pkl")
        
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    def simple_test(self, reference, queries, pred_results, points, img_metas, img=None, rescale=False, gt_bboxes_3d=None):
        img_feats, pts_feats = self.extract_feat(
            points, img=img, img_metas=img_metas)
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        bbox_list = [dict() for i in range(len(img_metas))]
        if (pts_feats or img_feats) and self.with_pts_bbox:
            bbox_pts = self.simple_test_pts(reference, queries, pred_results, pts_feats, img_feats, img_metas, rescale=rescale, gt_bboxes_3d=gt_bboxes_3d)
            
            for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
                result_dict['pts_bbox'] = pts_bbox
                
        if img_feats and self.with_img_bbox:
            bbox_img = self.simple_test_img(img_feats, img_metas, rescale=rescale)
            
            for result_dict, img_bbox in zip(bbox_list, bbox_img):
                result_dict['img_bbox'] = img_bbox
                
        return bbox_list


@DETECTORS.register_module()
class TemporalFullCmtDetector(MVXTwoStageDetector):

    def __init__(self,
                 use_grid_mask=False,
                 temporal_head=None,
                 query_feat_dim=256,
                 **kwargs):
        pts_voxel_cfg = kwargs.get('pts_voxel_layer', None)
        kwargs['pts_voxel_layer'] = None
        super(TemporalFullCmtDetector, self).__init__(**kwargs)
        
        self.temporal_head = build_head(temporal_head) if temporal_head is not None else None
        self.use_grid_mask = use_grid_mask
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)
        
        # self.null_token = nn.Parameter(
        #     data = torch.randn((1, query_feat_dim)),
        #     requires_grad = True)

    def init_weights(self):
        """Initialize model weights."""
        init_ckpt = self.init_cfg.get('model_init', None)
        
        if init_ckpt is not None:
            load_checkpoint(self, init_ckpt, map_location='cpu', strict=True)
            
        freeze_modules = [
            "pts_voxel_layer",
            "img_backbone",
            "img_neck",
            "pts_voxel_encoder",
            "pts_middle_encoder",
            "pts_backbone",
            "pts_neck",
            ]
        
        for module in freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            
    
    def extract_feat(self, points, img, img_metas):
        """Extract features from images and points."""
        img_feats = self.extract_img_feat(img, img_metas)
        pts_feats = self.extract_pts_feat(points)
        return (img_feats, pts_feats)
    

    @auto_fp16(apply_to=('img'), out_fp32=True) 
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        if self.with_img_backbone and img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)
                            
            B, T, N, C, H, W = img.size()
            img = rearrange(img, 'B T N C H W -> T B N C H W').reshape(T * B * N, C, H, W)
            
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        
        img_feats = [feature.reshape((T, B*N, *feature.shape[-3:])) for feature in img_feats]
        
        return img_feats

    @force_fp32(apply_to=('pts'))
    def extract_pts_feat(self, pts):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None

        outs = []
        bs = len(pts)
        ts = len(pts[0])
        
        # frame1_pts = [point[0] for point in pts]
        # frame1_voxels, frame1_pts, frame1_coords = self.voxelize(frame1_pts)
        
        voxels, num_points, coors = self.voxelize_temporal(pts)
        # voxels, num_points, coors = self.voxelize(pts)
        # voxels, num_points, coors = self.voxelize_with_temporal_info(pts, queries, boxes_list, scores_list)
        # voxels -> (N, max_pts_per_voxel, 5 + query_dim)
        # num_points -> (N)
        # coors -> (N, 4)
        
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x.float())
        if self.with_pts_neck:
            x = self.pts_neck(x) # [4, 512, 180, 180] -> [bs*Ts, c, h, w] frame order
        
        # frame1_voxel_features = self.pts_voxel_encoder(frame1_voxels, frame1_pts, frame1_coords)
        # new_bs = frame1_coords[-1, 0] + 1
        # frame1_x = self.pts_middle_encoder(frame1_voxel_features, frame1_coords, new_bs)
        # frame1_x = self.pts_backbone(frame1_x.float())
        
        # if self.with_pts_neck:
        #     frame1_x = self.pts_neck(frame1_x)
        x = [feat.reshape((ts, bs, *feat.shape[1:])) for feat in x]        
        return x
    
    @torch.no_grad()
    @force_fp32()
    def voxelize_temporal(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        
        voxels, coors, num_points = [], [], []
        
        all_points = []
        bs = len(points)
        frames = len(points[0])
        
        # points = [[frames] batch size], len(points) = bs, len(points[0]) = frames
        # 
        
        # for point in points:
        #     all_points.extend(point)
        # for frame_id in range(frames):
        #     for batch in range(bs):
        #         all_points.append(points[batch][frame_id])
        # creating FRAME-MAJOR order.
        all_points = [points[b][f] for f in range(frames) for b in range(bs)]
        
        for res in all_points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
            
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    @force_fp32()
    def voxelize_with_feature(self, points, queries, boxes, scores):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        
        for batch_idx, (res, box_res, score_res, query_feat) in enumerate(zip(points, boxes, scores, queries)):
            
            geom_mask = get_points_in_box(res, box_res)
            point_indices, box_indices = torch.where(geom_mask)
            seg_feature = torch.repeat_interleave(self.null_token, repeats=len(points), dim=0)
            seg_feature[point_indices, :] = query_feat[box_indices, :] * score_res[box_indices]
            res = torch.cat([res, seg_feature], dim=1)            
            
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
            
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        
        return voxels, num_points, coors_batch
    
    def get_temporal_feats(
        self,
        reference=None,
        queries=None,
        pred_results=None,
        img_metas=None
        ):
        
        num_frames = queries.shape[1]
        queries = [queries[:, i] for i in range(num_frames)]
        for key in pred_results.keys():
            pred_results[key] = [pred_results[key][:, i] for i in range(num_frames)]
        
        outs, queries= self.temporal_head([reference],[queries], None, img_metas, [pred_results])
        outs = self.bbox_coder.decode(outs)
        num_samples = len(outs)
        
        boxes_list = []
        scores_list = []
        labels_list = []
        
        for i in range(num_samples):
            preds = outs[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            scores = preds['scores']
            labels = preds['labels']
            boxes_list.append(bboxes)
            scores_list.append(scores)
            labels_list.append(labels)
              
        return boxes_list, scores_list, labels_list, queries
        
            
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      reference=None,
                      queries=None,
                      pred_results=None,
                      gt_bboxes_ignore=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        # boxes_list, scores_list, labels_list, queries = self.get_temporal_feats(reference, queries, pred_results, img_feats)
        img_feats, pts_feats = self.extract_feat(points, img, img_metas)
        
        losses = dict()
        if pts_feats or img_feats:
            
            losses_pts = self.forward_pts_train(pts_feats, img_feats, gt_bboxes_3d,
                                                gt_labels_3d, img_metas,
                                                gt_bboxes_ignore)
            losses.update(losses_pts)

        # with open("losses.txt", "w") as fp:
        #     print_list = [losses[key].item() for key in losses]
        #     print(print_list, file=fp)
            
        return losses

    @force_fp32(apply_to=('pts_feats', 'img_feats'))
    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        outs, _, _ = self.pts_bbox_head(pts_feats, img_feats, img_metas)
        
        gt_bboxes_3d_curr = [all_boxes[0] for all_boxes in gt_bboxes_3d]
        gt_labels_3d_curr = [all_labels[0] for all_labels in gt_labels_3d]

        loss_inputs = [gt_bboxes_3d_curr, gt_labels_3d_curr, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     img=None, **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        if points is None:
            points = [None]
        if img is None:
            img = [None]
        for var, name in [(points, 'points'), (img, 'img'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
                
        return self.simple_test(points[0], img_metas[0], img[0], **kwargs)

    
    def forward_save(self, **kwargs):
        
        query_dir = "/home/ashri/hunseok-datasets/object-detection-datasets/nuscenes-cmt-queryFeats/"
        assert os.path.exists(query_dir)
        
        
        # kwargs['img_metas'][0][batch_idx].keys()
        # dict_keys(['filename', 'ori_shape', 'img_shape', 'lidar2img', 
        # 'pad_shape', 'scale_factor', 'flip', 'pcd_horizontal_flip', 
        # 'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d', 
        # 'img_norm_cfg', 'pcd_trans', 'sample_idx', 'pcd_scale_factor', 
        # 'pcd_rotation', 'pts_filename', 'transformation_3d_flow', 'timestamp'])
        # bbox_results, queries, reference = self.forward_test(**kwargs)

        points = kwargs['points'][0]
        img = kwargs['img'][0]
        img_metas = kwargs['img_metas'][0]
        rescale= kwargs['rescale']
                
        img_feats, pts_feats = self.extract_feat(points, img, img_metas)
        bbox_outs, queries, reference = self.pts_bbox_head(pts_feats, img_feats, img_metas)        
        bbox_list = self.pts_bbox_head.get_bboxes(bbox_outs, img_metas, rescale=rescale)
        
        
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        
        saves = []
        
        for batch_idx in range(len(bbox_results)):
            
            base_name = img_metas[batch_idx]['pts_filename'].split('/')[-1].split('.')[0] + '.npz'
            
            boxes = bbox_results[batch_idx]['boxes_3d'].tensor.detach().cpu().numpy()
            scores = bbox_results[batch_idx]['scores_3d'].detach().cpu().numpy()
            labels = bbox_results[batch_idx]['labels_3d'].cpu().numpy()

            query_feat=queries[0][:, batch_idx, :, :].T.cpu().numpy()
            reference_feat = reference[0][batch_idx, :, :].cpu().numpy()
            
            filename = os.path.join(query_dir, base_name)
            np.savez_compressed(
                filename,
                boxes=boxes,
                scores=scores,
                labels=labels,
                query_feat=query_feat,
                reference_feat=reference_feat
            )
            
            saves.append(True)
        
        return saves
    
    @force_fp32(apply_to=('x', 'x_img'))
    def simple_test_pts(self, x, x_img, img_metas, rescale=False):
        """Test function of point cloud branch."""
        outs, _, _ = self.pts_bbox_head(x, x_img, img_metas)
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    def simple_test(self, points, img_metas, img=None, rescale=False):
        img_feats, pts_feats = self.extract_feat(
            points, img=img, img_metas=img_metas)
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        bbox_list = [dict() for i in range(len(img_metas))]
        if (pts_feats or img_feats) and self.with_pts_bbox:
            bbox_pts = self.simple_test_pts(pts_feats, img_feats, img_metas, rescale=rescale)
            
            for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
                result_dict['pts_bbox'] = pts_bbox
                
        if img_feats and self.with_img_bbox:
            bbox_img = self.simple_test_img(img_feats, img_metas, rescale=rescale)
            
            for result_dict, img_bbox in zip(bbox_list, bbox_img):
                result_dict['img_bbox'] = img_bbox
                
        return bbox_list

