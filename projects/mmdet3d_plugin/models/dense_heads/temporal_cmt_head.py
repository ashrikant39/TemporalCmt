from distutils.command.build import build
import enum
from turtle import down
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, build_conv_layer
from mmcv.cnn.bricks.transformer import FFN, build_positional_encoding
from mmcv.runner import BaseModule, force_fp32
from mmcv.cnn import xavier_init, constant_init, kaiming_init
from mmdet.core import (bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh,
                        build_assigner, build_sampler, multi_apply,
                        reduce_mean, build_bbox_coder)
from mmdet.models.utils import build_transformer
from mmdet.models import HEADS, build_loss
from mmdet.models.utils import NormedLinear
from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
from mmdet.models.utils.transformer import inverse_sigmoid
from mmdet3d.models.utils.clip_sigmoid import clip_sigmoid
from mmdet3d.models import builder
from mmdet3d.core import (circle_nms, draw_heatmap_gaussian, gaussian_radius,
                          xywhr2xyxyr)
from einops import rearrange
import collections, mmcv

from functools import reduce
from projects.mmdet3d_plugin.core.bbox.util import normalize_bbox
import pdb, mmcv
from .cmt_head import pos2embed, LayerNormFunction, GroupLayerNorm1d, SeparateTaskHead, CmtHead
from .qtnet_head import MTMDecoder
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torch.distributions.multivariate_normal import MultivariateNormal
import torch_scatter, time
from functools import wraps

def timeit_cuda(filename=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.time()
            result = fn(*args, **kwargs)
            torch.cuda.synchronize()
            end = time.time()

            message = f"{fn.__name__} took {end - start:.6f} sec (CUDA)"

            if filename is not None:
                # append to file
                with open(filename, "a") as fp:
                    print(message, file=fp)
            else:
                # print to stdout
                print(message)

            return result
        return wrapper
    return decorator

def draw_bev_boxes(boxes, ax=None, color='g', draw_vel=False):
    """
    boxes: (N, 9) array → [x, y, z, l, w, h, theta, vx, vy]
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(16, 16))

    for i, box in enumerate(boxes):
        x, y, z, l, w, h, yaw, vx, vy = box

        # Rectangle corners before rotation (centered at 0)
        corners = np.array([
            [ l/2,  w/2],
            [ l/2, -w/2],
            [-l/2, -w/2],
            [-l/2,  w/2]
        ])

        # Rotation matrix (yaw about Z)
        rot = np.array([
            [ np.cos(yaw), -np.sin(yaw)],
            [ np.sin(yaw),  np.cos(yaw)]
        ])

        # Rotate and translate to global position
        rotated = corners @ rot.T + np.array([x, y])

        # Draw polygon
        polygon = patches.Polygon(rotated, closed=True, edgecolor=color, facecolor='none', linewidth=1.5)
        ax.add_patch(polygon)

        # Optionally draw heading (front edge)
        front_mid = rotated[0:2].mean(axis=0)
        
        if i == 0:
            ax.plot([x, front_mid[0]], [y, front_mid[1]], color=color, linewidth=1.0, label='GT Boxes')
        else:
            ax.plot([x, front_mid[0]], [y, front_mid[1]], color=color, linewidth=1.0)

        # Optionally draw velocity arrow
        if draw_vel:
            ax.arrow(x, y, vx, vy, color=color, width=0.05, head_width=0.3, alpha=0.7)

    ax.set_aspect('equal')
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("GT Bounding Boxes and Predicted Shifts")
    return ax


def get_bev_points_in_box(points, boxes):
    """
    points -> num_points, 11 (N, 11)
    box -> num_boxes, 11 (M, 11)
    mask_shape -> num_points, num_boxes
    """
    x, y = points[:, [0]], points[:, [1]]
    cx, cy = boxes[:, 0][None], boxes[:, 1][None]
    dx, dy, rz = boxes[:, 3][None], boxes[:, 4][None], boxes[:, 6][None] # (1, M)
    shift_x, shift_y = x - cx, y - cy
    
    MARGIN = 1e-1
    cosa, sina = torch.cos(-rz), torch.sin(-rz)
    local_x = shift_x * cosa + shift_y * (-sina)
    local_y = shift_x * sina + shift_y * cosa

    geom_mask = torch.logical_and(abs(local_x) <= dx / 2.0 + MARGIN, abs(local_y) <= dy / 2.0 + MARGIN)
    return geom_mask


@HEADS.register_module()
class CmtGuidedFeatsHead(CmtHead):

    def __init__(
        self,
        *args,
        num_frames=2,
        ffn_channel=256,
        dropout=0.1,
        activation='relu',
        num_layers=6,
        extension=True,
        enable_dn_training=True,
        num_prev_queries=50,
        out_size_factor=8,
        max_diff=[4, 4, 5, 5.5, 3, 0.2, 13, 3, 1, 0.2],
        guidance_score_thresh=0.5,
        temporal_bbox_coder=None,
        qtnet_common_heads=dict(center=(2, 3), height=(1, 3), dim=(3, 3), rot=(2, 3), vel=(2, 3)),
        **kwargs
        ):
        
        separate_head = copy.deepcopy(kwargs['separate_head'])
        transformer = copy.deepcopy(kwargs['transformer'])
        
        super(CmtGuidedFeatsHead, self).__init__(*args, **kwargs)
        
        hidden_dim = kwargs['hidden_dim']
        self.num_frames = num_frames
        self.extension = extension
        self.num_prev_queries = num_prev_queries
        self.enable_dn_training = enable_dn_training
        self.guidance_score_thresh = guidance_score_thresh
        self.out_size_factor = out_size_factor
        self.grid_size = self.train_cfg.grid_size if self.train_cfg is not None else self.test_cfg.grid_size
        # self.mtm_decoder= nn.ModuleList([
        #     MTMDecoder(hidden_dim, ffn_channel, dropout, activation) for _ in range(num_layers)
        # ])
        
        self.temporal_bbox_coder = build_bbox_coder(temporal_bbox_coder) if temporal_bbox_coder is not None else self.bbox_coder
        
        self.voxel_size = temporal_bbox_coder.voxel_size
        # assuming `hidden_dim = C` and `num_layers=6`
        # self.fuse_query = nn.ModuleList([nn.Conv1d(2*hidden_dim, hidden_dim, kernel_size=1) for _ in range(num_layers)])
        # self.qtnet_task_heads = nn.ModuleList()
        
        # for num_cls in self.num_classes:
        #     heads = copy.deepcopy(qtnet_common_heads)
        #     heads.update(dict(cls_logits=(num_cls, 2)))
        #     separate_head.update(
        #         in_channels=hidden_dim,
        #         heads=heads, num_cls=num_cls,
        #         groups=transformer.decoder.num_layers if transformer is not None else num_layers
        #     )
        #     self.qtnet_task_heads.append(builder.build_head(separate_head))
        
        self.max_diff = np.asarray(max_diff, dtype=np.float32)
        
        self.init_weights()
        
        self.freeze_modules = [
            "reference_points",
            "shared_conv",
            "bev_embedding",
            "rv_embedding"
        ]
        
        for module in self.freeze_modules:
            for param in getattr(self, module).parameters():
                param.requires_grad = False
            
        
    def init_weights(self):
        nn.init.uniform_(self.reference_points.weight.data, 0, 1)   

    @property
    def coords_bev(self):
        cfg = self.train_cfg if self.train_cfg else self.test_cfg
        x_size, y_size = (
            cfg['grid_size'][1] // self.downsample_scale,
            cfg['grid_size'][0] // self.downsample_scale
        )
        meshgrid = [[0, x_size - 1, x_size], [0, y_size - 1, y_size]]
        batch_y, batch_x = torch.meshgrid(*[torch.linspace(it[0], it[1], it[2]) for it in meshgrid])
        batch_x = (batch_x + 0.5) / x_size
        batch_y = (batch_y + 0.5) / y_size
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)
        coord_base = coord_base.view(2, -1).transpose(1, 0) # (H*W, 2)
        return coord_base
    
    @torch.no_grad()
    def mtm_attn(self, prev_center, prev_label, cur_center, cur_label):
        batch_size = prev_center.shape[0]
        # (N, M), detections: N, tracks: M
        N = cur_center.shape[1]
        M = prev_center.shape[1]
        dist = (
            ((prev_center.reshape(batch_size, 1, -1, 2) - cur_center.reshape(batch_size, -1, 1, 2)) ** 2).sum(axis=3))
        dist = torch.sqrt(dist)
        max_diff = torch.from_numpy(self.max_diff).to(prev_label.device)
        max_diff = max_diff[cur_label]
        mask = ((dist > max_diff.reshape(batch_size, N, 1)) + (
                cur_label.reshape(batch_size, N, 1) != prev_label.reshape(batch_size, 1, M))) > 0
        dist = dist + mask * 1e8

        mtm_map = (-1 * dist).softmax(dim=-1)

        return mtm_map
    

    def prepare_for_dn(self, batch_size, reference_points, num_curr_queries,  img_metas, apply_dn=False):
        if self.training and apply_dn:
            targets = [torch.cat((img_meta['gt_bboxes_3d']._data.gravity_center, img_meta['gt_bboxes_3d']._data.tensor[:, 3:]),dim=1) for img_meta in img_metas ]
            labels = [img_meta['gt_labels_3d']._data for img_meta in img_metas ]
            known = [(torch.ones_like(t)).cuda() for t in labels]
            know_idx = known
            unmask_bbox = unmask_label = torch.cat(known)
            known_num = [t.size(0) for t in targets]
            labels = torch.cat([t for t in labels])
            boxes = torch.cat([t for t in targets])
            batch_idx = torch.cat([torch.full((t.size(0), ), i) for i, t in enumerate(targets)])

            known_indice = torch.nonzero(unmask_label + unmask_bbox)
            known_indice = known_indice.view(-1)
            # add noise
            groups = min(self.scalar, num_curr_queries // max(known_num))
            known_indice = known_indice.repeat(groups, 1).view(-1)
            known_labels = labels.repeat(groups, 1).view(-1).long().to(reference_points.device)
            known_labels_raw = labels.repeat(groups, 1).view(-1).long().to(reference_points.device)
            known_bid = batch_idx.repeat(groups, 1).view(-1)
            known_bboxs = boxes.repeat(groups, 1).to(reference_points.device)
            known_bbox_center = known_bboxs[:, :3].clone()
            known_bbox_scale = known_bboxs[:, 3:6].clone()
            
            if self.bbox_noise_scale > 0:
                diff = known_bbox_scale / 2 + self.bbox_noise_trans
                rand_prob = torch.rand_like(known_bbox_center) * 2 - 1.0
                known_bbox_center += torch.mul(rand_prob,
                                            diff) * self.bbox_noise_scale
                known_bbox_center[..., 0:1] = (known_bbox_center[..., 0:1] - self.pc_range[0]) / (self.pc_range[3] - self.pc_range[0])
                known_bbox_center[..., 1:2] = (known_bbox_center[..., 1:2] - self.pc_range[1]) / (self.pc_range[4] - self.pc_range[1])
                known_bbox_center[..., 2:3] = (known_bbox_center[..., 2:3] - self.pc_range[2]) / (self.pc_range[5] - self.pc_range[2])
                known_bbox_center = known_bbox_center.clamp(min=0.0, max=1.0)
                mask = torch.norm(rand_prob, 2, 1) > self.split
                known_labels[mask] = sum(self.num_classes)

            single_pad = int(max(known_num))
            pad_size = int(single_pad * groups)
            padding_bbox = torch.zeros(pad_size, 3).to(reference_points.device)
            """
            torch.Size([180, 3]), torch.Size([900, 3])
            torch.Size([170, 3]), torch.Size([900, 3])
            torch.Size([140, 3]), torch.Size([900, 3])
            torch.Size([110, 3]), torch.Size([900, 3])
            """
            padded_reference_points = torch.cat([padding_bbox, reference_points], dim=0).unsqueeze(0).repeat(batch_size, 1, 1) # prob
            
            if len(known_num):
                map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])  # [1,2, 1,2,3]
                map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(groups)]).long()
            if len(known_bid):
                padded_reference_points[(known_bid.long(), map_known_indice)] = known_bbox_center.to(reference_points.device)

            tgt_size = pad_size + num_curr_queries
            attn_mask = torch.ones(tgt_size, tgt_size).to(reference_points.device) < 0
            # match query cannot see the reconstruct
            attn_mask[pad_size:, :pad_size] = True
            # reconstruct cannot see each other
            for i in range(groups):
                if i == 0:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                if i == groups - 1:
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
                else:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True

            mask_dict = {
                'known_indice': torch.as_tensor(known_indice).long(),
                'batch_idx': torch.as_tensor(batch_idx).long(),
                'map_known_indice': torch.as_tensor(map_known_indice).long(),
                'known_lbs_bboxes': (known_labels, known_bboxs),
                'known_labels_raw': known_labels_raw,
                'know_idx': know_idx,
                'pad_size': pad_size
            }
            
        else:
            padded_reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1)
            attn_mask = None
            mask_dict = None

        return padded_reference_points, attn_mask, mask_dict

    def _rv_pe(self, img_feats, img_metas):
        BN, C, H, W = img_feats.shape
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        coords_h = torch.arange(H, device=img_feats[0].device).float() * pad_h / H
        coords_w = torch.arange(W, device=img_feats[0].device).float() * pad_w / W
        coords_d = 1 + torch.arange(self.depth_num, device=img_feats[0].device).float() * (self.pc_range[3] - 1) / self.depth_num
        coords_h, coords_w, coords_d = torch.meshgrid([coords_h, coords_w, coords_d])

        coords = torch.stack([coords_w, coords_h, coords_d, coords_h.new_ones(coords_h.shape)], dim=-1) # double here
        coords[..., :2] = coords[..., :2] * coords[..., 2:3]
        
        imgs2lidars = np.concatenate([np.linalg.inv(meta['lidar2img']) for meta in img_metas])
        imgs2lidars = torch.from_numpy(imgs2lidars).float().to(coords.device)
        coords_3d = torch.einsum('hwdo, bco -> bhwdc', coords, imgs2lidars)
        coords_3d = (coords_3d[..., :3] - coords_3d.new_tensor(self.pc_range[:3])[None, None, None, :] )\
                        / (coords_3d.new_tensor(self.pc_range[3:]) - coords_3d.new_tensor(self.pc_range[:3]))[None, None, None, :]
        coords_3d = coords_3d.float()
        return self.rv_embedding(coords_3d.reshape(*coords_3d.shape[:-2], -1))

    def _bev_query_embed(self, ref_points, img_metas):
        bev_embeds = self.bev_embedding(pos2embed(ref_points, num_pos_feats=self.hidden_dim))
        return bev_embeds

    def _rv_query_embed(self, ref_points, img_metas):
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        lidars2imgs = np.stack([meta['lidar2img'] for meta in img_metas])
        lidars2imgs = torch.from_numpy(lidars2imgs).float().to(ref_points.device)
        imgs2lidars = np.stack([np.linalg.inv(meta['lidar2img']) for meta in img_metas])
        imgs2lidars = torch.from_numpy(imgs2lidars).float().to(ref_points.device)
        ref_points = ref_points * (ref_points.new_tensor(self.pc_range[3:]) - ref_points.new_tensor(self.pc_range[:3])) + ref_points.new_tensor(self.pc_range[:3])
        proj_points = torch.einsum('bnd, bvcd -> bvnc', torch.cat([ref_points, ref_points.new_ones(*ref_points.shape[:-1], 1)], dim=-1), lidars2imgs) # double here
        
        proj_points_clone = proj_points.clone()
        z_mask = proj_points_clone[..., 2:3].detach() > 0
        proj_points_clone[..., :3] = proj_points[..., :3] / (proj_points[..., 2:3].detach() + z_mask * 1e-6 - (~z_mask) * 1e-6) 
        # proj_points_clone[..., 2] = proj_points.new_ones(proj_points[..., 2].shape) 
        
        mask = (proj_points_clone[..., 0] < pad_w) & (proj_points_clone[..., 0] >= 0) & (proj_points_clone[..., 1] < pad_h) & (proj_points_clone[..., 1] >= 0)
        mask &= z_mask.squeeze(-1)

        coords_d = 1 + torch.arange(self.depth_num, device=ref_points.device).float() * (self.pc_range[3] - 1) / self.depth_num
        proj_points_clone = torch.einsum('bvnc, d -> bvndc', proj_points_clone, coords_d) # double here
        proj_points_clone = torch.cat([proj_points_clone[..., :3], proj_points_clone.new_ones(*proj_points_clone.shape[:-1], 1)], dim=-1)
        projback_points = torch.einsum('bvndo, bvco -> bvndc', proj_points_clone, imgs2lidars) # double here

        projback_points = (projback_points[..., :3] - projback_points.new_tensor(self.pc_range[:3])[None, None, None, :] )\
                        / (projback_points.new_tensor(self.pc_range[3:]) - projback_points.new_tensor(self.pc_range[:3]))[None, None, None, :]
        
        projback_points = projback_points.float()
        rv_embeds = self.rv_embedding(projback_points.reshape(*projback_points.shape[:-2], -1))
        rv_embeds = (rv_embeds * mask.unsqueeze(-1)).sum(dim=1)
        return rv_embeds

    def query_embed(self, ref_points, img_metas):
        ref_points = inverse_sigmoid(ref_points.clone()).sigmoid()
        bev_embeds = self._bev_query_embed(ref_points, img_metas)
        rv_embeds = self._rv_query_embed(ref_points, img_metas)
        return bev_embeds, rv_embeds
    
    
    def _align_boxes(self, boxes, lidar2ego, ego2global, cur_lidar2ego, cur_ego2global, motion_update=True,
                     forward=True):
        B, L, _ = boxes.size()
        boxes = boxes.clone()
        center = boxes[..., 0:3]
        rot = boxes[..., 6:7]
        vel = boxes[..., 7:9]
        #extra = boxes[..., 9:]

        if motion_update:
            center[..., 0] = center[..., 0] + vel[..., 0] * 0.5 * 1 if forward else -1
            center[..., 1] = center[..., 1] + vel[..., 1] * 0.5 * 1 if forward else -1

        # (B, L, 4) (x, y, z, 1)
        expand_lidar_coord = torch.cat([center, center.new_ones((B, L, 1))], dim=-1)
        expand_lidar_vel_coord = torch.cat([vel, vel.new_ones((B, L, 1))], dim=-1)

        rot = rot + torch.atan2(cur_lidar2ego[..., 1, 0], cur_lidar2ego[..., 0, 0]).unsqueeze(-1).unsqueeze(-1)
        rot = rot + torch.atan2(cur_ego2global[..., 1, 0], cur_ego2global[..., 0, 0]).unsqueeze(-1).unsqueeze(-1)
        rot = rot - torch.atan2(ego2global[..., 1, 0], ego2global[..., 0, 0]).unsqueeze(-1).unsqueeze(-1)
        rot = rot - torch.atan2(lidar2ego[..., 1, 0], lidar2ego[..., 0, 0]).unsqueeze(-1).unsqueeze(-1)

        #  Use np.linalg.inv to solve the bug.
        lidar2ego = lidar2ego.cpu().numpy()
        ego2global = ego2global.cpu().numpy()
        lidar2ego_inverse = np.linalg.inv(lidar2ego)
        ego2global_inverse = np.linalg.inv(ego2global)
        lidar2ego_inverse = torch.from_numpy(lidar2ego_inverse).to(center.device)
        ego2global_inverse = torch.from_numpy(ego2global_inverse).to(center.device)
        tm = reduce(torch.bmm, [lidar2ego_inverse, ego2global_inverse, cur_ego2global, cur_lidar2ego])

        aligned_lidar_coord = tm.bmm(expand_lidar_coord.permute(0, 2, 1))[:, 0:3].permute(0, 2, 1)

        tm = reduce(torch.bmm,
                    [lidar2ego_inverse[:, 0:3, 0:3], ego2global_inverse[:, 0:3, 0:3], cur_ego2global[:, 0:3, 0:3],
                     cur_lidar2ego[:, 0:3, 0:3]])
        aligned_lidar_vel_coord = tm.bmm(expand_lidar_vel_coord.permute(0, 2, 1))[:, 0:2].permute(0, 2, 1)

        aligned_boxes = torch.cat([aligned_lidar_coord, boxes[..., 3:6], rot, aligned_lidar_vel_coord], dim=-1)
        return aligned_boxes, tm

    
    @torch.no_grad()
    def align_boxes(self, boxes, index, target_index, img_metas, motion_update=True, forward=True):
        batch_size = len(img_metas[0])

        cur_lidar2ego_list = list()
        cur_ego2global_list = list()
        prev_lidar2ego_list = list()
        prev_ego2global_list = list()

        for batch in range(batch_size):
            cur_poses = img_metas[target_index][batch]['poses']
            cur_lidar2ego_single = torch.from_numpy(cur_poses['lidar2ego']).to(boxes.device)
            cur_ego2global_single = torch.from_numpy(cur_poses['ego2global']).to(boxes.device)
            cur_lidar2ego_list.append(cur_lidar2ego_single)
            cur_ego2global_list.append(cur_ego2global_single)

            prev_poses = img_metas[index][batch]['poses']
            prev_lidar2ego_single = torch.from_numpy(prev_poses['lidar2ego']).to(boxes.device)
            prev_ego2global_single = torch.from_numpy(prev_poses['ego2global']).to(boxes.device)
            prev_lidar2ego_list.append(prev_lidar2ego_single)
            prev_ego2global_list.append(prev_ego2global_single)

        cur_lidar2ego = torch.stack(cur_lidar2ego_list, dim=0)
        cur_ego2global = torch.stack(cur_ego2global_list, dim=0)
        prev_lidar2ego = torch.stack(prev_lidar2ego_list, dim=0)
        prev_ego2global = torch.stack(prev_ego2global_list, dim=0)

        aligned_boxes, tm = self._align_boxes(boxes, cur_lidar2ego, cur_ego2global, prev_lidar2ego, prev_ego2global,
                                          motion_update, forward)
        return aligned_boxes, tm
    
    def forward_temporal_fusion(self, queries, pred_results, img_metas):
        device = queries[0].device
        num_frames = self.num_frames
        num_layers=6
        #print(queries[0].shape)
        #queries[0] = queries[0].permute(0, 3, 1, 2).contiguous()
        #batch_size, num_frames, num_layers, num_queries, query_dim = queries[0].shape

        fused_queries_list_cls = [[] for _ in range(num_layers)]
        fused_boxes_list = [[] for _ in range(num_layers)]
        fused_labels_list = [[] for _ in range(num_layers)]
        temporal_queries_list_cls = [[] for _ in range(num_layers)]

        num_iterations = num_frames - 2  # e.g., 3 for 5 frames

        for i in range(num_iterations):
            if i == 0:
                # Iteration 0: Predict Q'(t-2) using Q(t-3) and Q(t-4)
                prev_index = num_frames - 1  # Q(t-4)
                cur_index = num_frames - 2   # Q(t-3)

                cur_boxes = pred_results['boxes'][cur_index].to(device)      # [batch, num_boxes, ...]
                cur_labels = pred_results['labels'][cur_index].long().to(device)  # [batch, num_boxes]
                prev_boxes = pred_results['boxes'][prev_index].to(device)    # [batch, num_boxes, ...]
                prev_labels = pred_results['labels'][prev_index].long().to(device)  # [batch, num_boxes]

                aligned_boxes, tm = self.align_boxes(prev_boxes, prev_index, cur_index, img_metas, motion_update=True)
                aligned_prev_center = aligned_boxes[..., 0:2]  # [batch, num_boxes, 2]
                cur_center = cur_boxes[..., 0:2]              # [batch, num_boxes, 2]

                attn_map = self.mtm_attn(aligned_prev_center, prev_labels, cur_center, cur_labels)  # [batch, num_queries, num_prev_queries]

                for layer in range(num_layers):
                    cur_queries = queries[cur_index][:, :,: ,layer].to(device)      # [batch, num_queries, channel]
                    prev_queries_cls = queries[prev_index][:, :, :,layer].to(device)  # [batch, num_queries, channel]
                    #print(cur_queries.shape)
                    #print(prev_queries_cls.shape)
                    temporal_queries_cls = self.mtm_decoder[layer](cur_queries, prev_queries_cls, attn_map)  # [batch, num_queries, channel]
                    temporal_queries_list_cls[layer].append(temporal_queries_cls)

                    if self.extension:
                        prev_mask = torch.max(attn_map, dim=1).values             # [batch, num_queries]
                        prev_mask = torch.topk(-prev_mask, k=100, dim=-1).indices  # [batch, 100]
                        batch_index = torch.arange(prev_queries_cls.shape[0],dtype=torch.long, device=device).unsqueeze(-1).repeat(1, prev_mask.shape[-1])  # [batch, 100]

                        prev_mask_queries_cls = prev_queries_cls.permute(0, 2, 1)[batch_index, prev_mask].permute(0, 2, 1)  # [batch, 100, channel]
                        prev_mask_boxes = aligned_boxes[batch_index, prev_mask]                     # [batch, 100, ...]
                        prev_mask_labels = prev_labels[batch_index, prev_mask]                     # [batch, 100]

                        fused_queries_cls = torch.cat([cur_queries, prev_mask_queries_cls], dim=-1)  # [batch, 1000, channel]
                        fused_boxes = torch.cat([cur_boxes, prev_mask_boxes], dim=1)              # [batch, num_boxes + 100, ...]
                        fused_labels = torch.cat([cur_labels, prev_mask_labels], dim=1)          # [batch, num_boxes + 100]
                    else:
                        fused_queries_cls = torch.cat([cur_queries, prev_queries_cls], dim=-1)    # [batch, 1800, channel]
                        fused_boxes = torch.cat([cur_boxes, aligned_boxes], dim=1)              # [batch, num_boxes * 2, ...]
                        fused_labels = torch.cat([cur_labels, prev_labels], dim=1)              # [batch, num_boxes * 2]

                    fused_queries_list_cls[layer].append(fused_queries_cls)
                    fused_boxes_list[layer].append(fused_boxes)
                    fused_labels_list[layer].append(fused_labels)
            else:
                prev_index = num_frames - i - 1
                cur_index = prev_index - 1

                cur_boxes = pred_results['boxes'][cur_index].to(device)
                cur_labels = pred_results['labels'][cur_index].long().to(device)

                for layer in range(num_layers):
                    prev_queries_cls = fused_queries_list_cls[layer][-1] # [curr_queries + topk intersecting prev queries fused and conv-ed]
                    prev_boxes = fused_boxes_list[layer][-1]
                    prev_labels = fused_labels_list[layer][-1]
                    predicted_cur_queries = temporal_queries_list_cls[layer][-1] 

                    historical_cur_queries = queries[cur_index][:, :, :, layer].to(device)
                    fused  = torch.cat([predicted_cur_queries, historical_cur_queries], dim=1)
                    cur_queries = self.fuse_query[layer](fused)

                    aligned_boxes, tm = self.align_boxes(prev_boxes, prev_index, cur_index, img_metas, motion_update=True)
                    aligned_prev_center = aligned_boxes[..., 0:2]
                    cur_center = cur_boxes[..., 0:2]

                    attn_map = self.mtm_attn(aligned_prev_center, prev_labels, cur_center, cur_labels)

                    temporal_queries_cls = self.mtm_decoder[layer](cur_queries, prev_queries_cls, attn_map)
                    temporal_queries_list_cls[layer].append(temporal_queries_cls)

                    if self.extension:
                        prev_mask = torch.max(attn_map, dim=1).values
                        prev_mask = torch.topk(-prev_mask, k=100, dim=-1).indices
                        batch_index = torch.arange(prev_queries_cls.shape[0], device=device).unsqueeze(-1).repeat(1, 100)

                        prev_mask_queries_cls = prev_queries_cls.permute(0, 2, 1)[batch_index, prev_mask].permute(0, 2, 1)
                        prev_mask_boxes = aligned_boxes[batch_index, prev_mask]
                        prev_mask_labels = prev_labels[batch_index, prev_mask]

                        fused_queries_cls = torch.cat([cur_queries, prev_mask_queries_cls], dim=-1)
                        fused_boxes = torch.cat([cur_boxes, prev_mask_boxes], dim=1)
                        fused_labels = torch.cat([cur_labels, prev_mask_labels], dim=1)
                    else:
                        fused_queries_cls = torch.cat([prev_queries_cls, temporal_queries_list_cls[layer][-2]], dim=-1)
                        fused_boxes = torch.cat([prev_boxes, cur_boxes], dim=1)
                        fused_labels = torch.cat([prev_labels, cur_labels], dim=1)
                    
                    fused_queries_list_cls[layer].append(fused_queries_cls)
                    fused_boxes_list[layer].append(fused_boxes)
                    fused_labels_list[layer].append(fused_labels)
        
        return temporal_queries_list_cls
    
    def normalize_pos(self, xyz, pc_range):
        return (xyz - pc_range[:3])/(pc_range[3:] - pc_range[:3])
    
    def get_voxel_indices(self, points, pc_range):
        voxel_size = torch.tensor(self.voxel_size).to(points)
        return torch.floor((points[..., [1,2]] - pc_range[[0,1]]) / voxel_size[[0,1]]).long()//self.out_size_factor
    
    # @timeit_cuda("timings_sparse.txt")
    def apply_guidance_to_bev_feature_sparse(self, bev_feature, queries, boxes, scores, pc_range):
        
        bs = len(boxes)
        N, dim = self.coords_bev.shape
        bev_centers = ((self.coords_bev.to(boxes)) * (pc_range[3:5] - pc_range[:2]) + pc_range[:2])
        H, W = self.grid_size[0]//self.downsample_scale, self.grid_size[1]//self.downsample_scale
        
        for idx, (box, score) in enumerate(zip(boxes, scores)):
            
            thresh_indices = torch.where(score >= self.guidance_score_thresh)[0]
            mask = get_bev_points_in_box(bev_centers, box[thresh_indices])
            flat_indexes, box_indexes = torch.where(mask)
            score_values = score[box_indexes]
            normalization = torch_scatter.scatter(score_values, flat_indexes, dim=0, reduce='sum')
            scores_normed = score_values / normalization[flat_indexes]
            
            sparse_score_mask = torch.sparse_coo_tensor(indices=torch.stack([flat_indexes, box_indexes]), values=scores_normed, size=mask.shape).coalesce()
            scored_queries = torch.sparse.mm(sparse_score_mask, queries[idx, thresh_indices])
            x_indexes, y_indexes = flat_indexes % W, flat_indexes // W
            bev_feature[idx, :, y_indexes, x_indexes] += scored_queries[flat_indexes].T

        return bev_feature
    
    
    # @timeit_cuda("timings_dense.txt")
    def apply_guidance_to_bev_feature_dense(self, bev_feature, queries, boxes, scores, pc_range):
        
        bs = len(boxes)
        N, dim = self.coords_bev.shape
        bev_centers = ((self.coords_bev.to(boxes)) * (pc_range[3:5] - pc_range[:2]) + pc_range[:2])
        H, W = self.grid_size[0]//self.downsample_scale, self.grid_size[1]//self.downsample_scale
        
        total_thresh = []
        
        for idx, (box, score) in enumerate(zip(boxes, scores)):
            
            thresh_indices = torch.where(score >= self.guidance_score_thresh)[0]
            total_thresh.append(len(thresh_indices))
            mask = get_bev_points_in_box(bev_centers, box[thresh_indices])
            flat_indexes, box_indexes = torch.where(mask)
            score_mask = mask * score[thresh_indices]
            scored_queries = score_mask @ queries[idx, thresh_indices]
            x_indexes, y_indexes = flat_indexes % W, flat_indexes // W
            bev_feature[idx, :, y_indexes, x_indexes] += scored_queries[flat_indexes].T

        return bev_feature, total_thresh
    
    
    def replace_nearest_queries(self, initial_queries, cmt_queries, scores):

        # batch_indices, query_indices = torch.where(scores >= 0.5)
        # indices = torch.nonzero(scores >= 0.5, as_tuple=False)
        updated_queries = initial_queries.clone()
        bs = len(cmt_queries)        

        for idx in range(bs):
            indices = torch.where(scores[idx] >= self.guidance_score_thresh)[0]
            queries = cmt_queries[idx, indices]
            distances = torch.cdist(queries, initial_queries[idx])
            closest_query_indices = torch.argmin(distances, dim=1)
            updated_queries[idx, closest_query_indices] = queries
        
        return updated_queries


    def forward_single(self, x, x_img, img_metas, prev_reference, queries, pred_results):
        """
            x: [bs c h w]
            return List(dict(head_name: [num_dec x bs x num_query * head_dim]) ) x task_num
            
            x               :   (B, 256, 180, 180)
            x_img           :   (BN, 256, 40, 100)
            rv_pos_embeds   :   (BN, 40, 100, 256)
            bev_pos_embeds  :   (32400, 256)
            rv_query_embeds :   (B, 900, 256)
            bev_query_embeds:   (B, 900, 256)
            attn_mask       :   None
            
            x -> (B, c1, h1, w1) -> frame major order -> x[:bs] -> first frame, x[bs:2bs] -> second frame
            x_img -> (BN, c2, h2, w2)
            
        """
        assert self.num_frames == len(queries)
        self.num_proposals = queries[0].shape[-1]
        device = queries[0].device
        
        pc_range = torch.tensor(self.pc_range).to(x)
        
        prev_reference = prev_reference[:,0,:,:]
        # if self.training is True:
        #     num_curr_queries = self.num_query
        # else:
        #     num_curr_queries = self.num_query - self.num_prev_queries
        num_initial_queries = self.num_query - self.num_prev_queries

        img_metas_list = list()
        img_metas_list.append(img_metas)
        for i in range(1, self.num_frames):
            img_metas_batch = list()
            for j in range(queries[0].shape[0]):
                img_metas_batch.append(img_metas[j]['prev_img_metas'][i - 1])
            img_metas_list.append(img_metas_batch)

        bs = len(x)

        with torch.no_grad():
            
            # temporal_queries_cls = self.forward_temporal_fusion(queries, pred_results, img_metas_list)
            # temp = torch.stack([sublist[-1] for sublist in temporal_queries_cls], dim=1) # [2, 6, 256, 900]
            # temp = rearrange(temp, 'bs layers Qdim Nq -> layers bs Nq Qdim')
            queries = rearrange(queries[0], 'bs Qdim Nq layers -> layers bs Nq Qdim')
            queries_ret_dicts = self.get_ret_dicts(queries, prev_reference, mask_dict=None)
            pred_dicts, indices = self.get_bboxes_as_tensor(self.temporal_bbox_coder, [queries_ret_dicts], img_metas, return_indices=True)
            K = len(indices[0])
            stacked_indices = torch.stack(indices)
            batch_indices = torch.arange(bs, device=x.device).unsqueeze(1).expand(bs, K)
            
            scores = pred_results['scores'][0][batch_indices, stacked_indices]
            use_queries = queries[-1][batch_indices, stacked_indices]

            qtnet_bboxes = torch.stack(pred_dicts['bboxes'])
            # qtnet_bbox_poses_normed = [self.normalize_pos(boxes[:, :3], pc_range) for boxes in qtnet_bboxes_list]
            # qtnet_bbox_poses = self.normalize_pos(qtnet_bboxes[..., :3], pc_range)
            
        x = self.shared_conv(x)
        reference_points = self.reference_points.weight.clone()
        reference_points, attn_mask, mask_dict = self.prepare_for_dn(x.shape[0], reference_points, num_initial_queries, img_metas, apply_dn=self.training and self.enable_dn_training)
    
        # qtnet_bbox_voxel_pos = self.get_voxel_indices(qtnet_bboxes[..., :3], pc_range)
        # sp_x = self.apply_guidance_to_bev_feature_sparse(x, use_queries, qtnet_bboxes, scores, pc_range)
        x, total_thresh = self.apply_guidance_to_bev_feature_dense(x, use_queries, qtnet_bboxes, scores, pc_range)
        # data = mmcv.load("query_gt_counts.pkl")
        # data['queries'].extend(total_thresh)
        # mmcv.dump(data, "query_gt_counts.pkl")
        
        # r_inds, c_inds = qtnet_bbox_voxel_pos[..., 0], qtnet_bbox_voxel_pos[..., 1]
        # thresh_batch_indices, thesh_query_indices = torch.where(scores >= self.guidance_score_thresh)
        # x[batch_indices, :, r_inds, c_inds][thresh_batch_indices, thesh_query_indices] += use_queries[thresh_batch_indices, thesh_query_indices]
        
        # updated_queries = self.replace_nearest_queries(reference_points, qtnet_bbox_poses, scores)
        
        # updated_reference_points = updated_queries.clone()#torch.cat([reference_points, qtnet_bbox_poses], dim=1)
        updated_reference_points = reference_points

        mask = x.new_zeros(x.shape[0], x.shape[2], x.shape[3])
        
        rv_pos_embeds = self._rv_pe(x_img, img_metas)
        bev_pos_embeds = self.bev_embedding(pos2embed(self.coords_bev.to(x.device), num_pos_feats=self.hidden_dim))

        bev_query_embeds, rv_query_embeds = self.query_embed(updated_reference_points, img_metas)
        query_embeds = bev_query_embeds + rv_query_embeds
        
        final_reference_points = updated_reference_points.clone()
    
        total_queries = final_reference_points.shape[1]
        
        if attn_mask is not None:
            expanded_query_dim = reference_points.shape[1]
            final_attn_mask = torch.ones((total_queries, total_queries)).to(reference_points.device) < 0
            final_attn_mask[:expanded_query_dim, :expanded_query_dim] = attn_mask
        else:
            final_attn_mask = None
                    
        outs_dec, _ = self.transformer(
                            x, x_img, query_embeds,
                            bev_pos_embeds, rv_pos_embeds,
                            attn_masks=final_attn_mask)
        
        outs_dec = torch.nan_to_num(outs_dec)            
        final_reference = inverse_sigmoid(final_reference_points)
        
        ret_dicts = self.get_ret_dicts(outs_dec, final_reference, mask_dict)
        
        return ret_dicts, outs_dec, final_reference
    
    
    def forward(self, pts_feats, img_feats, img_metas, reference, queries, pred_results):
        """
            list([bs, c, h, w])
        """
        for module in self.freeze_modules:
            module = getattr(self, module)
            module.eval()
            
        img_metas = [img_metas for _ in range(len(pts_feats))]
        return multi_apply(self.forward_single, pts_feats, img_feats, img_metas, reference, queries, pred_results)
    
    
    def get_ret_dicts(self, outs_dec, reference, mask_dict):
        
        ret_dicts = []
        flag = 0
        
        for task_id, task in enumerate(self.task_heads, 0):
            outs = task(outs_dec)
            center = (outs['center'] + reference[None, :, :, :2]).sigmoid()
            height = (outs['height'] + reference[None, :, :, 2:3]).sigmoid()
            _center, _height = center.new_zeros(center.shape), height.new_zeros(height.shape)
            _center[..., 0:1] = center[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0]
            _center[..., 1:2] = center[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1]
            _height[..., 0:1] = height[..., 0:1] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2]
            outs['center'] = _center
            outs['height'] = _height
            
            if mask_dict and mask_dict['pad_size'] > 0:
                task_mask_dict = copy.deepcopy(mask_dict)
                class_name = self.class_names[task_id]

                known_lbs_bboxes_label =  task_mask_dict['known_lbs_bboxes'][0]
                known_labels_raw = task_mask_dict['known_labels_raw']
                new_lbs_bboxes_label = known_lbs_bboxes_label.new_zeros(known_lbs_bboxes_label.shape)
                new_lbs_bboxes_label[:] = len(class_name)
                new_labels_raw = known_labels_raw.new_zeros(known_labels_raw.shape)
                new_labels_raw[:] = len(class_name)
                task_masks = [
                    torch.where(known_lbs_bboxes_label == class_name.index(i) + flag)
                    for i in class_name
                ]
                task_masks_raw = [
                    torch.where(known_labels_raw == class_name.index(i) + flag)
                    for i in class_name
                ]
                for cname, task_mask, task_mask_raw in zip(class_name, task_masks, task_masks_raw):
                    new_lbs_bboxes_label[task_mask] = class_name.index(cname)
                    new_labels_raw[task_mask_raw] = class_name.index(cname)
                task_mask_dict['known_lbs_bboxes'] = (new_lbs_bboxes_label, task_mask_dict['known_lbs_bboxes'][1])
                task_mask_dict['known_labels_raw'] = new_labels_raw
                flag += len(class_name)
                
                for key in list(outs.keys()):
                    outs['dn_' + key] = outs[key][:, :, :mask_dict['pad_size'], :]
                    outs[key] = outs[key][:, :, mask_dict['pad_size']:, :]
                outs['dn_mask_dict'] = task_mask_dict
            
            ret_dicts.append(outs)

        return ret_dicts
        
    def get_temporal_ret_dicts(self, outs_dec, reference_points, mask_dict):
        
        # outs_dec -? Ts, layers, bs, Nq, Qdim
        
        flag = 0
        
        reference = inverse_sigmoid(reference_points.clone())
        total_frames, _, bs, _, _ = outs_dec.shape
        
        total_tasks = len(self.qtnet_task_heads)
        ret_dicts = [[[] for _ in range(total_tasks)] for _ in range(total_frames)]
        
        for task_id, task in enumerate(self.qtnet_task_heads, 0):
            out_dict = {}
         
            for frame_idx in range(total_frames):
                
                outs = task(outs_dec[frame_idx])
                
                center = (outs['center'] + reference[None, :, :, :2]).sigmoid()
                height = (outs['height'] + reference[None, :, :, 2:3]).sigmoid()
                
                _center, _height = center.new_zeros(center.shape), height.new_zeros(height.shape)
                _center[..., 0:1] = center[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0]
                _center[..., 1:2] = center[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1]
                _height[..., 0:1] = height[..., 0:1] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2]
                
                out_dict['center'] = _center
                out_dict['height'] = _height
                out_dict['dim'] = outs['dim']
                out_dict['rot'] = outs['rot']
                out_dict['vel'] = outs['vel']
                out_dict['cls_logits'] = outs['cls_logits']
                
                if mask_dict and mask_dict['pad_size'] > 0:
                    task_mask_dict = copy.deepcopy(mask_dict)
                    class_name = self.class_names[task_id]

                    known_lbs_bboxes_label =  task_mask_dict['known_lbs_bboxes'][0]
                    known_labels_raw = task_mask_dict['known_labels_raw']
                    new_lbs_bboxes_label = known_lbs_bboxes_label.new_zeros(known_lbs_bboxes_label.shape)
                    new_lbs_bboxes_label[:] = len(class_name)
                    new_labels_raw = known_labels_raw.new_zeros(known_labels_raw.shape)
                    new_labels_raw[:] = len(class_name)
                    task_masks = [
                        torch.where(known_lbs_bboxes_label == class_name.index(i) + flag)
                        for i in class_name
                    ]
                    task_masks_raw = [
                        torch.where(known_labels_raw == class_name.index(i) + flag)
                        for i in class_name
                    ]
                    for cname, task_mask, task_mask_raw in zip(class_name, task_masks, task_masks_raw):
                        new_lbs_bboxes_label[task_mask] = class_name.index(cname)
                        new_labels_raw[task_mask_raw] = class_name.index(cname)
                    task_mask_dict['known_lbs_bboxes'] = (new_lbs_bboxes_label, task_mask_dict['known_lbs_bboxes'][1])
                    task_mask_dict['known_labels_raw'] = new_labels_raw
                    flag += len(class_name)
                    
                    for key in list(outs.keys()):
                        out_dict['dn_' + key] = outs[key][:, :, :mask_dict['pad_size'], :]
                        out_dict[key] = outs[key][:, :, mask_dict['pad_size']:, :]
                    out_dict['dn_mask_dict'] = task_mask_dict
                
                ret_dicts[frame_idx][task_id] = [out_dict]

        return ret_dicts
    
    def _get_targets_single(self, gt_bboxes_3d, gt_labels_3d, pred_bboxes, pred_logits):
        """"Compute regression and classification targets for one image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            
            gt_bboxes_3d (Tensor):  LiDARInstance3DBoxes(num_gts, 9)
            gt_labels_3d (Tensor): Ground truth class indices (num_gts, )
            pred_bboxes (list[Tensor]): num_tasks x (num_query, 10)
            pred_logits (list[Tensor]): num_tasks x (num_query, task_classes)
        Returns:
            tuple[Tensor]: a tuple containing the following.
                - labels_tasks (list[Tensor]): num_tasks x (num_query, ).
                - label_weights_tasks (list[Tensor]): num_tasks x (num_query, ).
                - bbox_targets_tasks (list[Tensor]): num_tasks x (num_query, 9).
                - bbox_weights_tasks (list[Tensor]): num_tasks x (num_query, 10).
                - pos_inds (list[Tensor]): num_tasks x Sampled positive indices.
                - neg_inds (Tensor): num_tasks x Sampled negative indices.
        """
        device = gt_labels_3d.device
        gt_bboxes_3d = torch.cat(
            (gt_bboxes_3d.gravity_center, gt_bboxes_3d.tensor[:, 3:]), dim=1
        ).to(device)
        
        task_masks = []
        flag = 0
        for class_name in self.class_names:
            task_masks.append([
                torch.where(gt_labels_3d == class_name.index(i) + flag)
                for i in class_name
            ])
            flag += len(class_name)
        
        task_boxes = []
        task_classes = []
        flag2 = 0
        for idx, mask in enumerate(task_masks):
            task_box = []
            task_class = []
            for m in mask:
                task_box.append(gt_bboxes_3d[m])
                task_class.append(gt_labels_3d[m] - flag2)
            task_boxes.append(torch.cat(task_box, dim=0).to(device))
            task_classes.append(torch.cat(task_class).long().to(device))
            flag2 += len(mask)
        
        def task_assign(bbox_pred, logits_pred, gt_bboxes, gt_labels, num_classes):
            num_bboxes = bbox_pred.shape[0]
            assign_results = self.assigner.assign(bbox_pred, logits_pred, gt_bboxes, gt_labels)
            sampling_result = self.sampler.sample(assign_results, bbox_pred, gt_bboxes)
            pos_inds, neg_inds = sampling_result.pos_inds, sampling_result.neg_inds
            # label targets
            labels = gt_bboxes.new_full((num_bboxes, ),
                                    num_classes,
                                    dtype=torch.long)
            labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
            label_weights = gt_bboxes.new_ones(num_bboxes)
            # bbox_targets
            code_size = gt_bboxes.shape[1]
            bbox_targets = torch.zeros_like(bbox_pred)[..., :code_size]
            bbox_weights = torch.zeros_like(bbox_pred)
            bbox_weights[pos_inds] = 1.0
            
            if len(sampling_result.pos_gt_bboxes) > 0:
                bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
            return labels, label_weights, bbox_targets, bbox_weights, pos_inds, neg_inds

        labels_tasks, labels_weights_tasks, bbox_targets_tasks, bbox_weights_tasks, pos_inds_tasks, neg_inds_tasks\
             = multi_apply(task_assign, pred_bboxes, pred_logits, task_boxes, task_classes, self.num_classes)
        
        return labels_tasks, labels_weights_tasks, bbox_targets_tasks, bbox_weights_tasks, pos_inds_tasks, neg_inds_tasks
            
    def get_targets(self, gt_bboxes_3d, gt_labels_3d, preds_bboxes, preds_logits):
        """"Compute regression and classification targets for a batch image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            gt_bboxes_3d (list[LiDARInstance3DBoxes]): batch_size * (num_gts, 9)
            gt_labels_3d (list[Tensor]): Ground truth class indices. batch_size * (num_gts, )
            pred_bboxes (list[list[Tensor]]): batch_size x num_task x [num_query, 10].
            pred_logits (list[list[Tensor]]): batch_size x num_task x [num_query, task_classes]
        Returns:
            tuple: a tuple containing the following targets.
                - task_labels_list (list(list[Tensor])): num_tasks x batch_size x (num_query, ).
                - task_labels_weight_list (list[Tensor]): num_tasks x batch_size x (num_query, )
                - task_bbox_targets_list (list[Tensor]): num_tasks x batch_size x (num_query, 9)
                - task_bbox_weights_list (list[Tensor]): num_tasks x batch_size x (num_query, 10)
                - num_total_pos_tasks (list[int]): num_tasks x Number of positive samples
                - num_total_neg_tasks (list[int]): num_tasks x Number of negative samples.
        """
        (labels_list, labels_weight_list, bbox_targets_list,
         bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
            self._get_targets_single, gt_bboxes_3d, gt_labels_3d, preds_bboxes, preds_logits
        )
        task_num = len(labels_list[0])
        num_total_pos_tasks, num_total_neg_tasks = [], []
        task_labels_list, task_labels_weight_list, task_bbox_targets_list, \
            task_bbox_weights_list = [], [], [], []

        for task_id in range(task_num):
            num_total_pos_task = sum((inds[task_id].numel() for inds in pos_inds_list))
            num_total_neg_task = sum((inds[task_id].numel() for inds in neg_inds_list))
            num_total_pos_tasks.append(num_total_pos_task)
            num_total_neg_tasks.append(num_total_neg_task)
            task_labels_list.append([labels_list[batch_idx][task_id] for batch_idx in range(len(gt_bboxes_3d))])
            task_labels_weight_list.append([labels_weight_list[batch_idx][task_id] for batch_idx in range(len(gt_bboxes_3d))])
            task_bbox_targets_list.append([bbox_targets_list[batch_idx][task_id] for batch_idx in range(len(gt_bboxes_3d))])
            task_bbox_weights_list.append([bbox_weights_list[batch_idx][task_id] for batch_idx in range(len(gt_bboxes_3d))])
        
        return (task_labels_list, task_labels_weight_list, task_bbox_targets_list,
                task_bbox_weights_list, num_total_pos_tasks, num_total_neg_tasks)
        
    def _loss_single_task(self,
                          pred_bboxes,
                          pred_logits,
                          labels_list,
                          labels_weights_list,
                          bbox_targets_list,
                          bbox_weights_list,
                          num_total_pos,
                          num_total_neg):
        """"Compute loss for single task.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            pred_bboxes (Tensor): (batch_size, num_query, 10)
            pred_logits (Tensor): (batch_size, num_query, task_classes)
            labels_list (list[Tensor]): batch_size x (num_query, )
            labels_weights_list (list[Tensor]): batch_size x (num_query, )
            bbox_targets_list(list[Tensor]): batch_size x (num_query, 9)
            bbox_weights_list(list[Tensor]): batch_size x (num_query, 10)
            num_total_pos: int
            num_total_neg: int
        Returns:
            loss_cls
            loss_bbox 
        """
        labels = torch.cat(labels_list, dim=0)
        labels_weights = torch.cat(labels_weights_list, dim=0)
        bbox_targets = torch.cat(bbox_targets_list, dim=0)
        bbox_weights = torch.cat(bbox_weights_list, dim=0)
        
        pred_bboxes_flatten = pred_bboxes.flatten(0, 1)
        pred_logits_flatten = pred_logits.flatten(0, 1)
        
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * 0.1
        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            pred_logits_flatten, labels, labels_weights, avg_factor=cls_avg_factor
        )

        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * bbox_weights.new_tensor(self.train_cfg.code_weights)[None, :]

        loss_bbox = self.loss_bbox(
            pred_bboxes_flatten[isnotnan, :10],
            normalized_bbox_targets[isnotnan, :10],
            bbox_weights[isnotnan, :10],
            avg_factor=num_total_pos
        )

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox) 
        return loss_cls, loss_bbox

    def loss_single(self,
                    pred_bboxes,
                    pred_logits,
                    gt_bboxes_3d,
                    gt_labels_3d):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            pred_bboxes (list[Tensor]): num_tasks x [bs, num_query, 10].
            pred_logits (list(Tensor]): num_tasks x [bs, num_query, task_classes]
            gt_bboxes_3d (list[LiDARInstance3DBoxes]): batch_size * (num_gts, 9)
            gt_labels_list (list[Tensor]): Ground truth class indices. batch_size * (num_gts, )
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        batch_size = pred_bboxes[0].shape[0]
        pred_bboxes_list, pred_logits_list = [], []
        for idx in range(batch_size):
            pred_bboxes_list.append([task_pred_bbox[idx] for task_pred_bbox in pred_bboxes])
            pred_logits_list.append([task_pred_logits[idx] for task_pred_logits in pred_logits])
        cls_reg_targets = self.get_targets(
            gt_bboxes_3d, gt_labels_3d, pred_bboxes_list, pred_logits_list
        )
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        loss_cls_tasks, loss_bbox_tasks = multi_apply(
            self._loss_single_task, 
            pred_bboxes,
            pred_logits,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            num_total_pos,
            num_total_neg
        )

        return sum(loss_cls_tasks), sum(loss_bbox_tasks)
    
    def _dn_loss_single_task(self,
                             pred_bboxes,
                             pred_logits,
                             mask_dict):
        known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
        map_known_indice = mask_dict['map_known_indice'].long()
        known_indice = mask_dict['known_indice'].long()
        batch_idx = mask_dict['batch_idx'].long()
        bid = batch_idx[known_indice]
        known_labels_raw = mask_dict['known_labels_raw']
        
        pred_logits = pred_logits[(bid, map_known_indice)]
        pred_bboxes = pred_bboxes[(bid, map_known_indice)]
        num_tgt = known_indice.numel()

        # filter task bbox
        task_mask = known_labels_raw != pred_logits.shape[-1]
        task_mask_sum = task_mask.sum()
        
        if task_mask_sum > 0:
            # pred_logits = pred_logits[task_mask]
            # known_labels = known_labels[task_mask]
            pred_bboxes = pred_bboxes[task_mask]
            known_bboxs = known_bboxs[task_mask]

        # classification loss
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_tgt * 3.14159 / 6 * self.split * self.split  * self.split
        
        label_weights = torch.ones_like(known_labels)
        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            pred_logits, known_labels.long(), label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_tgt = loss_cls.new_tensor([num_tgt])
        num_tgt = torch.clamp(reduce_mean(num_tgt), min=1).item()

        # regression L1 loss
        normalized_bbox_targets = normalize_bbox(known_bboxs, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = torch.ones_like(pred_bboxes)
        bbox_weights = bbox_weights * bbox_weights.new_tensor(self.train_cfg.code_weights)[None, :]
        # bbox_weights[:, 6:8] = 0
        loss_bbox = self.loss_bbox(
                pred_bboxes[isnotnan, :10], normalized_bbox_targets[isnotnan, :10], bbox_weights[isnotnan, :10], avg_factor=num_tgt)
 
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)

        if task_mask_sum == 0:
            # loss_cls = loss_cls * 0.0
            loss_bbox = loss_bbox * 0.0

        return self.dn_weight * loss_cls, self.dn_weight * loss_bbox

    def dn_loss_single(self,
                       pred_bboxes,
                       pred_logits,
                       dn_mask_dict):
        loss_cls_tasks, loss_bbox_tasks = multi_apply(
            self._dn_loss_single_task, pred_bboxes, pred_logits, dn_mask_dict
        )
        return sum(loss_cls_tasks), sum(loss_bbox_tasks)
        
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self, gt_bboxes_3d, gt_labels_3d, preds_dicts, **kwargs):
        """"Loss function.
        Args:
            gt_bboxes_3d (list[LiDARInstance3DBoxes]): batch_size * (num_gts, 9)
            gt_labels_3d (list[Tensor]): Ground truth class indices. batch_size * (num_gts, )
            preds_dicts(tuple[list[dict]]): nb_tasks x num_lvl
                center: (num_dec, batch_size, num_query, 2)
                height: (num_dec, batch_size, num_query, 1)
                dim: (num_dec, batch_size, num_query, 3)
                rot: (num_dec, batch_size, num_query, 2)
                vel: (num_dec, batch_size, num_query, 2)
                cls_logits: (num_dec, batch_size, num_query, task_classes)
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        num_decoder = preds_dicts[0][0]['center'].shape[0]
        all_pred_bboxes, all_pred_logits = collections.defaultdict(list), collections.defaultdict(list)

        for task_id, preds_dict in enumerate(preds_dicts, 0):
            for dec_id in range(num_decoder):
                pred_bbox = torch.cat(
                    (preds_dict[0]['center'][dec_id], preds_dict[0]['height'][dec_id],
                    preds_dict[0]['dim'][dec_id], preds_dict[0]['rot'][dec_id],
                    preds_dict[0]['vel'][dec_id]),
                    dim=-1
                )
                all_pred_bboxes[dec_id].append(pred_bbox)
                all_pred_logits[dec_id].append(preds_dict[0]['cls_logits'][dec_id])
        all_pred_bboxes = [all_pred_bboxes[idx] for idx in range(num_decoder)]
        all_pred_logits = [all_pred_logits[idx] for idx in range(num_decoder)]

        loss_cls, loss_bbox = multi_apply(
            self.loss_single, all_pred_bboxes, all_pred_logits,
            [gt_bboxes_3d for _ in range(num_decoder)],
            [gt_labels_3d for _ in range(num_decoder)], 
        )

        loss_dict = dict()
        loss_dict['loss_cls'] = loss_cls[-1]
        loss_dict['loss_bbox'] = loss_bbox[-1]

        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i in zip(loss_cls[:-1],
                                           loss_bbox[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            num_dec_layer += 1
        
        if self.enable_dn_training:
    
            dn_pred_bboxes, dn_pred_logits = collections.defaultdict(list), collections.defaultdict(list)
            dn_mask_dicts = collections.defaultdict(list)
            for task_id, preds_dict in enumerate(preds_dicts, 0):
                for dec_id in range(num_decoder):
                    pred_bbox = torch.cat(
                        (preds_dict[0]['dn_center'][dec_id], preds_dict[0]['dn_height'][dec_id],
                        preds_dict[0]['dn_dim'][dec_id], preds_dict[0]['dn_rot'][dec_id],
                        preds_dict[0]['dn_vel'][dec_id]),
                        dim=-1
                    )
                    dn_pred_bboxes[dec_id].append(pred_bbox)
                    dn_pred_logits[dec_id].append(preds_dict[0]['dn_cls_logits'][dec_id])
                    dn_mask_dicts[dec_id].append(preds_dict[0]['dn_mask_dict'])
            dn_pred_bboxes = [dn_pred_bboxes[idx] for idx in range(num_decoder)]
            dn_pred_logits = [dn_pred_logits[idx] for idx in range(num_decoder)]
            dn_mask_dicts = [dn_mask_dicts[idx] for idx in range(num_decoder)]
            dn_loss_cls, dn_loss_bbox = multi_apply(
                self.dn_loss_single, dn_pred_bboxes, dn_pred_logits, dn_mask_dicts
            )

            loss_dict['dn_loss_cls'] = dn_loss_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_loss_bbox[-1]
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i in zip(dn_loss_cls[:-1],
                                               dn_loss_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                num_dec_layer += 1

        return loss_dict

    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, img=None, rescale=False):
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)
        
        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            scores = preds['scores']
            labels = preds['labels']
            ret_list.append([bboxes, scores, labels])
        return ret_list
    
    
    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes_as_tensor(self, bbox_coder, preds_dicts, img_metas, img=None, rescale=False, return_indices=False):
        
        if return_indices is True:
            preds_dicts, indices = bbox_coder.decode(preds_dicts, return_indices=return_indices)
        else:
            preds_dicts = bbox_coder.decode(preds_dicts, return_indices=return_indices)
            
        num_samples = len(preds_dicts) # batch_size
        
        ret_dict = {
            'bboxes': [],
            'scores': [],
            'labels': []
        }
        
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            ret_dict['bboxes'].append(bboxes)
            ret_dict['scores'].append(preds['scores'])
            ret_dict['labels'].append(preds['scores'])
            
        if return_indices is True:
            return ret_dict, indices
        
        return ret_dict




