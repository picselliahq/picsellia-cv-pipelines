"""YOLOX head with an angle branch, ported from YOLOX-OBB
(``yolox/models/yolo_head_obb_kld.py``) onto the YOLOX vendored in this
pipeline (``YOLOX/yolox/models/yolo_head.py``).

Changes from the axis-aligned head, as in YOLOX-OBB:

- a 1x1 conv per level predicts the angle, decoded as
  ``(sigmoid(t) - 0.5) * 180`` degrees, in ``[-90, 90)``;
- outputs are ``[cx, cy, w, h, angle, obj, cls...]`` (``6 + num_classes``);
- labels are ``[cls, cx, cy, w, h, angle]``;
- the IoU loss and the IoU cost of SimOTA are replaced by the KLD loss
  (``obb/kld.py``), and ``1 - loss`` stands for the IoU in the dynamic-k
  estimation and the classification target.

Not ported: the L1 loss (``use_l1``) and the CPU fallback on CUDA OOM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from obb.kld import kld_loss
from YOLOX.yolox.models.yolo_head import YOLOXHead
from YOLOX.yolox.utils import meshgrid

ANGLE_RANGE = 180.0
REG_WEIGHT = 5.0


def decode_angle(raw: torch.Tensor) -> torch.Tensor:
    return (raw.sigmoid() - 0.5) * ANGLE_RANGE


class YOLOXHeadOBB(YOLOXHead):
    def __init__(self, num_classes, width=1.0, in_channels=(256, 512, 1024), **kw):
        super().__init__(num_classes, width=width, in_channels=list(in_channels), **kw)
        self.angle_preds = nn.ModuleList(
            nn.Conv2d(int(256 * width), 1, kernel_size=1, stride=1, padding=0)
            for _ in in_channels
        )

    def initialize_biases(self, prior_prob):
        super().initialize_biases(prior_prob)
        # Start every box unrotated (YOLOX-OBB used the class prior here,
        # i.e. an initial angle of about -88°).
        for conv in self.angle_preds:
            nn.init.zeros_(conv.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, xin, labels=None, imgs=None):
        outputs, x_shifts, y_shifts, expanded_strides = [], [], [], []

        for k, (cls_conv, reg_conv, stride, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin, strict=True)
        ):
            x = self.stems[k](x)
            cls_output = self.cls_preds[k](cls_conv(x))
            reg_feat = reg_conv(x)
            reg_output = self.reg_preds[k](reg_feat)
            angle_output = self.angle_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            if self.training:
                output = torch.cat(
                    [reg_output, angle_output, obj_output, cls_output], 1
                )
                output, grid = self.get_output_and_grid(output, k, stride, xin[0])
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(
                    torch.full((1, grid.shape[1]), stride).type_as(xin[0])
                )
            else:
                output = torch.cat(
                    [
                        reg_output,
                        decode_angle(angle_output),
                        obj_output.sigmoid(),
                        cls_output.sigmoid(),
                    ],
                    1,
                )
            outputs.append(output)

        if self.training:
            return self.get_losses(
                x_shifts,
                y_shifts,
                expanded_strides,
                labels,
                torch.cat(outputs, 1),
            )
        self.hw = [x.shape[-2:] for x in outputs]
        outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(
            0, 2, 1
        )
        if self.decode_in_inference:
            return self.decode_outputs(outputs, xin[0])
        return outputs

    def get_output_and_grid(self, output, k, stride, ref):  # type: ignore[override]
        grid = self.grids[k]
        batch_size = output.shape[0]
        n_ch = 6 + self.num_classes
        hsize, wsize = output.shape[-2:]
        if grid.shape[2:4] != output.shape[2:4] or grid.device != ref.device:
            yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
            grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2)
            grid = grid.to(dtype=ref.dtype, device=ref.device)
            self.grids[k] = grid

        output = output.view(batch_size, 1, n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, hsize * wsize, -1)
        grid = grid.view(1, -1, 2)
        output = torch.cat(
            [
                (output[..., :2] + grid) * stride,
                torch.exp(output[..., 2:4]) * stride,
                decode_angle(output[..., 4:5]),
                output[..., 5:],
            ],
            dim=-1,
        )
        return output, grid

    def decode_outputs(self, outputs, ref):  # type: ignore[override]
        """As YOLOXHead's, with grids built on ``ref``'s dtype and device (the
        string tensor types it uses do not exist on MPS). The angle (already
        in degrees), obj and cls channels pass through."""
        grids, strides = [], []
        for (hsize, wsize), stride in zip(self.hw, self.strides, strict=True):
            yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
            grid = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(grid)
            strides.append(torch.full((*grid.shape[:2], 1), stride))
        grids = torch.cat(grids, dim=1).to(dtype=ref.dtype, device=ref.device)
        strides = torch.cat(strides, dim=1).to(dtype=ref.dtype, device=ref.device)
        return torch.cat(
            [
                (outputs[..., 0:2] + grids) * strides,
                torch.exp(outputs[..., 2:4]) * strides,
                outputs[..., 4:],
            ],
            dim=-1,
        )

    # ------------------------------------------------------------------
    # Losses
    # ------------------------------------------------------------------

    def get_losses(self, x_shifts, y_shifts, expanded_strides, labels, outputs):
        box_preds = outputs[:, :, :5]  # [batch, n_anchors, 5]
        obj_preds = outputs[:, :, 5:6]
        cls_preds = outputs[:, :, 6:]

        nlabel = (labels[:, :, 1:5].sum(dim=2) > 0).sum(dim=1)
        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)
        y_shifts = torch.cat(y_shifts, 1)
        expanded_strides = torch.cat(expanded_strides, 1)

        cls_targets, box_targets, obj_targets, fg_masks = [], [], [], []
        num_fg, num_gts = 0.0, 0.0

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel[batch_idx])
            num_gts += num_gt
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                box_target = outputs.new_zeros((0, 5))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_boxes = labels[batch_idx, :num_gt, 1:6]
                gt_classes = labels[batch_idx, :num_gt, 0]
                (
                    gt_matched_classes,
                    fg_mask,
                    pred_ious_this_matching,
                    matched_gt_inds,
                    num_fg_img,
                ) = self.get_assignments(
                    batch_idx,
                    num_gt,
                    gt_boxes,
                    gt_classes,
                    box_preds[batch_idx],
                    expanded_strides,
                    x_shifts,
                    y_shifts,
                    cls_preds,
                    obj_preds,
                )
                num_fg += num_fg_img
                cls_target = F.one_hot(
                    gt_matched_classes.to(torch.int64), self.num_classes
                ) * pred_ious_this_matching.unsqueeze(-1)
                obj_target = fg_mask.unsqueeze(-1)
                box_target = gt_boxes[matched_gt_inds]

            cls_targets.append(cls_target)
            box_targets.append(box_target)
            obj_targets.append(obj_target.to(outputs.dtype))
            fg_masks.append(fg_mask)

        cls_targets = torch.cat(cls_targets, 0)
        box_targets = torch.cat(box_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)

        num_fg = max(num_fg, 1)
        loss_box = kld_loss(box_preds.view(-1, 5)[fg_masks], box_targets).sum() / num_fg
        loss_obj = (
            self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets).sum() / num_fg
        )
        loss_cls = (
            self.bcewithlog_loss(
                cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets
            ).sum()
            / num_fg
        )
        loss = REG_WEIGHT * loss_box + loss_obj + loss_cls
        return {
            "total_loss": loss,
            "kld_loss": REG_WEIGHT * loss_box,
            "conf_loss": loss_obj,
            "cls_loss": loss_cls,
            "num_fg": num_fg / max(num_gts, 1),
        }

    @torch.no_grad()
    def get_assignments(  # type: ignore[override]
        self,
        batch_idx,
        num_gt,
        gt_boxes,
        gt_classes,
        box_preds,
        expanded_strides,
        x_shifts,
        y_shifts,
        cls_preds,
        obj_preds,
    ):
        # Candidate anchors: centre within 1.5 strides of a box centre (the
        # constraint only uses the centres, so it holds for rotated boxes).
        fg_mask, geometry_relation = self.get_geometry_constraint(
            gt_boxes, expanded_strides, x_shifts, y_shifts
        )
        box_preds = box_preds[fg_mask]
        cls_preds_ = cls_preds[batch_idx][fg_mask]
        obj_preds_ = obj_preds[batch_idx][fg_mask]
        num_in_boxes_anchor = box_preds.shape[0]

        pair_wise_loss = kld_loss(box_preds.unsqueeze(0), gt_boxes.unsqueeze(1))
        pair_wise_ious = 1.0 - pair_wise_loss  # [num_gt, num_in_boxes_anchor]

        gt_cls_per_image = F.one_hot(gt_classes.to(torch.int64), self.num_classes)
        with torch.amp.autocast("cuda", enabled=False):
            cls_preds_ = (
                cls_preds_.float().sigmoid_() * obj_preds_.float().sigmoid_()
            ).sqrt()
            pair_wise_cls_loss = F.binary_cross_entropy(
                cls_preds_.unsqueeze(0).repeat(num_gt, 1, 1),
                gt_cls_per_image.float().unsqueeze(1).repeat(1, num_in_boxes_anchor, 1),
                reduction="none",
            ).sum(-1)

        cost = pair_wise_cls_loss + 3.0 * pair_wise_loss + 1e6 * (~geometry_relation)
        (
            num_fg,
            gt_matched_classes,
            pred_ious_this_matching,
            matched_gt_inds,
        ) = self.simota_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask)
        return (
            gt_matched_classes,
            fg_mask,
            pred_ious_this_matching.to(cls_preds.dtype),
            matched_gt_inds,
            num_fg,
        )
