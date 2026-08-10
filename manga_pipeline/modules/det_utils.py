# -*- coding: utf-8 -*-
"""ComicTextDetector (CTD) ONNX 推理与后处理的独立实现。

自包含复刻 BallonsTranslator ``modules/textdetector/`` 的核心检测逻辑
（DBNet 文本分割 + 文本框四边形提取），去除 torch 依赖，仅用
numpy / opencv / onnxruntime / pyclipper，CPU 可运行。

流程：letterbox 预处理 -> onnx 推理(blk/seg/det) -> DBNet 后处理
      -> 提取文本行四边形 -> 映射回原图坐标。
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------
# 预处理
# ---------------------------------------------------------------

def letterbox(im: np.ndarray, new_shape=(1024, 1024), color=(0, 0, 0),
              auto: bool = False, stride: int = 64):
    """Resize 并 padding 到目标尺寸（保持宽高比）。"""
    shape = im.shape[:2]
    if not isinstance(new_shape, tuple):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dh, dw = int(dh), int(dw)
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, 0, dh, 0, dw, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess_img(img_bgr: np.ndarray, detect_size: int = 1024):
    """BGR 图 -> 模型输入 [1,3,H,W] float32（RGB，/255）。"""
    img_in, ratio, (dw, dh) = letterbox(
        img_bgr, new_shape=(detect_size, detect_size), auto=False, stride=64)
    img_in = img_in.transpose((2, 0, 1))[::-1]  # HWC->CHW, BGR->RGB
    img_in = np.ascontiguousarray(img_in).astype(np.float32) / 255
    img_in = img_in[None, ...]
    return img_in, ratio, (dw, dh)


# ---------------------------------------------------------------
# DBNet 后处理（SegDetectorRepresenter 的 boxes_from_bitmap 精简版）
# ---------------------------------------------------------------

def _box_score_fast(bitmap: np.ndarray, _box) -> float:
    """计算某轮廓区域在概率图上的平均置信度。"""
    h, w = bitmap.shape[:2]
    box = _box.copy()
    xmin = np.clip(int(np.floor(box[:, 0].min())), 0, w - 1)
    xmax = np.clip(int(np.ceil(box[:, 0].max())), 0, w - 1)
    ymin = np.clip(int(np.floor(box[:, 1].min())), 0, h - 1)
    ymax = np.clip(int(np.ceil(box[:, 1].max())), 0, h - 1)
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] = box[:, 0] - xmin
    box[:, 1] = box[:, 1] - ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return float(cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def _unclip(box: np.ndarray, unclip_ratio: float = 1.5) -> np.ndarray:
    """用 pyclipper 对四边形做外扩。"""
    import pyclipper
    try:
        from shapely.geometry import Polygon
        poly = Polygon(box)
        distance = poly.area * unclip_ratio / poly.length
    except Exception:  # noqa: BLE001
        # shapely 不可用时退化为固定外扩
        distance = unclip_ratio * 3.0
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = np.array(offset.Execute(distance))
    return expanded


def _get_mini_boxes(contour):
    """把轮廓转成 4 角点（最小外接矩形的有序四点）+ 短边长度。"""
    bounding_box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
    index_1, index_2, index_3, index_4 = 0, 1, 2, 3
    if points[1][1] > points[0][1]:
        index_1, index_4 = 0, 1
    else:
        index_1, index_4 = 1, 0
    if points[3][1] > points[2][1]:
        index_2, index_3 = 2, 3
    else:
        index_2, index_3 = 3, 2
    box = [points[index_1], points[index_2], points[index_3], points[index_4]]
    return box, min(bounding_box[1])


def boxes_from_bitmap(pred: np.ndarray, dest_width: int, dest_height: int,
                      thresh: float = 0.3, box_thresh: float = 0.6,
                      max_candidates: int = 1000,
                      unclip_ratio: float = 1.5):
    """从 DBNet 概率图提取文本行四边形框。

    Args:
        pred: 文本概率图 (H, W)（0~1）。
        dest_width / dest_height: 目标（原图）宽高。
        thresh: 二值化阈值。
        box_thresh: 框置信度阈值。

    Returns:
        boxes: list of (4, 2) 四边形（原图坐标）。
        scores: list of float。
    """
    bitmap = pred > thresh
    bitmap_u8 = (bitmap * 255).astype(np.uint8)
    h, w = bitmap.shape[:2]
    contours, _ = cv2.findContours(
        bitmap_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[np.ndarray] = []
    scores: List[float] = []
    for contour in contours[:max_candidates]:
        contour = contour.squeeze(1)
        points, sside = _get_mini_boxes(contour)
        if sside < 2:
            continue
        points = np.array(points)
        score = _box_score_fast(pred, contour)
        if box_thresh > score:
            continue
        box = _unclip(points, unclip_ratio).reshape(-1, 2)
        box, sside = _get_mini_boxes(box.reshape(-1, 1, 2))
        if sside < 3:
            continue
        box = np.array(box)
        box[:, 0] = np.clip(np.round(box[:, 0] / w * dest_width), 0, dest_width)
        box[:, 1] = np.clip(np.round(box[:, 1] / h * dest_height), 0, dest_height)
        boxes.append(box.astype(np.int64))
        scores.append(score)
    return boxes, scores


def quad_to_xyxy_angle(quad: np.ndarray):
    """把 (4,2) 四边形转为外接矩形 [x1,y1,x2,y2] + 旋转角（度）。"""
    xs = quad[:, 0]
    ys = quad[:, 1]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    # 用最小外接矩形估计旋转角（相对水平）
    rect = cv2.minAreaRect(quad.astype(np.float32))
    angle = rect[2]
    # minAreaRect 角度归一化到 [-45,45]
    return [x1, y1, x2, y2], float(angle)


# ---------------------------------------------------------------
# CTD 检测器（onnx）
# ---------------------------------------------------------------

class ComicTextDetectorONNX:
    """基于 ONNX Runtime 的 ComicTextDetector。

    Args:
        model_path: comictextdetector.pt.onnx 路径。
        detect_size: 检测尺寸（默认 1024）。
        conf_thresh: YOLO 框置信度阈值（本实现未使用 YOLO 框）。
        box_thresh: DBNet 框置信度阈值。
    """

    def __init__(self, model_path: str, detect_size: int = 1024,
                 conf_thresh: float = 0.4, box_thresh: float = 0.6,
                 min_size: int = 12, mask_margin: int = 8) -> None:
        import onnxruntime
        self.detect_size = detect_size
        self.conf_thresh = conf_thresh
        self.box_thresh = box_thresh
        self.min_size = min_size
        self.mask_margin = mask_margin
        self.session = onnxruntime.InferenceSession(
            model_path, providers=['CPUExecutionProvider'])
        self.in_name = self.session.get_inputs()[0].name
        self.out_names = [o.name for o in self.session.get_outputs()]

    def __call__(self, img_bgr: np.ndarray):
        """检测文本，返回 (mask, blk_list)。

        Args:
            img_bgr: BGR 图 (H, W, 3)。

        Returns:
            mask: 文本蒙版 (H, W) 0-255。
            blk_list: list of dict 或 (xyxy, angle)。
        """
        im_h, im_w = img_bgr.shape[:2]
        im_in, ratio, (dw, dh) = preprocess_img(img_bgr, self.detect_size)

        outputs = self.session.run(self.out_names, {self.in_name: im_in})
        # 输出顺序：blk(yolo), seg(mask), det(lines_map)
        # 兼容输出顺序可能不同的情况
        blk_out, seg_out, det_out = outputs[0], outputs[1], outputs[2]

        # mask：seg 通道 0，映射回原图
        mask = seg_out[0, 0]  # (1024,1024) 0~1
        mask_u8 = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
        mask_resized = cv2.resize(mask_u8, (im_w, im_h), interpolation=cv2.INTER_LINEAR)

        # lines：det 通道 0（DBNet shrink probability）
        pred = det_out[0, 0]  # (1024,1024) 0~1
        # 去掉 letterbox padding 区域
        h_det, w_det = pred.shape
        pred_valid = pred[:h_det - dh, :w_det - dw]

        # 提取四边形并映射到原图
        boxes, scores = boxes_from_bitmap(
            pred_valid,
            dest_width=im_w,
            dest_height=im_h,
            box_thresh=self.box_thresh,
        )

        blk_list = []
        for quad, score in zip(boxes, scores):
            xyxy, angle = quad_to_xyxy_angle(quad)
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]
            if bw < 2 or bh < 2:
                continue
            # 过滤过小/过窄的误检块
            if bw < self.min_size and bh < self.min_size:
                continue
            blk_list.append({
                'xyxy': xyxy,
                'angle': angle,
                'score': score,
            })

        # 用检测框矩形填充 mask（模拟 BallonsTranslator 的 refine_mask），
        # 确保文字区域被完整覆盖，而非只有稀疏笔画处。外扩 mask_margin。
        mask_refined = np.zeros((im_h, im_w), dtype=np.uint8)
        margin = self.mask_margin
        for item in blk_list:
            x1, y1, x2, y2 = item['xyxy']
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(im_w, x2 + margin)
            y2 = min(im_h, y2 + margin)
            if x2 > x1 and y2 > y1:
                mask_refined[y1:y2, x1:x2] = 255
        return mask_refined, blk_list
