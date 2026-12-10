#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RF-DETR checkpoint -> ONNX（原始 dets / labels [/ masks] 输出）

依赖训练环境中的 rfdetr 包（本项目验证版本 rfdetr[train]==1.13.1）。

用法:
    conda activate pytorch-detr
    python tools/model_converter/nvidia/export_rfdetr_onnx.py \
        --checkpoint /path/to/checkpoint_best_ema.pth \
        --output-dir /tmp/opencode/rfdetr_export

输出:
    <output-dir>/rfdetr-*.onnx

原始输出:
    dets    [1, Q, 4]  归一化 cxcywh
    labels  [1, Q, C]  类别 logits（C = 前景类数 + 1，最后一类为背景）
    masks   [1, Q, Hm, Wm]  仅分割模型

下一步用 detr_onnx_to_contract.py 封装成 ai_stream_pipeline 的 5 张量契约。
"""
import argparse
import sys

from rfdetr import RFDETR


def parse_args():
    ap = argparse.ArgumentParser(description='Export RF-DETR checkpoint to ONNX')
    ap.add_argument('--checkpoint', required=True, help='训练产出的 checkpoint (.pth)')
    ap.add_argument('--output-dir', required=True, help='ONNX 输出目录')
    ap.add_argument('--resolution', type=int, default=0,
                    help='输入分辨率 (0 = 从 checkpoint 的 model_config 读取)')
    ap.add_argument('--opset', type=int, default=17, help='ONNX opset (默认 17)')
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--dynamic-batch', action='store_true',
                    help='batch 维导出为动态 (配合 TensorRT optimization profile)')
    return ap.parse_args()


def main():
    args = parse_args()
    model = RFDETR.from_checkpoint(args.checkpoint)
    resolution = args.resolution or int(model.model_config.resolution)
    out = model.export(
        output_dir=args.output_dir,
        format='onnx',
        shape=(resolution, resolution),
        batch_size=args.batch_size,
        dynamic_batch=args.dynamic_batch,
        opset_version=args.opset,
        verbose=True,
    )
    print(f'EXPORTED: {out}')
    print(f'RESOLUTION: {resolution}')


if __name__ == '__main__':
    sys.exit(main())
