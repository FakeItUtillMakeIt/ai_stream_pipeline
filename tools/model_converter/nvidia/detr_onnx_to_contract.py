#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DETR / RF-DETR ONNX -> ai_stream_pipeline 检测契约封装

把 DETR 系模型的原始输出（dets/labels 或 pred_boxes/pred_logits）封装成
detection_infer 节点消费的 5 张量契约:

    det_boxes     (K, 4)   float32  cxcywh，模型输入图像素坐标
    det_scores    (K,)     float32  按分数降序
    det_classes   (K,)     int64
    det_batch_ids (K,)     int64    （静态 batch=1 时恒为 0）
    det_num_dets  ()       int64    score > threshold 的数量

DETR 无 NMS：类别是逐 query 的 sigmoid 多标签，因此对 (Q, C) 扁平化后取 TopK。
TopK 已按分数降序，所以前 num_dets 个即有效检测，C++ 侧直接读取即可。

用法:
    conda activate pytorch-detr
    python tools/model_converter/nvidia/detr_onnx_to_contract.py \
        --input /tmp/opencode/rfdetr_export/rfdetr-seg-medium.onnx \
        --output /tmp/opencode/rfdetr_export/rfdetr-seg-medium-contract.onnx \
        --input-width 432 --input-height 432 \
        --background-id -1 --drop-masks --rename-input images
"""
import argparse
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def parse_args():
    ap = argparse.ArgumentParser(description='Wrap DETR ONNX outputs into ai_stream_pipeline detection contract')
    ap.add_argument('--input', required=True, help='原始 ONNX 路径')
    ap.add_argument('--output', required=True, help='输出 ONNX 路径')
    ap.add_argument('--boxes-name', default='dets', help='框输出名 (默认 dets)')
    ap.add_argument('--logits-name', default='labels', help='类别 logits 输出名 (默认 labels)')
    ap.add_argument('--input-width', type=int, required=True, help='模型输入宽 (如 432)')
    ap.add_argument('--input-height', type=int, required=True, help='模型输入高 (如 432)')
    ap.add_argument('--background-id', default='-1',
                    help='背景类索引 (默认 -1 = 最后一类; 传 none 表示没有背景类)')
    ap.add_argument('--num-select', type=int, default=0,
                    help='TopK 数量 (0 = min(Q*前景类数, Q))')
    ap.add_argument('--score-threshold', type=float, default=0.25,
                    help='写入 det_num_dets 的分数阈值')
    ap.add_argument('--rename-input', default='images',
                    help='重命名输入 tensor (默认 images，匹配 detection_infer 硬编码; none 不改)')
    ap.add_argument('--drop-masks', action='store_true', help='删除 masks 输出')
    return ap.parse_args()


def main():
    args = parse_args()
    model = onnx.load(args.input)
    graph = model.graph

    # ---- 输入重命名 ----
    if args.rename_input and args.rename_input.lower() != 'none':
        old = graph.input[0].name
        if old != args.rename_input:
            graph.input[0].name = args.rename_input
            for node in graph.node:
                for i, name in enumerate(node.input):
                    if name == old:
                        node.input[i] = args.rename_input

    # ---- 定位/校验输出 ----
    out_names = {o.name for o in graph.output}
    for required in (args.boxes_name, args.logits_name):
        if required not in out_names:
            sys.exit(f'错误: 输出 {required} 不存在，可用输出: {sorted(out_names)}')

    def shape_of(name):
        for o in graph.output:
            if o.name == name:
                return [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]
        raise KeyError(name)

    boxes_shape = shape_of(args.boxes_name)
    logits_shape = shape_of(args.logits_name)
    # 只支持静态 batch=1: [1, Q, 4] / [1, Q, C]
    if len(boxes_shape) != 3 or boxes_shape[0] != 1:
        sys.exit(f'错误: 只支持静态 batch=1，实际 {args.boxes_name} shape={boxes_shape}')
    num_queries = int(boxes_shape[1])
    num_classes = int(logits_shape[2])

    fg_ids = list(range(num_classes))
    if args.background_id is not None and str(args.background_id).lower() != 'none':
        bg_id = int(args.background_id)
        bg = bg_id if bg_id >= 0 else num_classes + bg_id
        if not 0 <= bg < num_classes:
            sys.exit(f'错误: background-id {args.background_id} 超出 [0,{num_classes})')
        fg_ids = [c for c in fg_ids if c != bg]
    num_fg = len(fg_ids)
    if num_fg <= 0:
        sys.exit('错误: 去掉背景类后没有前景类')

    flat_size = num_queries * num_fg
    k = args.num_select if args.num_select > 0 else min(flat_size, num_queries)
    k = min(k, flat_size)

    init = []
    nodes = []

    def const(name, arr):
        init.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    # scores = sigmoid(labels) -> 仅前景类 -> [Q*C]
    nodes.append(helper.make_node('Sigmoid', [args.logits_name], ['detr_sigmoid']))
    gather_idx = const('detr_fg_ids', np.array(fg_ids, dtype=np.int64))
    nodes.append(helper.make_node('Gather', ['detr_sigmoid', gather_idx], ['detr_scores_fg'], axis=2))
    flat_shape = const('detr_flat_shape', np.array([flat_size], dtype=np.int64))
    nodes.append(helper.make_node('Reshape', ['detr_scores_fg', flat_shape], ['detr_scores_flat']))

    # TopK（分数降序）
    k_tensor = const('detr_k', np.array([k], dtype=np.int64))
    nodes.append(helper.make_node('TopK', ['detr_scores_flat', k_tensor],
                                  ['det_scores', 'detr_topk_idx'], axis=0,
                                  largest=1, sorted=1))

    # flat_idx = query * num_fg + class
    nfg = const('detr_nfg', np.array(num_fg, dtype=np.int32))
    nodes.append(helper.make_node('Cast', ['detr_topk_idx'], ['detr_topk_idx32'], to=TensorProto.INT32))
    nodes.append(helper.make_node('Div', ['detr_topk_idx32', nfg], ['detr_query_idx32']))

    # 框: [1,Q,4] -> [Q,4] -> Gather(query) -> 反归一化到输入像素坐标
    box_2d = const('detr_box_shape', np.array([num_queries, 4], dtype=np.int64))
    nodes.append(helper.make_node('Reshape', [args.boxes_name, box_2d], ['detr_boxes_2d']))
    nodes.append(helper.make_node('Gather', ['detr_boxes_2d', 'detr_query_idx32'], ['detr_boxes_sel'], axis=0))
    scale = const('detr_scale', np.array([args.input_width, args.input_height,
                                         args.input_width, args.input_height], dtype=np.float32))
    nodes.append(helper.make_node('Mul', ['detr_boxes_sel', scale], ['det_boxes']))

    # 类别
    nodes.append(helper.make_node('Mod', ['detr_topk_idx32', nfg], ['detr_cls32']))
    nodes.append(helper.make_node('Cast', ['detr_cls32'], ['det_classes'], to=TensorProto.INT64))

    # batch id 恒 0
    batch_ids = const('detr_batch_ids', np.zeros([k], dtype=np.int64))
    nodes.append(helper.make_node('Identity', [batch_ids], ['det_batch_ids']))

    # num_dets = sum(scores > threshold)
    thr = const('detr_thr', np.array(args.score_threshold, dtype=np.float32))
    nodes.append(helper.make_node('Greater', ['det_scores', thr], ['detr_keep']))
    nodes.append(helper.make_node('Cast', ['detr_keep'], ['detr_keep_f'], to=TensorProto.FLOAT))
    nodes.append(helper.make_node('ReduceSum', ['detr_keep_f'], ['detr_count_f'], keepdims=0))
    nodes.append(helper.make_node('Cast', ['detr_count_f'], ['det_num_dets'], to=TensorProto.INT64))

    # ---- 重建 graph 输出 ----
    new_outputs = []
    for name in ('det_boxes', 'det_scores', 'det_classes', 'det_batch_ids', 'det_num_dets'):
        if name == 'det_boxes':
            elem, dims = TensorProto.FLOAT, [k, 4]
        elif name == 'det_scores':
            elem, dims = TensorProto.FLOAT, [k]
        elif name == 'det_num_dets':
            elem, dims = TensorProto.INT64, []
        else:
            elem, dims = TensorProto.INT64, [k]
        new_outputs.append(helper.make_tensor_value_info(name, elem, dims))

    kept = []
    for o in graph.output:
        if o.name in (args.boxes_name, args.logits_name):
            continue
        if args.drop_masks and o.name == 'masks':
            continue
        kept.append(o)

    del graph.output[:]
    graph.output.extend(new_outputs + kept)
    graph.node.extend(nodes)
    graph.initializer.extend(init)

    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f'OK: {args.output}')
    print(f'  queries={num_queries} classes={num_classes} fg={num_fg} '
          f'background={args.background_id} K={k} threshold={args.score_threshold}')
    print(f'  outputs: {[o.name for o in graph.output]}')


if __name__ == '__main__':
    main()
