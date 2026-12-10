#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DETR / RF-DETR ONNX -> ai_stream_pipeline 检测契约封装

把 DETR 系模型的原始输出（dets/labels 或 pred_boxes/pred_logits）封装成
detection_infer 节点消费的 5 张量契约:

    det_boxes     (B*K, 4)  float32  cxcywh，模型输入图像素坐标
    det_scores    (B*K,)    float32  每个 batch 内按分数降序
    det_classes   (B*K,)    int64
    det_batch_ids (B*K,)    int64    0..B-1
    det_num_dets  ()        int64    = B*K

支持静态/动态 batch: 逐图做 TopK(axis=-1)，用 Gather 取框，batch id 由
query 全局下标除以 Q 得到。det_num_dets 恒为 B*K，低分框由 C++ 侧按
conf_threshold 过滤（每行已降序，无效项只会在行尾）。

DETR 无 NMS：类别是逐 query 的 sigmoid 多标签，因此对 (Q, C) 扁平化后取 TopK。

用法（静态 batch）:
    python tools/model_converter/nvidia/detr_onnx_to_contract.py \
        --input /tmp/opencode/rfdetr_export/rfdetr-seg-medium.onnx \
        --output models/detr_detect/rfdetr_seg_medium_432.onnx \
        --input-width 432 --input-height 432 \
        --background-id -1 --drop-masks --rename-input images

动态 batch 导出见 export_rfdetr_onnx.py --dynamic-batch。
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
                    help='每张图的 TopK 数量 (0 = min(Q*前景类数, Q))')
    ap.add_argument('--num-queries', type=int, default=0,
                    help='query 数 (0 = 从 ONNX 静态维度读取; 动态 batch 导出时为符号维需手动指定)')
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
    if len(boxes_shape) != 3 or len(logits_shape) != 3:
        sys.exit(f'错误: 期望 3 维输出，实际 {args.boxes_name}={boxes_shape}, {args.logits_name}={logits_shape}')
    q_dim = boxes_shape[1]
    if isinstance(q_dim, int) or str(q_dim).isdigit():
        num_queries = int(q_dim)
    elif args.num_queries > 0:
        num_queries = args.num_queries
    else:
        sys.exit(f'错误: {args.boxes_name} 的 query 维是符号维 ({q_dim})，请用 --num-queries 指定')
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

    i64 = TensorProto.INT64
    i32 = TensorProto.INT32
    f32 = TensorProto.FLOAT

    # ================= 1. 逐图 TopK =================
    # scores = sigmoid(labels) -> 仅前景类 -> [B, Q*fg]
    nodes.append(helper.make_node('Sigmoid', [args.logits_name], ['detr_sigmoid']))
    gather_idx = const('detr_fg_ids', np.array(fg_ids, dtype=np.int64))
    nodes.append(helper.make_node('Gather', ['detr_sigmoid', gather_idx], ['detr_scores_fg'], axis=2))
    nodes.append(helper.make_node('Flatten', ['detr_scores_fg'], ['detr_scores_flat'], axis=1))

    # TopK(axis=-1)：每个 batch 行独立取 top-k（分数降序）
    k_tensor = const('detr_k', np.array([k], dtype=np.int64))
    nodes.append(helper.make_node('TopK', ['detr_scores_flat', k_tensor],
                                  ['detr_topk_val', 'detr_topk_idx'], axis=-1,
                                  largest=1, sorted=1))
    nodes.append(helper.make_node('Reshape', ['detr_topk_val', const('detr_minus1', np.array([-1], dtype=np.int64))],
                                  ['det_scores']))

    # flat_idx = query * num_fg + class
    nfg = const('detr_nfg', np.array(num_fg, dtype=np.int32))
    q_i32 = const('detr_q', np.array(num_queries, dtype=np.int32))
    nodes.append(helper.make_node('Cast', ['detr_topk_idx'], ['detr_topk_idx32'], to=i32))
    nodes.append(helper.make_node('Div', ['detr_topk_idx32', nfg], ['detr_query_idx32']))

    # ================= 2. batch 行号 [B]（执行张量） =================
    # B = Shape(dets)[0] -> ConstantOfShape 生成 [B] 全 1 -> CumSum 得 [1..B] -> 减 1
    nodes.append(helper.make_node('Shape', [args.boxes_name], ['detr_box_shape']))
    nodes.append(helper.make_node('Gather', ['detr_box_shape', const('detr_zero_i64', np.array(0, dtype=np.int64))],
                                  ['detr_batch_dim'], axis=0))
    nodes.append(helper.make_node('Reshape', ['detr_batch_dim', const('detr_one_shape', np.array([1], dtype=np.int64))],
                                  ['detr_batch_dim_1d']))
    nodes.append(helper.make_node('ConstantOfShape', ['detr_batch_dim_1d'], ['detr_rows_one'],
                                  value=helper.make_tensor('value', f32, [1], [1.0])))
    nodes.append(helper.make_node('CumSum', ['detr_rows_one', const('detr_axis0', np.array(0, dtype=np.int64))],
                                  ['detr_rows_cum']))
    nodes.append(helper.make_node('Sub', ['detr_rows_cum', const('detr_rows_one_f', np.array(1.0, dtype=np.float32))],
                                  ['detr_rows_f']))
    nodes.append(helper.make_node('Cast', ['detr_rows_f'], ['detr_rows_i32'], to=i32))

    # 每行的全局 query 下标 = row * Q + query
    nodes.append(helper.make_node('Mul', ['detr_rows_i32', q_i32], ['detr_row_off']))
    nodes.append(helper.make_node('Unsqueeze', ['detr_row_off', const('detr_axis1_i64', np.array([1], dtype=np.int64))],
                                  ['detr_row_off_u']))
    nodes.append(helper.make_node('Add', ['detr_query_idx32', 'detr_row_off_u'], ['detr_q_global']))
    nodes.append(helper.make_node('Reshape', ['detr_q_global', const('detr_minus1_b', np.array([-1], dtype=np.int64))],
                                  ['detr_q_global_flat']))

    # ================= 3. 取框并反归一化 =================
    nodes.append(helper.make_node('Reshape', [args.boxes_name, const('detr_box_2d', np.array([-1, 4], dtype=np.int64))],
                                  ['detr_boxes_flat']))
    nodes.append(helper.make_node('Gather', ['detr_boxes_flat', 'detr_q_global_flat'], ['detr_boxes_sel'], axis=0))
    scale = const('detr_scale', np.array([args.input_width, args.input_height,
                                         args.input_width, args.input_height], dtype=np.float32))
    nodes.append(helper.make_node('Mul', ['detr_boxes_sel', scale], ['det_boxes']))

    # ================= 4. 类别 / batch id =================
    nodes.append(helper.make_node('Mod', ['detr_topk_idx32', nfg], ['detr_cls32']))
    nodes.append(helper.make_node('Cast', ['detr_cls32'], ['detr_cls64'], to=i64))
    nodes.append(helper.make_node('Reshape', ['detr_cls64', const('detr_minus1_c', np.array([-1], dtype=np.int64))],
                                  ['det_classes']))

    # batch_id = q_global / Q
    nodes.append(helper.make_node('Div', ['detr_q_global', q_i32], ['detr_batch_i32']))
    nodes.append(helper.make_node('Cast', ['detr_batch_i32'], ['detr_batch_i64'], to=i64))
    nodes.append(helper.make_node('Reshape', ['detr_batch_i64', const('detr_minus1_d', np.array([-1], dtype=np.int64))],
                                  ['det_batch_ids']))

    # ================= 5. num_dets = B*K =================
    nodes.append(helper.make_node('Shape', ['detr_topk_val'], ['detr_topk_shape']))
    nodes.append(helper.make_node('ConstantOfShape', ['detr_topk_shape'], ['detr_count_ones'],
                                  value=helper.make_tensor('value', f32, [1], [1.0])))
    nodes.append(helper.make_node('ReduceSum', ['detr_count_ones'], ['detr_count_f'], keepdims=0))
    nodes.append(helper.make_node('Cast', ['detr_count_f'], ['det_num_dets'], to=i64))

    # ---- 重建 graph 输出 ----
    new_outputs = []
    for name in ('det_boxes', 'det_scores', 'det_classes', 'det_batch_ids', 'det_num_dets'):
        # 第一维是 B*K（B 动态时符号化），这里用符号 N 声明
        if name == 'det_boxes':
            elem, dims = f32, ['N', 4]
        elif name == 'det_scores':
            elem, dims = f32, ['N']
        elif name == 'det_num_dets':
            elem, dims = i64, []
        else:
            elem, dims = i64, ['N']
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
          f'background={args.background_id} K={k}')
    print(f'  outputs: {[o.name for o in graph.output]}')


if __name__ == '__main__':
    main()
