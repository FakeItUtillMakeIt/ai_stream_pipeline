# loopdvr：uniform_9cls（LoopDVR / LoopDet-S）

9 类人/工装/行为检测模型资产（仅目标检测）。训练工程在 `/home/sevnce/lj/loopdvr-modeltrain`，
本次实验 `output/uniform_9cls_loopdet_s/`；导出脚本在训练工程 `scripts/export/` 下。
模型的 task 是 **detect**（LoopDet-S），不包含分割和姿态输出。

| 文件 | 是否入库 | 说明 |
|---|---|---|
| `output/uniform_9cls_loopdet_s/weights/best.pt` | 否 | 训练产出（112MB，epoch 40），在训练工程 output 下 |
| `loopdet_s_640_b1.onnx` | 否 | 原始导出，输入 `images`，输出 `pred_logits` / `pred_boxes`（28.8MB），在训练工程 `output/uniform_9cls_loopdet_s/export/` |
| `loopdet_s_640_b1_contract.onnx` | 否 | 封装 5 张量检测契约后的 ONNX（28.8MB） |
| `loopdet_s_640_b1_contract.engine` | 否 | TensorRT 引擎（32.0MB，本机 RTX 3090 / TRT 11.0 构建），绑定 GPU 架构与 TRT 版本，需在目标机重建 |
| `loopdet_s_640_b16_dyn_contract.onnx` | 否 | 动态 batch 版契约 ONNX（profile 1..16） |
| `loopdet_s_640_b16_dyn_contract.engine` | 否 | 动态 batch 引擎（34.4MB，opt=4，max=16，本机 TRT 11.0） |

## 模型信息

| 项 | 值 |
|---|---|
| 模型 | LoopDVR LoopDet-S（LibreYOLO 封装，7.0M 参数，53.0 GFLOPs @640） |
| 类别 | 9 类，无背景类：`0 person`、`1 head`、`2 helmet`、`3 uniform`、`4 phone`、`5 smoking`、`6 down`、`7 safety_belt`、`8 sleeping` |
| 输入 | `images [B, 3, 640, 640]`，RGB，`/255` 后按 ImageNet 均值方差归一化（`mean=[0.485,0.456,0.406]`、`std=[0.229,0.224,0.225]`） |
| 原始输出 | `pred_logits [B,300,9]`（逐类 logits，无背景槽）；`pred_boxes [B,300,4]`（归一化 cxcywh） |
| 后处理 | 无 NMS；逐 query、逐类 sigmoid，扁平化 (300×9) 后每图 TopK=200 |
| 验证指标 | uniform_9cls val（913 张）：mAP50 **0.8522**、mAP50-95 **0.5882**（最佳 epoch 40/74） |
| 引擎速度 | RTX 3090 / TRT 11.0 / batch=1：**约 6.0 ms/张**（165 FPS，GPU 延迟） |

> 同机对比参考：旧 YOLO 14cls nms 模型从 ONNX 用同一版 TRT 重建后约 2.7 ms/张；
> 在统一的 uniform_9cls val 上 LoopDVR mAP50-95 0.5864 vs YOLO14（映射到 9 类）0.4726。
> 注意两者训练数据/类别定义不同，详细过程见训练工程 `scripts/export/README.md` 和本次对比记录。

## 接入链路（路线 A：后处理封装进 ONNX，C++ 零改动）

`detection_infer` 的检测契约是 5 个张量（见 `models/README.md`）：

```
det_boxes     (B*K, 4)  cxcywh，模型输入图像素坐标（640 坐标系）
det_scores    (B*K,)    每张图内按分数降序
det_classes   (B*K,)    int64
det_batch_ids (B*K,)    0..B-1
det_num_dets  ()        int64 = B*K（低分框由 C++ conf_threshold 过滤）
```

`loopdvr-modeltrain/scripts/export/onnx_to_contract.py` 在 ONNX 图上追加
sigmoid / TopK / 坐标反归一化，把 LoopDVR 原始输出改写成上述契约，输入名已是 `images`
（`detection_infer` 硬编码的输入名）。LoopDVR 没有背景类，不需要 `background-id`；
每图 TopK 默认 200（与 `detection_infer` 的 `MAX_DETS=200` 对齐）。

### 1. 导出 ONNX（训练环境 `loopdvr`）

```bash
conda activate loopdvr
cd /home/sevnce/lj/loopdvr-modeltrain

# 静态 batch=1
python scripts/export/export.py --format onnx
# 产物: output/uniform_9cls_loopdet_s/export/loopdet_s_640_b1.onnx

# 动态 batch（推荐，引擎用 optimization profile 覆盖 1..16）
python scripts/export/export.py --format onnx --batch 16 --dynamic \
  --output-path output/uniform_9cls_loopdet_s/export/loopdet_s_640_b16_dyn.onnx
```

### 2. 封装成 5 张量契约

```bash
# 静态 batch=1
python scripts/export/onnx_to_contract.py \
  --input output/uniform_9cls_loopdet_s/export/loopdet_s_640_b1.onnx \
  --output output/uniform_9cls_loopdet_s/export/loopdet_s_640_b1_contract.onnx

# 动态 batch（Q 维是符号，需要传 --num-queries 300）
python scripts/export/onnx_to_contract.py \
  --input output/uniform_9cls_loopdet_s/export/loopdet_s_640_b16_dyn.onnx \
  --output output/uniform_9cls_loopdet_s/export/loopdet_s_640_b16_dyn_contract.onnx \
  --num-queries 300
```

脚本默认值已按 LoopDVR 设好：`--boxes-name pred_boxes --logits-name pred_logits
--background-id none --num-select 200 --input-width 640 --input-height 640 --rename-input images`。

输出契约（B 为 batch，K=200）：

```
det_boxes     (B*K, 4)  cxcywh，输入图像素坐标（pred_boxes * [640,640,640,640]）
det_scores    (B*K,)    每张图内按分数降序
det_classes   (B*K,)    int64，0..8
det_batch_ids (B*K,)    int64，0..B-1
det_num_dets  ()        int64 = B*K
```

### 3. 构建 TensorRT 引擎（目标机；本机 TRT 11.0 验证）

静态 batch=1（静态模型不要加 `--shapes`）：

```bash
trtexec --onnx=loopdet_s_640_b1_contract.onnx \
        --saveEngine=loopdet_s_640_b1_contract.engine \
        --skipInference
```

动态 batch（profile 1..16，opt=4）：

```bash
trtexec --onnx=loopdet_s_640_b16_dyn_contract.onnx \
        --saveEngine=loopdet_s_640_b16_dyn_contract.engine \
        --minShapes=images:1x3x640x640 \
        --optShapes=images:4x3x640x640 \
        --maxShapes=images:16x3x640x640 \
        --skipInference
```

TensorRT 10.x 环境可自行加 `--fp16`；本机 TensorRT 11.0 已移除 `--fp16`（强类型模式），
上面按 FP32 ONNX 直接构建。`libreyolo` 对 LoopDVR 只支持 ONNX / TorchScript 导出，
TensorRT 由 ONNX 用 `trtexec` 构建。**engine 绑定 GPU 架构和 TensorRT 版本，
部署到 Jetson NX 必须在 NX 上重新执行上述 trtexec 命令。**

### 4. 运行

管线配置参考 `config/pipelines/detr_fire_smoke_pipeline.json`：`preprocess1` 用
`resize_normalize`（640×640、`keep_aspect_ratio=false`、ImageNet mean/std），
`infer1` 的 `detection_infer` 指向动态引擎并配置 9 个类名（顺序不能错）：

```json
// preprocess1 (resize_normalize)
"params": {
    "keep_aspect_ratio": false,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "output_width": 640,
    "output_height": 640
}

// infer1 (detection_infer)
"params": {
    "detector_config": {
        "backend": "tensorrt",
        "batch_size": 1,
        "conf_threshold": 0.25,
        "input_size": { "width": 640, "height": 640 },
        "model_path": "/home/sevnce/lj/project/ai_stream_pipeline/models/loopdvr/loopdet_s_640_b16_dyn_contract.engine",
        "model_class_names": ["person","head","helmet","uniform","phone","smoking","down","safety_belt","sleeping"]
    }
}
```

`detector_type` 不需要填（与 `detr_fire_smoke_pipeline.json` 一样按输出张量名消费契约）。
批量推理：`detector_config` 加 `"batch_inference": true`，并用环境变量
`AI_STREAM_BATCH_MAX` 控制共享 worker 的最大 batch（需 ≤ 引擎 profile 的 max 16）。

可按类别设置阈值：

```json
"detector_config": {
    "conf_threshold": 0.25,
    "class_thresholds": { "phone": 0.35, "smoking": 0.35, "safety_belt": 0.3 }
}
```

注意：若管线中还有 `detection_post` 节点，它的全局 `conf_thresh`（默认 0.5）会再过滤一次，
需要相应调低或去掉该节点。

## 验证记录（2026-12-30，RTX 3090 / TensorRT 11.0）

- 契约 ONNX 与原始 ONNX 手算解码对照：scores 最大误差 7.5e-8，classes/boxes 误差 0
- 动态 batch 契约 ONNX：B=2 时输出 `(400,4)`，`det_batch_ids` 覆盖 0、1
- 原始 ONNX 实测：输入 `images [1,3,640,640]`，输出 `pred_logits [1,300,9]`、`pred_boxes [1,300,4]`
- `trtexec` 构建通过：静态 b1 engine（32.0MB，GPU 延迟约 **6.0 ms/张**）；
  动态 batch profile 1..16 同样构建通过（34.4MB）
- 训练验证：`metrics.jsonl` 最佳 epoch 40，mAP50 0.8522、mAP50-95 0.5882

## 限制

- **仅目标检测**：LoopDVR 的 LoopDet 任务只输出框；实例分割（LoopSeg，额外 `pred_masks`）
  和姿态（LoopPose，单人 17 关键点）是独立模型/权重，需要单独导出部署，不能由本模型输出。
- **K ≤ 200**：`detection_infer` 的 `MAX_DETS=200`，TopK 固定为 200；`det_num_dets` 恒为
  `B*200`，C++ 侧按 `conf_threshold` 过滤低分框。
- **类别名只配前景 9 类**：`model_class_names` 严格按 0..8 顺序填写，`det_classes` 直接是这些 id；
  没有背景类（与 RF-DETR 的 `background_id=-1` 不同）。
- **预处理必须匹配**：640×640 拉伸（`keep_aspect_ratio=false`）+ RGB 顺序 ImageNet mean/std；
  `det_boxes` 在 640 输入坐标系，调用方按原图比例还原。
- **完成推理的 ONNX 为 FP32**：未做 INT8 量化；若后续量化需重新验证精度。
- **engine 文件不在模型目录**：当前生成在训练工程 `output/uniform_9cls_loopdet_s/export/`，
  部署时可拷贝到 `models/loopdvr/` 并同步修改管线路径。
