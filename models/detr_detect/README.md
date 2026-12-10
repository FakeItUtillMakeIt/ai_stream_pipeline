# detr_detect：fire_smoke（RF-DETR-Seg Medium）

烟火检测模型资产。训练工程在 `/home/sevnce/lj/rf-detr-modeltrain`，
本次实验 `output/fire_smoke_seg_medium_20261209/`。

| 文件 | 是否入库 | 说明 |
|---|---|---|
| `checkpoint_best_ema.pth` | 否 | 训练产出（136MB），在训练工程 output 下 |
| `rfdetr_seg_medium_432.onnx` | 否 | 原始导出，输出 `dets` / `labels` / `masks` |
| `rfdetr_seg_medium_432.engine` | 否 | TensorRT 引擎，绑定 GPU 架构与 TRT 版本，需在目标机重建 |

## 模型信息

| 项 | 值 |
|---|---|
| 类别 | `fire`、`smoke`（前景 2 类，logits 第 3 维是背景，索引 2） |
| 输入 | 1×3×432×432，RGB，`/255` 后按 ImageNet 均值方差归一化 |
| 原始输出 | `dets [1,200,4]` 归一化 cxcywh；`labels [1,200,3]`；`masks [1,200,108,108]` |
| 后处理 | 无 NMS；逐 query sigmoid 多标签，扁平化 (200×2) 后 TopK |

## 接入链路（路线 A：后处理封装进 ONNX，C++ 零改动）

`detection_infer` 的检测契约是 5 个张量（见 `models/README.md`）：

```
det_boxes     (K,4)  cxcywh，模型输入图像素坐标
det_scores    (K,)
det_classes   (K,)
det_batch_ids (K,)
det_num_dets  ()
```

`detr_onnx_to_contract.py` 在 ONNX 图上追加 sigmoid / TopK / 坐标反归一化，
把 RF-DETR 原始输出改写成上述契约，并把输入名改成 `images`
（`detection_infer` 硬编码的输入名）。

### 1. 导出 ONNX（训练环境）

静态 batch=1：

```bash
conda activate pytorch-detr
python tools/model_converter/nvidia/export_rfdetr_onnx.py \
    --checkpoint /home/sevnce/lj/rf-detr-modeltrain/output/fire_smoke_seg_medium_20261209/checkpoint_best_ema.pth \
    --output-dir /tmp/opencode/rfdetr_export
```

动态 batch（推荐，引擎可用 optimization profile 覆盖 1..N）：

```bash
python tools/model_converter/nvidia/export_rfdetr_onnx.py \
    --checkpoint /home/sevnce/lj/rf-detr-modeltrain/output/fire_smoke_seg_medium_20261209/checkpoint_best_ema.pth \
    --output-dir /tmp/opencode/rfdetr_batch \
    --batch-size 2 --dynamic-batch
```

### 2. 封装成 5 张量契约

静态 batch：

```bash
python tools/model_converter/nvidia/detr_onnx_to_contract.py \
    --input /tmp/opencode/rfdetr_export/rfdetr-seg-medium.onnx \
    --output models/detr_detect/rfdetr_seg_medium_432.onnx \
    --input-width 432 --input-height 432 \
    --background-id -1 --drop-masks --rename-input images
```

动态 batch：额外传 `--num-queries 200`（动态导出时 Q 维是符号维）：

```bash
python tools/model_converter/nvidia/detr_onnx_to_contract.py \
    --input /tmp/opencode/rfdetr_batch/rfdetr-seg-medium.onnx \
    --output models/detr_detect/rfdetr_seg_medium_432_batch.onnx \
    --input-width 432 --input-height 432 --num-queries 200 \
    --background-id -1 --drop-masks --rename-input images
```

输出契约（B 为 batch）：

```
det_boxes     (B*K, 4)  cxcywh，输入图像素坐标
det_scores    (B*K,)    每张图内按分数降序
det_classes   (B*K,)
det_batch_ids (B*K,)    0..B-1
det_num_dets  ()        = B*K（低分框由 C++ conf_threshold 过滤）
```

### 3. 构建 TensorRT 引擎（目标机）

TensorRT 10.x：

```bash
trtexec --onnx=models/detr_detect/rfdetr_seg_medium_432.onnx \
        --saveEngine=models/detr_detect/rfdetr_seg_medium_432.engine \
        --fp16 --skipInference
```

TensorRT 11.x 已移除 `--fp16`（强类型唯一模式），直接构建即可；
需要 FP16 时先用 ModelOpt AutoCast 转换 ONNX（见 `tools/model_converter/nvidia/build_engines.sh` 的说明）：

```bash
trtexec --onnx=models/detr_detect/rfdetr_seg_medium_432.onnx \
        --saveEngine=models/detr_detect/rfdetr_seg_medium_432.engine \
        --skipInference
```

动态 batch 引擎加 optimization profile（例如 1..8，opt=4）：

```bash
trtexec --onnx=models/detr_detect/rfdetr_seg_medium_432_batch.onnx \
        --saveEngine=models/detr_detect/rfdetr_seg_medium_432_batch.engine \
        --minShapes=images:1x3x432x432 \
        --optShapes=images:4x3x432x432 \
        --maxShapes=images:8x3x432x432 \
        --skipInference
```

### 4. 运行

```bash
./build/src/http/http_server   # 通过 HTTP API 加载 config/pipelines/detr_fire_smoke_pipeline.json
```

或直接运行示例：

```bash
./build/examples/simple_detection/simple_detection config/pipelines/detr_fire_smoke_pipeline.json
```

批量推理：`detector_config` 加 `"batch_inference": true`，并用环境变量
`AI_STREAM_BATCH_MAX` 控制共享 worker 的最大 batch（需 ≤ 引擎 profile 的 max）：

```bash
AI_STREAM_BATCH_MAX=4 ./build/examples/simple_detection/simple_detection config/pipelines/detr_fire_smoke_pipeline.json
```

按类别置信度阈值（`detection_infer` 内生效，未配置的类别回退 `conf_threshold`）：

```json
"detector_config": {
    "conf_threshold": 0.25,
    "class_thresholds": { "fire": 0.4, "smoke": 0.3 }
}
```

注意：如果管线里还接了 `detection_post` 节点，它的全局 `conf_thresh`（默认 0.5）
会再过滤一次，需要相应调低或去掉该节点。

## 验证记录（2026-12-10，RTX 3090 / TensorRT 11.0）

- ONNX 与 `RFDETRSegMedium.predict()` 在 val 图片上框、分数、类别一致
  （例如 smoke 0.943 vs 0.940，框误差 < 4px）
- 批量 ONNX 在 B=1/2/3 下逐图结果与单图完全一致（验证 batch 间无串扰）
- `trtexec` 构建通过：静态 1×3×432×432 GPU 延迟约 **5.27 ms**；
  动态 batch profile 1..8 同样构建通过
- C++ 管线（shared batch worker，`AI_STREAM_BATCH_MAX=4`）运行通过，输出视频正常

## 限制

- **K ≤ 200**：`detection_infer` 的 `MAX_DETS=200`，TopK 不能超过它。
- **分割 mask 未接入**：`--drop-masks` 删除 `masks` 输出，只保留检测框。
- **类别名只配前景**：`model_class_names` 填 `["fire","smoke"]`，与 `det_classes` 的 0/1 对应。
- **预处理必须匹配**：432×432 拉伸（`keep_aspect_ratio=false`）+ ImageNet mean/std（RGB 顺序）。
