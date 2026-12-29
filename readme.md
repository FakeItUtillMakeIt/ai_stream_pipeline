# ai_stream_pipeline 文档索引

模块化 AI 视频流处理框架：以**节点图（DAG）**组织处理逻辑，数据以 **Packet** 在节点间流动，
通过 HTTP API 动态构建、启停管道。支持 x86 GPU（CUDA/TensorRT）与 ARM 平台（RKNN/Ascend/地平线）多后端。

## 总体架构图

```
[HTTP Server] ---(POST JSON)---> [Pipeline Manager]
                                        |
                                        v
[RTSP/File Source] --(RawVideo)--> [Decode] --(YUV/BGR)--> [Preprocess]
                                                                 |
                    +--------------------------------------------+-------------+
                    |                                            |             |
                    v                                            v             v
           [Detection Infer]                            [Pose/Action Infer]  [Preview]
                    |                                            |
                    v                                            v
              [Tracker]                                   [Fusion Node]
                    |                                            |
                    +--------------------+-----------------------+
                                         |
                                         v
                                  [Alert Rules] --> [Draw OSD] --> [Evidence/RTMP Sink]
```

## 文档目录

| 文档 | 内容 |
|---|---|
| [architecture.md](./docs/architecture.md) | 架构设计说明：核心概念（Node/Packet/Pipeline）、库划分、数据流 |
| [structure.md](./docs/structure.md) | 项目目录结构：源码布局、HAL 硬件抽象层、各模块职责 |
| [compile.md](./docs/compile.md) | 编译规则：CMake 选项、平台配置组合、构建产物、测试 |
| [deployment.md](./docs/deployment.md) | 部署指南：依赖清单、运行 HTTP 服务、安装与集成、优雅退出 |
| [api_reference.md](./docs/api_reference.md) | HTTP API 参考（同步/异步模式、管道 JSON 格式） |
| [adding_new_node.md](./docs/adding_new_node.md) | 自定义节点开发指南 |
| [pipeline_editor.md](./docs/pipeline_editor.md) | 流水线可视化编辑器（DAG 拖拽配置 + 调 API） |
| [action_recognition_guide.md](./docs/action_recognition_guide.md) | 动作识别（VideoMAE）使用指南 |
| [relation_chain.md](./docs/relation_chain.md) | 儿童靠近边界：YOLOE+RelateAnything 关系检测链路与调参 |
| [vlm_alert_gate.md](./docs/vlm_alert_gate.md) | VLM 告警闸门与上报（判真才推、报警图 base64 上传、mock 联调） |
| [hal_capability.md](./docs/hal_capability.md) | HAL 能力矩阵：各能力×厂商实现状态、注册与选择、roadmap |

## 快速开始

```bash
# x86 + NVIDIA GPU 环境
cmake -B build -DWITH_CUDA=ON -DWITH_TENSORRT=ON -DBUILD_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# x86 + Intel/AMD iGPU：VAAPI 硬解/硬编 + OpenVINO 检测推理
cmake -B build -DWITH_VAAPI=ON -DWITH_OPENVINO=ON \
      -DOPENVINO_ROOT=/opt/intel/openvino/runtime
cmake --build build -j$(nproc)

# 启动服务
./build/src/http/http_server 0.0.0.0 8080
```

详细说明见 [compile.md](./docs/compile.md) 与 [deployment.md](./docs/deployment.md)。

## 支持的平台后端

| 后端 | CMake 选项 | 说明 |
|---|---|---|
| TensorRT | `WITH_TENSORRT` | NVIDIA 推理引擎（.engine 模型） |
| CUDA / NPP | `WITH_CUDA` / `WITH_NPP` | GPU 解码/预处理/绘制加速 |
| VAAPI | `WITH_VAAPI` | Intel/AMD 核显/独显硬件解码/编码（默认 ON） |
| OpenVINO | `WITH_OPENVINO` | Intel CPU/iGPU/NPU 检测推理（ONNX/IR） |
| RKNN | `WITH_RKNN` | 瑞芯微 RK3588 推理 |
| Ascend CANN | `WITH_ASCEND` | 华为昇腾：ACL 检测/动作识别/姿态/关系推理（.om）+ DVPP H264/H265 硬解 + VENC 硬编 + VPC resize |
| 地平线 BPU / VPU | `WITH_HORIZON` | 地平线 RDK S100P：BPU 推理 + VPU 硬解/硬编 |
| CPU fallback | `WITH_CPU_FALLBACK` | 无 GPU 时 CPU 实现（默认开启） |

所有后端通过 HAL（硬件抽象层，`src/hal/`）统一接口，缺失的可选依赖自动降级禁用，
文本渲染在无 OpenCV freetype 模块时自动回退到 `cv::putText`。

## 启动方式 
[export VLM_API_KEY=xxx]
[AI_STREAM_API_TOKEN=yanfa] [AI_STREAM_IMPL_TOKEN=shishi] [AI_STREAM_BATCH_INFERENCE=1] [AI_STREAM_BATCH_MAX=8] [AI_STREAM_BATCH_WAIT_MS=25] ai_stream_server [ip] [port]

### 多路视频的内存设置

在使用 glibc 的 Linux 环境中，若反复启停管线后进程内存持续升高，可以在原后端启动命令前加上 `MALLOC_ARENA_MAX=4`。
该变量限制 glibc 的内存分配区数量，影响整个后端进程。较小的上限可能增加线程竞争，建议对照相同路数的 FPS、丢包数和停流后的 RSS。去掉变量并重启即可恢复系统默认值。

使用 NVDEC 且下游不需要主存 NV12 时，可在 FFmpeg 解码节点打开“输出NV12”和“仅保留 GPU NV12”，关闭“输出BGR”。已有管线默认保留主存输出。详见[解码与画面叠加配置](docs/api_reference.md#nvdec-解码和画面叠加)。
