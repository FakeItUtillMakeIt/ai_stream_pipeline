# 生产巡检与多路稳定性验证

以下命令从仓库根目录执行。巡检读取正在运行的本机服务。压测单独启动测试进程，会占用同一台机器的 CPU、内存和 GPU，建议安排在空闲时段运行。

## 日常巡检

使用 Python 3 标准库。开启鉴权时，在巡检进程的环境中配置与后端一致的 `AI_STREAM_API_TOKEN`。令牌无需写在命令行里。

```bash
python3 scripts/check_runtime.py --port 8080
# 按实际部署修改检测管道 ID、目录及容量预算
python3 scripts/check_runtime.py --port 8080 --expect cam01 --expect cam02 \
  --interval 5 --storage build/logs 512 --storage build/evidence 51200 \
  --min-free-mb 2048
```

输出一行 JSON。正常退出码为 0，异常为 1，参数错误为 2。可由本机的定时任务执行并收集输出。巡检间隔应长于一次扫描的耗时，避免任务重叠。

- 默认检查 API 存活、启动恢复、告警存储和服务端资源预警。没有指定设备时，空服务也可通过。
- 每个 `--expect` 指定一条应持续运行的检测管道。检查运行状态、RTSP 连接和两次采样之间各检测节点的成功计数。成功计数不再增加或出现新的推理失败都会触发异常。低帧率设备应增大 `--interval`。事件触发型检测或纯转码管道不适用。
- 每组 `--storage 目录 上限` 检查指定目录所在分区的可用空间、inode 耗尽和目录内普通文件的逻辑大小，单位为 MiB。目录内部的符号链接跳过。目录不存在或无法完整读取时报告异常。上限为 0 时跳过递归扫描，仅检查分区。大目录适合低频统计。巡检不会删除文件。
- 证据目录按实际挂载位置填写。用 `retention_hours` 调整证据保留时间，按业务要求归档。空间告警不会覆盖证据保留策略。

## 跨日期日志容量

默认按日期命名。在服务工作目录的 `config/logging/logging.json` 中合并以下字段并重启，两个 HTTP 入口都支持复用固定文件名。

```json
{
  "include_date_in_name": false,
  "max_file_size_mb": 5,
  "max_files": 5
}
```

以默认日志名为例，写入 `ai_stream.log`，保留最多 5 份编号备份，常规总量约 30 MiB。历史日期文件保持原样。JP72 托管部署另行限制容器标准输出日志，见[部署手册](../docker/README.md#托管部署与升级)。

## Linux 用户服务

已使用 Docker 托管的服务沿用容器重启策略。原生 Linux 部署可选用 [systemd 用户服务模板](../scripts/ai-stream.service)，要求已构建 `build/examples/http_server/ai_stream_server`，用户服务管理器可用，且 8080 端口空闲。

在 `~/.config/ai-stream/server.env` 中填写配置，权限设为 600。工作目录应与原手动启动目录一致，确保能读取已有状态和相对路径。示例中的路径和令牌均需替换。

```ini
AI_STREAM_WORKDIR=/absolute/path/to/ai_stream_pipeline/build
AI_STREAM_API_TOKEN=replace-with-your-token
AI_STREAM_BATCH_INFERENCE=1
AI_STREAM_BATCH_MAX=8
AI_STREAM_BATCH_WAIT_MS=25
```

```bash
install -Dm644 scripts/ai-stream.service ~/.config/systemd/user/ai-stream.service
systemctl --user daemon-reload
systemctl --user enable --now ai-stream.service
systemctl --user status ai-stream.service
journalctl --user -u ai-stream.service -n 50
curl -fsS http://127.0.0.1:8080/ready
```

服务只绑定本机。进程异常退出后间隔 5 秒再启动，120 秒内最多启动 5 次。缺少令牌或工作目录配置时拒绝启动。停止使用 `systemctl --user stop ai-stream`。用户服务的运行周期取决于登录会话及主机的用户管理配置。该模板仅管理后端，Agent 和媒体服务仍按[启动指南](./startup.md)单独管理。单路断流由源节点重连。恢复异常或进程卡住请结合巡检和日志排查。

## GPU 压测与故障恢复

需要 Linux 的 `/proc`、Python 3、FFmpeg、MediaMTX、启用 CUDA 与 TensorRT 的后端，以及与本机 TensorRT 匹配的动态 Batch 检测引擎。模型输入和输出需符合 `media_ai_plane_demo.json` 的 640×640 九类检测配置。下例中替换引擎和 MediaMTX 路径即可试跑。

```bash
engine=models/yolo_detect/20260921_sevnce_9_cls_nms_trans_640.trt108.engine
media=../pkg/mediamtx/mediamtx
mkdir -p runs
(
  set -e
  for streams in 8 16; do
    python3 tests/smoke/rtsp_soak.py --engine "$engine" --mediamtx "$media" \
      --streams "$streams" --duration 120 --faults 2 --outage 5 --restart \
      --min-fps 23 --max-rss-mb 128 --max-gpu-mb 256 --max-threads 4 --max-fds 4 \
      > "runs/soak-${streams}.jsonl"
  done
)
```

加入人员规则和一次断流恢复时，可使用同一组引擎、媒体服务路径执行下列短测。

```bash
python3 tests/smoke/rtsp_soak.py --engine "$engine" --mediamtx "$media" \
  --video docker/assets/child_on_wall.mp4 --with-rules \
  --streams 8 --duration 30 --faults 1 --warmup 5 --min-fps 20
```

- `--with-rules` 在每路检测后接入 OCSORT 和 14 条人员规则。窗口内分别检查每路检测完成数和告警节点处理包数，后者的键名以 `/alert` 结尾。该测试检查处理能力与恢复情况。误报和漏报需用[现场样本验收](./alert_rules.md#现场验收)。
- 每次运行在临时目录和本机临时端口启动独立的后端、MediaMTX 和 FFmpeg。多个 RTSP 客户端默认读取同一个 25 FPS 循环样片。默认管道覆盖拉流、解码、预处理与合批检测，Batch 上限 8，等待上限 25 ms。没有编码、浏览器播放、告警写入和外部上报负载。正常结束或按 Ctrl+C 后回收测试进程和临时状态。
- `--duration` 为稳态采样总秒数，平均分配到断流前后的窗口，每段至少 10 秒。每段另加预热时间，默认 10 秒。长测可用 `--duration 28800 --faults 7`，每小时采样一段。纯稳态可用 `--faults 0`。先用短测校准本机的 FPS 和增长阈值。
- 断流通过停止测试媒体服务触发，确认所有通道进入重连或恢复状态后重建发布端。恢复计时从重建媒体服务开始，到全部通道连接并产生新的成功检测为止。`--restart` 会在最后强制结束测试后端，由脚本重新启动并复用临时状态，验证无需重新下发管道即可恢复，再采样 10 秒。恢复超时默认 90 秒。
- 标准输出为 JSON Lines。`sample` 记录计数和资源，`window` 记录每路 FPS 和窗口增量，`resource_growth` 比较首次预热后与最后一段结束的资源值，排除进程重启。显存来自服务端指标，x86 通常为全卡用量。未提供增长上限时仅记录，指定上限但读不到相应值会失败。增长超限需要结合连续样本排查缓存、分配器和其他 GPU 进程。
- 任一路未出帧、推理失败、低于窗口最低 FPS、恢复超时或增长超限都会非零退出。以退出码 0 且末行事件为 `passed` 判定通过。失败时查看标准错误与 `failed` 事件。
