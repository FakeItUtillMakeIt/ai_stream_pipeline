# 任务状态面板
- 网页看板：http://127.0.0.1:3425/a/j5fycnrgbbqmh7p2bs5f4yls54/

- 项目/目标：修复大屏 LIVE/“连接中”状态闪烁；保留此前 `fix/9cls-alert-semantics` 五阶段修复的完成记录。
- 更新于：2026-12-31 17:12（Asia/Shanghai）
- 总体状态：已完成
- 当前阶段：交付
- 验收标准：
  1. `person/down/fall_down/sleeping`、`head/helmet`、`uniform/work_clothes` 的 9cls 语义在前后端一致。
  2. 推理失败、跳过、缺失分支不误报离岗，不推进或淘汰不稳定轨迹；长中断不计入确认时长。
  3. 同帧多告警取证去重正确，单告警重放不重复记录。
  4. 模型能力按告警节点真实可达上游子图校验，动作默认 `model`，仅显式 `pose` 使用姿态模式。
  5. 后端完整 CTest、前端 typecheck/unit/build/browser、API 冒烟、9cls 差分审计和 `git diff --check` 通过。

## 角色与任务

| 任务ID | 角色 | 子代理 | 负责人/实例 | 工作范围 | 状态 | 证据/交付物 | 备注/阻塞 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LEAD-1 | 项目主管 | 主会话 | project-lead | 方案复核、缺陷判定、分派、最终验收 | 已完成 | 本地差异审计、79 条差分审计、API 冒烟、最终状态面板 | 最终 QA-7/QA-8 均 PASS |
| DEV-1 | 研发 | developer | Kierkegaard | 9cls 语义、规则、跟踪、融合、取证、前端校验、压测与文档主体实现 | 已完成 | 见工作区 67+ 文件改动；构建、CTest、前端与 GPU 短测记录 | 初版实现已提交独立 QA |
| QA-1 | 测试 | qa-engineer | Kepler | 后端语义、跟踪、融合、取证独立验收 | 已完成 | FAIL：确认跳帧中断、徘徊/跌倒计时、移动电话历史问题；复核成功空帧误报不成立 | 已返工 |
| QA-2 | 测试 | qa-engineer | McClintock | 前端、契约、文档独立验收 | 已完成 | FAIL：确认缺失 edges 绕过、自动 pose、参数预检查、clambing 和文档问题 | 已返工 |
| DEV-2 | 研发 | developer | Kierkegaard | 修复 QA-1/QA-2 确认项并补回归 | 已完成 | `alert_catalog.cpp`、`alert_node.cpp`、`alert_rule_base.h`、`i_alert_rule.h`、规则计时、前端能力校验、测试和文档 | 后端构建/CTest 通过 |
| QA-3 | 测试 | qa-engineer | Helmholtz | 后端返工独立回归 | 已完成 | FAIL：`human_unobserved + fresh scene` 仍推进 Tracker 并淘汰人体轨迹；其余项目 PASS | 已返工 |
| QA-4 | 测试 | qa-engineer | Faraday | 前端/文档/压测契约独立回归 | 已完成 | FAIL：ImplConsole 关闭态未用候选参数、三处文档契约不一致；其余项目 PASS | 已返工 |
| DEV-3 | 研发 | developer | Aquinas | 修复 Tracker 部分源故障、ImplConsole 显示和文档契约 | 已完成 | `tracker_node.cpp`、`test_tracker_match.cpp`、`implRuleState.ts`、`implRuleState.test.mjs`、实现台和文档 | 308/311 测试通过，3 项环境跳过 |
| QA-5 | 测试 | qa-engineer | Beauvoir | 最终后端独立回归 | 已完成 | FAIL：CTest 308/311、Tracker 回归通过；`person_loitering.target_class` 未归一化 `down/fall_down`，取证用例受全局历史污染；`down_class` 文档契约待统一 | 已转 DEV-4 |
| QA-6 | 测试 | qa-engineer | Dalton | 最终前端/文档/集成独立回归 | 已完成 | FAIL：16 组单测/浏览器通过；`human_gathering` 默认值 3/2 不一致，文档 tracker 依赖范围不准确 | 已转 DEV-4 |
| DEV-4 | 研发 | developer | Carver | 修复 QA-5/QA-6：徘徊别名、取证测试隔离、聚集默认值、文档契约 | 已完成 | `person_loitering_rule.cpp`、`test_alert_semantics.cpp`、`test_evidence_recorder.cpp`、`ruleSchema.ts`、`implRuleState.test.mjs`、三份文档；组合测试 74/74、CTest 309/312、前端测试通过 | 最终 QA-7/QA-8 通过 |
| QA-7 | 测试 | qa-engineer | Darwin | 最终后端回归 | 已完成 | PASS：组合测试 73/73、AlertCatalog 6/6、CTest 309/312、取证随机两轮 44/44、API 冒烟通过 | 后端独立验收通过 |
| QA-8 | 测试 | qa-engineer | Tesla | 最终前端/文档回归 | 已完成 | PASS：typecheck、16 组单测、247 模块构建、3 组浏览器测试、9/9 生产工具测试、告警定向 76/76 | 前端/文档独立验收通过 |
| LEAD-2 | 项目主管 | 主会话 | project-lead | 诊断大屏状态闪烁、分派、最终检查 | 已完成 | 定位 `Media.tsx` 瞬时 `waiting`，复核 1400ms 滞回和最终工作区 | 修复完成 |
| DEV-5 | 研发 | developer | Archimedes | 修复 LivePlayer 瞬时等待状态抖动并补浏览器回归 | 已完成 | `Media.tsx` 增加 1400ms `waiting` 滞回；`navigationBrowser.mjs` 覆盖短暂/持续等待；typecheck、16 组单测、构建、3 组浏览器测试通过 | 等待独立 QA-9 |
| QA-9 | 测试 | qa-engineer | Confucius | 独立验证大屏状态稳定性和会话显示回归 | 已完成 | PASS：typecheck、16 组单测、247 模块构建、3 组浏览器测试；状态序列 `LIVE → 连接中 → LIVE`，短暂 waiting 保持 LIVE | 独立验收通过 |

## 验收标准核对

| 验收项 | 结论（PASS/FAIL/BLOCKED/未验证） | 证据 | 备注 |
| --- | --- | --- | --- |
| 9cls 人体与头部别名语义 | PASS | QA-7：`canonicalLabel` 双别名回归、通用 9cls 语义全部通过 | 独立 QA 通过 |
| 失败/跳过/缺失分支不误报空岗 | PASS | QA-7：`test_alert_node.cpp`、`test_alert_semantics.cpp` 与成功空帧复核通过 | 独立 QA 通过 |
| Tracker 跨状态稳定与部分源故障 | PASS | QA-7：Tracker/ByteTrack 12/12；未知人体 35 帧后恢复 ID 不变，成功空帧淘汰轨迹 | 独立 QA 通过 |
| 同帧多告警取证 | PASS | QA-7：按唯一描述隔离，随机顺序两轮 44/44 通过，两告警共享快照 | 独立 QA 通过 |
| 模型能力可达性、动作模式和前端预检查 | PASS | QA-8：`alertCatalog.test.mjs`、`implRuleState.test.mjs`、浏览器规则编辑器测试通过 | 独立 QA 通过 |
| 规则编辑器和实施台创建默认值一致 | PASS | QA-8：`human_gathering` 研发编辑器写入 `[2]`，实施台省略字段由后端默认 2 处理，行为等效 | 独立 QA 通过 |
| 规则依赖与 down_class 文档与实现一致 | PASS | QA-8：三份文档与 tracker 强制依赖、`down_class` 归一化和默认行为一致 | 独立 QA 通过 |
| 后端完整测试 | PASS | QA-7：`ctest` 309 通过、3 环境跳过、0 失败；API 冒烟退出码 0 | 跳过为 `api_smoke`、NVDEC、TensorRT |
| 前端验证 | PASS | QA-8：typecheck、16 组 unit、247 模块 build、三组 browser 测试 | 使用仓库已有 Chromium |
| API 冒烟 | PASS | 临时目录/端口运行 `tests/smoke/api_smoke.sh`，全部实际用例通过 | `logs_impl_pipeline` 因无运行时管线按脚本跳过 |
| GPU 8 路压测与断流恢复 | PASS | `build/check-9cls-gpu.log`、`build/check-9cls-gpu-reconnect.log` | 长时 RSS 稳定性未验证 |
| 实机模型标签与现场误报/漏报 | BLOCKED | 需要实际 agent 与模型加载 | 代码和配置使用 `climbing/fighting`，现场模型标签未核验 |
| 大屏 LIVE/连接中状态稳定 | PASS | QA-9：短暂 waiting 保持 LIVE，1400ms 后持续等待才进入连接中，playing 立即恢复；无定时器泄漏 | 独立验收通过 |

## 阻塞与风险

- GPU 断流短测 71 MiB RSS 增长尚无长测结论，长测需要现场模型与 RTSP 源。
- `climbing/fighting` 已按代码和仓库配置统一，实际模型文件内部标签仍需现场加载确认。
- 9cls 现场误报、漏报、遮挡和触发延迟需要真实录像验收。
- 自动化与独立 QA 已全部 PASS；现场模型标签、长时资源稳定性和真实录像误报/漏报仍为 BLOCKED。
- 大屏状态闪烁修复无剩余阻塞；真实 HLS 网络波动下的表现可在现场继续观察。

## 决策记录

- 2026-12-31 · 保留缺失 `edges` 兼容旧的“无拓扑校验”行为是不成立的：生产构建应把缺失和空边图视为无连接，避免错误授权。
- 2026-12-31 · 新动作规则默认 `model`；用户显式选择 `pose` 并接入姿态/跟踪能力后才走姿态校验。
- 2026-12-31 · Tracker 遇到 `human_unobserved + fresh scene` 时冻结跟踪状态，保留场景框透传，不推进人体轨迹寿命。
- 2026-12-31 · 成功确认无人的空人体源是有效观测，不应被当成未知输入；只有失败、跳过或缺失人体分支才是未知。
