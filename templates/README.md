# 模板配置（版本化副本）

运行时模板目录为 `build/api_state/templates/`（服务 templatesDir）。
本目录是其版本化副本：修改模板后请同步两处（或从本目录复制到运行时目录）。

2026-12-04 更新：
- 全部模板迁移双平面架构：decode(NVDEC NV12) → media_color → frame_tee
  → { ai_sampler → preprocess → detect … → overlay_publish → merge } /
  { merge → draw → sink }；evidence 节点替换为 evidence_recorder
  （快照默认开、delay_frames=3、统一 ./evidence 布局）。
- template1/template1_2 移除 child_near_boundary 规则（9cls 模型无
  child/boundary 类，属存量无效绑定）。
- 退役 fusion_pipeline_v1 / alert_pipeline_v5（4cls scene 模型资产缺失）。
