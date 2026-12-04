# Phase 2：AI Sampler 前移 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** 在 preprocess 之前决定“本帧是否做 AI 推理”，把调度门控从 detection 节点前移，避免被跳过帧做无谓的 resize/normalize。

**Architecture:** 新增 `ai_sampler` 节点，读取 detection 节点的 scheduler 目标并写 `VideoFramePacket.ai_sample_decided/ai_sample`。`resize_normalize` 对已决定跳过的 CPU BGR 帧直接透传；`detection_infer` 对有决策的帧直接使用该标志，不再重复调用 scheduler。GPU NV12 帧仍需 preprocess 生成媒体 BGR，真正的 preprocess 旁路留到 Phase 3 双平面。

**Spec:** `docs/superpowers/specs/2026-12-02-media-ai-plane-design.md`（Phase 2）

## Global Constraints

- 视频主链路帧数不能减少；sampler 只标记，不丢帧。
- 旧图没有 `ai_sampler` 时，detection 继续使用原有 scheduler 门控。
- 同一帧不能重复调用 `InferenceScheduler::shouldRun`。
- 现有 144 个单测保持通过。

---

### Task 1: `VideoFramePacket` AI 采样标志

**Files:**
- Modify: `include/ai_stream/core/packet.h`
- Test: `tests/unit/core/test_packet.cpp`

- [ ] Add `bool ai_sample_decided = false; bool ai_sample = true;` to `VideoFramePacket`.
- [ ] Test clone preserves both flags.
- [ ] Run test, commit.

### Task 2: `AiSamplerNode`

**Files:**
- Create: `src/nodes/preprocess/ai_sampler.h/.cpp`
- Modify: `src/nodes/CMakeLists.txt`
- Test: `tests/unit/nodes/test_ai_sampler.cpp`
- Modify: `tests/unit/CMakeLists.txt`

**Interfaces:**
- Node type `ai_sampler`; params `detector_node` (default `infer_yolov8`), `enabled` (default true).
- For each `DECODED_FRAME`: if enabled and detector_node non-empty, set
  `ai_sample_decided=true`, `ai_sample = InferenceScheduler::shouldRun(pipelineId(), detector_node, timestamp_ms)`;
  always broadcast the frame.

- [ ] Test: register a scheduler node with `max_fps=5`, push 10 frames at 40ms, assert all frames forwarded, sampled count ~2, decided=true.
- [ ] Implement node + registration.
- [ ] Run test, commit.

### Task 3: `resize_normalize` 跳过已决定帧

**Files:**
- Modify: `src/nodes/preprocess/resize_normalize.cpp`
- Test: `tests/unit/nodes/test_ai_sampler.cpp`

- [ ] Test: CPU BGR 128x128 frame with `ai_sample_decided=true, ai_sample=false`; output stays 128x128 (no resize to 640) and is forwarded.
- [ ] Test: sampled frame still resizes to 640.
- [ ] Implement early pass-through when `!ai_sample` and a media-usable buffer exists (`source_mat`/`mat`/`d_bgr_ptr`).
- [ ] Run tests, commit.

### Task 4: `detection_infer` 使用决策标志

**Files:**
- Modify: `src/nodes/infer/detection_infer.cpp`
- Test: `tests/unit/nodes/test_detection_scheduler.cpp`

- [ ] Test: frame with `ai_sample_decided=true, ai_sample=false` is skipped even when scheduler would run; a decided-true frame is inferred; legacy frames still use scheduler.
- [ ] Implement per-frame branch: if decided use flag; else scheduler/legacy.
- [ ] Run tests, commit.

### Task 5: schema + docs + regression

**Files:**
- Modify: `web/pipeline-editor/src/schema/nodeSchema.ts`
- Modify: `docs/api_reference.md`

- [ ] Add `ai_sampler` schema (preprocess category, detector_node, enabled).
- [ ] Document graph order `decode → ai_sampler → preprocess → detect` and the GPU NV12 limitation.
- [ ] Run full C++ suite, frontend tsc/build/test:unit.
- [ ] Commit.

---

## Completion note (2026-12-03)

All tasks implemented and tested. The sampler marks frames without dropping
them. CPU BGR frames skip resize/normalize when `ai_sample=false`; GPU NV12
frames still run preprocess for media BGR. Full preprocess bypass remains a
Phase 3 dual-plane task.
