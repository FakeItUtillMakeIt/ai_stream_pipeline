# 媒体面 / AI 面 Phase 1：编码包复用证据 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 evidence 复用 RTMP sink 已经编好的 H.264 包，不再为每路 evidence 开第二个编码器。

**Architecture:** `EncoderBase` 增加可选的 `EncodedFramePacket` 回调；`RTMPSinkNode` 把编码包广播给下游；新增 `evidence_recorder` 节点，维护关键帧对齐的编码包 ring，收到告警后写事件片段 MP4。旧 `evidence` 节点关闭视频录制，只保留快照/VLM/report。

**Tech Stack:** C++17、FFmpeg（libavformat/libavcodec）、GTest、CMake。

**Spec:** `docs/superpowers/specs/2026-12-02-media-ai-plane-design.md`

**Scope:** 这是设计文档 Phase 1 的第一个可交付切片：编码包复用 + evidence。  
`video_encode` / `rtmp_publish` 的物理拆分、角色元数据、NVENC 准入放在后续计划（Phase 1b / Phase 4）。本计划先让 evidence 不再开第二个编码器，并保持现有推流路径兼容。

## Global Constraints

- 每路最多 1 个编码器；evidence 不允许再开编码器。
- 编码包回调必须复制 payload；HAL 的 `EncodedPacket::data` 只在下一次 encode 前有效。
- 证据片段必须以关键帧开头；pre-roll 从最近 IDR 开始。
- 旧 `rtmp_sink` / `evidence` 节点的行为保持不变；新节点 opt-in。
- CPU 单测必须通过，不依赖 GPU/CUDA。
- 不提交 `models/yolov8n/*` 的 LFS 误报修改。

## Review Focus

1. **编码包 buffer 生命周期**：回调里必须深拷贝 payload，否则 ring 里保存的是被下一帧覆盖的地址。
2. **extradata 缺失**：部分编码器可能返回空 SPS/PPS；muxer 必须失败返回，不得写坏 MP4。
3. **pre-roll 没有关键帧**：不能从非 IDR 开始写；应等待/选择最近关键帧，或跳过本次事件。
4. **告警重复/重叠**：post-roll 内重复告警应延长当前片段，不能重复开文件。
5. **录制中 STREAM_END**：必须 flush/trailer，不能留下损坏 MP4。

---

## File Structure

**Create**

- `src/nodes/sink/encoded_packet_muxer.h`
- `src/nodes/sink/encoded_packet_muxer.cpp`
- `src/nodes/evidence/evidence_recorder_node.h`
- `src/nodes/evidence/evidence_recorder_node.cpp`
- `tests/unit/nodes/encoded_test_utils.h`
- `tests/unit/nodes/test_encoder_packet_tap.cpp`
- `tests/unit/nodes/test_encoded_packet_muxer.cpp`
- `tests/unit/nodes/test_evidence_recorder.cpp`

**Modify**

- `include/ai_stream/core/packet.h`
- `tests/unit/core/test_packet.cpp`
- `src/nodes/sink/encoder_base.h`
- `src/nodes/sink/encoder_base.cpp`
- `src/nodes/sink/rtmp_sink.h`
- `src/nodes/sink/rtmp_sink.cpp`
- `src/nodes/evidence/CMakeLists.txt`
- `tests/unit/CMakeLists.txt`
- `docs/api_reference.md`

---

### Task 1: `EncodedFramePacket`

**Files:**
- Modify: `include/ai_stream/core/packet.h`
- Test: `tests/unit/core/test_packet.cpp`

**Interfaces:**
- Produces: `core::PacketType::ENCODED_FRAME`
- Produces: `core::EncodedFramePacket`

```cpp
struct EncodedFramePacket : public BasePacket {
    EncodedFramePacket() { type = PacketType::ENCODED_FRAME; }
    std::vector<uint8_t> data;        // AnnexB payload
    std::vector<uint8_t> extradata;   // SPS/PPS/VPS
    int codec_id = 0;                 // AV_CODEC_ID_H264
    int width = 0;
    int height = 0;
    int time_base_num = 1;
    int time_base_den = 25;
    int64_t pts = 0;
    int64_t dts = 0;
    bool keyframe = false;

    std::shared_ptr<BasePacket> cloneForBranch() const override {
        return std::make_shared<EncodedFramePacket>(*this);
    }
};
```

- [ ] **Step 1: Write the failing test**

Add to `tests/unit/core/test_packet.cpp`:

```cpp
TEST(PacketTest, EncodedFrameCloneKeepsPayloadAndKeyframe) {
    core::EncodedFramePacket p;
    p.data = {1, 2, 3, 4};
    p.extradata = {0x67, 0x42};
    p.codec_id = 27;  // AV_CODEC_ID_H264
    p.width = 1280;
    p.height = 720;
    p.time_base_num = 1;
    p.time_base_den = 25;
    p.pts = 100;
    p.dts = 90;
    p.keyframe = true;
    p.timestamp_ms = 1234;

    auto clone = std::dynamic_pointer_cast<core::EncodedFramePacket>(p.cloneForBranch());
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->type, core::PacketType::ENCODED_FRAME);
    EXPECT_EQ(clone->data, p.data);
    EXPECT_EQ(clone->extradata, p.extradata);
    EXPECT_EQ(clone->pts, 100);
    EXPECT_EQ(clone->dts, 90);
    EXPECT_TRUE(clone->keyframe);
    EXPECT_EQ(clone->timestamp_ms, 1234);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build-check/cpu-final -j"$(nproc)" --target test_core`
Expected: FAIL，`EncodedFramePacket` 不存在。

- [ ] **Step 3: Implement packet type**

在 `PacketType` 末尾追加 `ENCODED_FRAME`（不要插在已有值前面，保持旧值稳定）。  
在 `packet.h` 末尾加入上面的 `EncodedFramePacket` 定义。

- [ ] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build-check/cpu-final -R "PacketTest.EncodedFrameCloneKeepsPayloadAndKeyframe" --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add include/ai_stream/core/packet.h tests/unit/core/test_packet.cpp
git commit -m "feat(core): add encoded frame packet"
```

---

### Task 2: `EncoderBase` 编码包回调

**Files:**
- Modify: `src/nodes/sink/encoder_base.h`
- Modify: `src/nodes/sink/encoder_base.cpp`
- Test: `tests/unit/nodes/test_encoder_packet_tap.cpp`
- Modify: `tests/unit/CMakeLists.txt`

**Interfaces:**
- Produces: `EncoderBase::EncodedPacketCallback`
- Produces: `void EncoderBase::setEncodedPacketCallback(EncodedPacketCallback cb)`
- Produces: `bool EncoderBase::encodeFrame(const uint8_t* data, int width, int height, int step, int64_t pts, int64_t timestamp_ms = 0)`

行为：

- 未设置 callback 时行为不变；
- HAL 和 legacy 两条编码路径都触发 callback；
- callback 在 packet 完成编码后、rescale 前触发；
- `EncodedFramePacket` 深拷贝 payload/extradata；
- `timestamp_ms` 来自输入帧，供 evidence 对齐。

- [ ] **Step 1: Write the failing test**

Create `tests/unit/nodes/test_encoder_packet_tap.cpp`:

```cpp
#include <gtest/gtest.h>
#include "sink/encoder_base.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <vector>

using namespace ai_stream;
using namespace ai_stream::nodes;

TEST(EncoderPacketTap, EmitsCopiedPacketsWithExtradataAndTimestamp) {
    const auto path = std::filesystem::temp_directory_path() / "encoder_tap_test.flv";
    std::filesystem::remove(path);

    RTMPEncoder enc;
    ASSERT_TRUE(enc.init(path.string(), "flv", 64, 64, 500, "libx264"));

    std::vector<core::EncodedFramePacket> taps;
    enc.setEncodedPacketCallback([&](const core::EncodedFramePacket& p) {
        taps.push_back(p);
    });

    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                    static_cast<int>(bgr.step), i,
                                    1000 + i * 40));
    }

    ASSERT_FALSE(taps.empty());
    EXPECT_GT(taps.front().codec_id, 0);
    EXPECT_EQ(taps.front().width, 64);
    EXPECT_EQ(taps.front().height, 64);
    EXPECT_FALSE(taps.front().extradata.empty());
    EXPECT_FALSE(taps.front().data.empty());
    EXPECT_GE(taps.front().timestamp_ms, 1000);
    EXPECT_TRUE(taps.front().keyframe);

    // payload 生命周期：后一帧编码不能覆盖 ring 里保存的内容
    const auto first_payload = taps.front().data;
    for (int i = 5; i < 8; ++i) {
        ASSERT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                    static_cast<int>(bgr.step), i,
                                    1000 + i * 40));
    }
    EXPECT_EQ(taps.front().data, first_payload);
    enc.flush();
    enc.close();
}

TEST(EncoderPacketTap, NoCallbackNoTap) {
    const auto path = std::filesystem::temp_directory_path() / "encoder_tap_none.flv";
    std::filesystem::remove(path);
    RTMPEncoder enc;
    ASSERT_TRUE(enc.init(path.string(), "flv", 64, 64, 500, "libx264"));
    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 255, 0));
    EXPECT_TRUE(enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                                static_cast<int>(bgr.step), 0, 1000));
    enc.close();
}
```

Add `nodes/test_encoder_packet_tap.cpp` to the `test_nodes` target in `tests/unit/CMakeLists.txt`.

同时创建共享测试 helper `tests/unit/nodes/encoded_test_utils.h`（Task 3/4 复用）：

```cpp
#pragma once
#include "sink/encoder_base.h"
#include "ai_stream/core/packet.h"
#include <opencv2/opencv.hpp>
#include <vector>

inline std::vector<ai_stream::core::EncodedFramePacket> makeTestEncodedPackets(
        const std::string& flv, int frames = 20) {
    using namespace ai_stream;
    nodes::RTMPEncoder enc;
    std::vector<core::EncodedFramePacket> out;
    if (!enc.init(flv, "flv", 64, 64, 500, "libx264")) return out;
    enc.setEncodedPacketCallback([&](const core::EncodedFramePacket& p) {
        out.push_back(p);
    });
    cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
    for (int i = 0; i < frames; ++i) {
        enc.encodeFrame(bgr.data, bgr.cols, bgr.rows,
                        static_cast<int>(bgr.step), i, 1000 + i * 40);
    }
    enc.flush();
    enc.close();
    return out;
}

inline std::shared_ptr<ai_stream::core::InferenceResultPacket> makeTestAlert(int64_t ts) {
    using namespace ai_stream;
    auto p = std::make_shared<core::InferenceResultPacket>();
    p->timestamp_ms = ts;
    rules::AlertResult a;
    a.rule_name = "test";
    p->alert_result.push_back(a);
    return p;
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build-check/cpu-final -j"$(nproc)" --target test_nodes`
Expected: FAIL，`setEncodedPacketCallback` 不存在。

- [ ] **Step 3: Implement callback and signature**

在 `encoder_base.h`：

```cpp
#include "ai_stream/core/packet.h"
#include <functional>

using EncodedPacketCallback = std::function<void(const core::EncodedFramePacket&)>;

void setEncodedPacketCallback(EncodedPacketCallback cb);
```

在 `encoder_base.cpp`：

- `encodeFrame(..., int64_t pts, int64_t timestamp_ms)` 记录 `encode_timestamp_ms_`；
- 新增 `emitEncodedTap(const uint8_t* data, size_t size, int64_t pts, int64_t dts,
  bool keyframe, AVRational tb)`：
  - 若没有 callback，直接返回；
  - 构造 `core::EncodedFramePacket`，复制 payload；
  - extradata 优先取 `hal_encoder_->getExtradata()`，否则取 `codec_ctx_->extradata`；
  - 填 `codec_id/width/height/time_base/pts/dts/keyframe/timestamp_ms`；
  - 调用 callback。
- 在 HAL `muxPackets` 里，每个 `hal::EncodedPacket` 在 `av_packet_rescale_ts` 之前调用 `emitEncodedTap`；
- 在 `encodeLegacy` 的 `avcodec_receive_packet` 循环里，同样在 rescale 前调用；
- 现有调用方无需修改（`timestamp_ms` 默认 0）。

- [ ] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build-check/cpu-final -R "EncoderPacketTap" --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/sink/encoder_base.h src/nodes/sink/encoder_base.cpp tests/unit/nodes/test_encoder_packet_tap.cpp tests/unit/CMakeLists.txt
git commit -m "feat(sink): expose encoded frame tap"
```

---

### Task 3: `EncodedPacketMuxer`

**Files:**
- Create: `src/nodes/sink/encoded_packet_muxer.h`
- Create: `src/nodes/sink/encoded_packet_muxer.cpp`
- Modify: `src/nodes/CMakeLists.txt`
- Test: `tests/unit/nodes/test_encoded_packet_muxer.cpp`
- Modify: `tests/unit/CMakeLists.txt`

**Interfaces:**
- Produces: `nodes::EncodedPacketMuxer`
- `bool open(const std::string& url, const std::string& format, const core::EncodedFramePacket& first)`
- `bool write(const core::EncodedFramePacket& packet)`
- `void close()`
- `bool isOpen() const`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/nodes/test_encoded_packet_muxer.cpp`:

```cpp
#include <gtest/gtest.h>
#include "sink/encoded_packet_muxer.h"
#include "encoded_test_utils.h"
#include <filesystem>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
}

using namespace ai_stream;
using namespace ai_stream::nodes;

TEST(EncodedPacketMuxer, WritesPlayableMp4) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto flv = (dir / "muxer_src.flv").string();
    const auto mp4 = (dir / "muxer_out.mp4").string();
    std::filesystem::remove(flv);
    std::filesystem::remove(mp4);

    auto packets = makeTestEncodedPackets(flv);
    ASSERT_FALSE(packets.empty());

    EncodedPacketMuxer muxer;
    ASSERT_TRUE(muxer.open(mp4, "mp4", packets.front()));
    for (const auto& p : packets) ASSERT_TRUE(muxer.write(p));
    muxer.close();

    AVFormatContext* in = nullptr;
    ASSERT_EQ(avformat_open_input(&in, mp4.c_str(), nullptr, nullptr), 0);
    ASSERT_EQ(avformat_find_stream_info(in, nullptr), 0);
    ASSERT_GE(in->nb_streams, 1u);
    EXPECT_EQ(in->streams[0]->codecpar->codec_id, AV_CODEC_ID_H264);
    EXPECT_EQ(in->streams[0]->codecpar->width, 64);
    EXPECT_EQ(in->streams[0]->codecpar->height, 64);
    avformat_close_input(&in);
}

TEST(EncodedPacketMuxer, RejectsMissingExtradata) {
    core::EncodedFramePacket p;
    p.codec_id = 27;
    p.width = 64;
    p.height = 64;
    p.keyframe = true;
    p.data = {0, 0, 0, 1, 0x65};
    EncodedPacketMuxer muxer;
    EXPECT_FALSE(muxer.open("/tmp/bad.mp4", "mp4", p));
    muxer.close();
}
```

Add `nodes/test_encoded_packet_muxer.cpp` to `test_nodes`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build-check/cpu-final -j"$(nproc)" --target test_nodes`
Expected: FAIL，`EncodedPacketMuxer` 不存在。

- [ ] **Step 3: Implement `EncodedPacketMuxer`**

实现要点：

- `open`：
  - `avformat_alloc_output_context2(&fmt_ctx_, nullptr, format.c_str(), url.c_str())`；
  - `avformat_new_stream`；
  - 从 `first` 填 `codecpar`：`codec_type=VIDEO`、`codec_id`、`width`、`height`、`format=AV_PIX_FMT_YUV420P`、复制 `extradata`；
  - `stream->time_base = {first.time_base_num, first.time_base_den}`；
  - `avio_open`（若 `!AVFMT_NOFILE`）；
  - `avformat_write_header`；
  - 若 `extradata` 为空，返回 `false`。
- `write`：
  - `av_packet_alloc` + `av_new_packet` + `memcpy`；
  - `pkt->pts=packet.pts`、`dts=packet.dts`、`stream_index=0`；
  - `pkt->flags |= AV_PKT_FLAG_KEY`（若 keyframe）；
  - `av_interleaved_write_frame`。
- `close`：`av_write_trailer`、`avio_closep`、`avformat_free_context`。

把 `sink/encoded_packet_muxer.cpp` 加入 `NODES_SOURCES`。

- [ ] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build-check/cpu-final -R "EncodedPacketMuxer" --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/sink/encoded_packet_muxer.h src/nodes/sink/encoded_packet_muxer.cpp src/nodes/CMakeLists.txt tests/unit/nodes/test_encoded_packet_muxer.cpp tests/unit/CMakeLists.txt
git commit -m "feat(sink): mux pre-encoded packets"
```

---

### Task 4: `EvidenceRecorderNode`

**Files:**
- Create: `src/nodes/evidence/evidence_recorder_node.h`
- Create: `src/nodes/evidence/evidence_recorder_node.cpp`
- Modify: `src/nodes/evidence/CMakeLists.txt`
- Test: `tests/unit/nodes/test_evidence_recorder.cpp`
- Modify: `tests/unit/CMakeLists.txt`

**Interfaces:**
- Node type: `evidence_recorder`
- Params:
  ```json
  {
    "output_dir": "./evidence_event",
    "ring_seconds": 8,
    "pre_seconds": 1,
    "post_seconds": 2,
    "filename_prefix": "event"
  }
  ```
- Consumes: `ENCODED_FRAME`、`META_DATA`（含 `alert_result`）
- Produces: 事件片段 MP4

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/nodes/test_evidence_recorder.cpp` with four tests. 使用 Task 2/3 的 helper 生成编码包。

```cpp
#include <gtest/gtest.h>
#include "evidence/evidence_recorder_node.h"
#include "encoded_test_utils.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <thread>

using namespace ai_stream;
using namespace ai_stream::nodes;

static void pushStreamEnd(const std::shared_ptr<EvidenceRecorderNode>& rec) {
    auto end = std::make_shared<core::BasePacket>();
    end->type = core::PacketType::STREAM_END;
    rec->pushData(end);
}

TEST(EvidenceRecorder, StartsAtKeyframeAndWritesPreRoll) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_test";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 100);
    ASSERT_FALSE(packets.empty());

    auto rec = std::make_shared<EvidenceRecorderNode>();
    nlohmann::json params = {
        {"output_dir", dir.string()},
        {"ring_seconds", 8},
        {"pre_seconds", 1},
        {"post_seconds", 0.5},
        {"filename_prefix", "clip"},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());

    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    rec->pushData(makeTestAlert(3000));
    pushStreamEnd(rec);
    rec->stop();

    bool found = false;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") found = true;
    }
    EXPECT_TRUE(found);
}

TEST(EvidenceRecorder, ExtendsOverlappingAlert) {
    // 同一路两个 alert 在 post-roll 内；期望目录中只有一个 mp4
    // 断言 files.size() == 1
}

TEST(EvidenceRecorder, StreamEndClosesActiveRecording) {
    // 推 alert + encoded frame 后 STREAM_END
    // 断言 mp4 存在，且 avformat_open_input/find_stream_info 成功
}

TEST(EvidenceRecorder, SkipsWhenNoKeyframeInRing) {
    auto dir = std::filesystem::temp_directory_path() / "evid_rec_nokey";
    std::filesystem::remove_all(dir);
    auto packets = makeTestEncodedPackets((dir / "src.flv").string(), 20);
    for (auto& p : packets) p.keyframe = false;

    auto rec = std::make_shared<EvidenceRecorderNode>();
    nlohmann::json params = {
        {"output_dir", dir.string()}, {"ring_seconds", 8},
        {"pre_seconds", 1}, {"post_seconds", 0.5},
        {"queue", {{"capacity", 256}}}
    };
    ASSERT_TRUE(rec->configure("rec", params));
    ASSERT_TRUE(rec->start());
    for (const auto& p : packets) rec->pushData(std::make_shared<core::EncodedFramePacket>(p));
    rec->pushData(makeTestAlert(2000));
    pushStreamEnd(rec);
    rec->stop();

    int mp4_count = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".mp4") mp4_count++;
    }
    EXPECT_EQ(mp4_count, 0);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build-check/cpu-final -j"$(nproc)" --target test_nodes`
Expected: FAIL，`EvidenceRecorderNode` 不存在。

- [ ] **Step 3: Implement node**

核心逻辑：

```cpp
class EvidenceRecorderNode : public core::QueuedNode<core::Node> {
public:
    EvidenceRecorderNode();
    ~EvidenceRecorderNode() override;
protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;
private:
    void onEncoded(std::shared_ptr<core::EncodedFramePacket> pkt);
    void onAlert(std::shared_ptr<core::InferenceResultPacket> pkt);
    void trimRing(int64_t now_ms);
    bool startClip(int64_t event_ms);
    void finishClip();
    // ...
};
```

规则：

- `ENCODED_FRAME`：
  - push 到 `std::deque<std::shared_ptr<core::EncodedFramePacket>> ring_`；
  - 删除 `timestamp_ms < now - ring_seconds*1000` 的旧包；
  - 若正在录制，写包并检查 post-roll。
- `META_DATA` 且 `!alert_result.empty()`：
  - 若未录制：`startClip(pkt->timestamp_ms)`；
  - 若已录制：更新 `last_event_ms_`；
  - 广播 `META_DATA`，保持下游 VLM/report 可用。
- `startClip`：
  - `target = event_ms - pre_seconds*1000`；
  - 在 ring 中找 `keyframe && timestamp_ms <= target` 的最后一个包（保证 pre-roll 覆盖）；
  - 若没有，找 `keyframe && timestamp_ms > target` 的第一个包（从下一个 IDR 开始，pre-roll 会变短）；
  - 若仍没有，返回 false（不生成文件）；
  - 用该包 `open` `EncodedPacketMuxer`；
  - 从该包开始写入 ring 中所有包；
  - 设置 `recording_=true`、`last_event_ms_=event_ms`。
- `finishClip`：close muxer，`recording_=false`。
- `STREAM_END`：`finishClip()`，广播后返回。
- 文件名：`<prefix>_<stream_id>_<event_ms>.mp4`，目录不存在则创建。
- `onShutdown`：`finishClip()`。

在文件末尾注册节点：

```cpp
REGISTER_NODE("evidence_recorder", EvidenceRecorderNode)
```

把 `evidence_recorder_node.cpp` 加入 `EVIDENCE_SOURCES`。

- [ ] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build-check/cpu-final -R "EvidenceRecorder" --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/evidence/evidence_recorder_node.h src/nodes/evidence/evidence_recorder_node.cpp src/nodes/evidence/CMakeLists.txt tests/unit/nodes/test_evidence_recorder.cpp tests/unit/CMakeLists.txt
git commit -m "feat(evidence): record clips from encoded packets"
```

---

### Task 5: `RTMPSinkNode` 广播编码包 + 端到端

**Files:**
- Modify: `src/nodes/sink/rtmp_sink.h`
- Modify: `src/nodes/sink/rtmp_sink.cpp`
- Test: `tests/unit/nodes/test_evidence_recorder.cpp`（新增端到端用例）

**Interfaces:**
- Produces: `RTMPSinkNode` 向下游广播 `core::EncodedFramePacket`
- Consumes: `EncoderBase::setEncodedPacketCallback`

- [ ] **Step 1: Write the failing test**

在 `test_evidence_recorder.cpp` 增加：

```cpp
TEST(EvidenceRecorder, SinkAndRecorderShareOneEncode) {
    // 构造 RTMPSinkNode + CollectNode/EvidenceRecorderNode
    // sink 输出到临时 .flv；recorder 输出到临时目录
    // push 若干帧 + alert
    // 期望：.flv 和 .mp4 都存在；recorder 收到的 encoded packet 数 > 0
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build-check/cpu-final -R "EvidenceRecorder.SinkAndRecorderShareOneEncode" --output-on-failure`
Expected: FAIL，sink 没有广播 encoded packet。

- [ ] **Step 3: Implement tap in sink**

在 `RTMPSinkNode::initEncoder` 中：

```cpp
encoder_->setEncodedPacketCallback([this](const core::EncodedFramePacket& pkt) {
    auto out = std::make_shared<core::EncodedFramePacket>(pkt);
    broadcast(out);
});
```

在 `processPacket` 中把帧时间戳传下去：

```cpp
encoder_->encodeFrame(frame->mat->data, frame->mat->cols, frame->mat->rows,
                      frame->mat->step, next_pts_++, frame->timestamp_ms);
```

注意：

- STREAM_END 仍然只广播 STREAM_END；
- 原 DECODED_FRAME 不广播，下游只看到 ENCODED_FRAME；
- 没有下游时 `broadcast` 是 no-op，不增加编码开销。

- [ ] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build-check/cpu-final -R "EvidenceRecorder" --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/sink/rtmp_sink.h src/nodes/sink/rtmp_sink.cpp tests/unit/nodes/test_evidence_recorder.cpp
git commit -m "feat(sink): broadcast encoded packets for evidence"
```

---

### Task 6: 文档 + 回归

**Files:**
- Modify: `docs/api_reference.md`

- [ ] **Step 1: 文档**

在节点表加入：

- `video_encode`（后续阶段，先不实现）
- `evidence_recorder`：消费 `ENCODED_FRAME` + `META_DATA`，事件片段 MP4，不再二次编码。

在环境/配置说明中加入：

```json
{
  "type": "evidence_recorder",
  "params": {
    "output_dir": "./evidence_event",
    "ring_seconds": 8,
    "pre_seconds": 1,
    "post_seconds": 2
  }
}
```

并说明旧 `evidence` 节点在新图中应设置 `video.enabled=false`，只保留快照/VLM/report。

- [ ] **Step 2: 全量回归**

Run:

```bash
cmake --build build-check/cpu-final -j"$(nproc)"
ctest --test-dir build-check/cpu-final --output-on-failure
```

Expected: 全部通过。

- [ ] **Step 3: Commit**

```bash
git add docs/api_reference.md
git commit -m "docs: document evidence packet reuse"
```

---

## Self-Review

**Spec coverage（Phase 1 范围）**

- 编码一次、evidence 复用编码包：Task 2/3/4/5。
- 事件片段与推流一致：Task 4 使用同一编码包；分辨率/码率/OSD 天然一致。
- 关键帧对齐：Task 4。
- 旧 evidence 只做快照：Task 6 文档 + 配置；代码无需改。
- 旧 rtmp_sink 兼容：Task 5 只增加可选广播，不改变编码/推流行为。
- NVENC 会话不再翻倍：Task 5 后 evidence 不创建编码器。

**未覆盖（后续计划）**

- `video_encode` / `rtmp_publish` 物理拆分：本计划先用 sink 广播编码包；拆分放到 Phase 1b。
- 多输入端口 `latest_overlay_merge`：Phase 3。
- `ai_sampler` 前移：Phase 2。
- 角色调度/准入：Phase 4。

**类型一致性**

- `EncodedFramePacket` 在 Task 1 定义，Task 2/3/4/5 使用。
- `EncoderBase::setEncodedPacketCallback` 在 Task 2 定义，Task 5 使用。
- `EncodedPacketMuxer` 在 Task 3 定义，Task 4 使用。

**Review Focus 对应测试**

1. buffer 生命周期：Task 2 `EmitsCopiedPacketsWithExtradataAndTimestamp`。
2. extradata 缺失：Task 3 `RejectsMissingExtradata`。
3. 无关键帧：Task 4 `SkipsWhenNoKeyframeInRing`。
4. 重叠告警：Task 4 `ExtendsOverlappingAlert`。
5. STREAM_END：Task 4 `StreamEndClosesActiveRecording`。

---

## Post-review corrections (2026-12-02)

Whole-branch review found the original Task 4 event contract and filename rules
were unsafe. These corrections are now part of the implementation and tests:

- **Event trigger:** inspect `alert_result[*].alert_events`, not the outer
  vector. Start on `ALERT_STATUS_OCCUR`; extend on `ALERT_STATUS_LAST` while
  recording; ignore empty `alert_events`, failed rules, and
  `inference_skipped` cached results.
- **Filename:** include wall-clock time in addition to event/source timestamp,
  and add a numeric suffix if the path already exists. Source timestamps reset
  across restarts and reconnects and must not overwrite evidence.
- **MP4 timeline:** `EncodedPacketMuxer` subtracts the first packet's DTS/PTS
  base so evidence clips start near zero instead of inheriting encoder uptime.
- **Ring safety:** cap the ring by packet count (`max_ring_packets`, default
  1024), normalize zero/non-monotonic timestamps, and close stale clips from
  `onIdle` if the media plane stalls.
- **Failure behavior:** a clip open/write failure disables the recorder for that
  stream, removes the partial file, and leaves live streaming untouched.
- **Evidence discovery:** `evidence_recorder.output_dir` is registered in
  `extractMeta` and scoped with `evidenceSubdir`, so clips appear in the
  evidence API alongside old evidence.
- **Sink tap:** only install the encoded-packet callback when an evidence
  downstream exists; flush the encoder before broadcasting `STREAM_END`.
- **Muxer:** request `movflags=faststart` and remove the partial file if header
  writing fails.

The reviewer's remaining deferred items are recorded in the execution ledger.

### Follow-up completion (2026-12-03)

- `evidence_recorder` now starts `VideoRollover` with configurable
  `retention_hours` / `check_interval_min`; `0` disables cleanup.
- Evidence filenames use the legacy UI-compatible
  `<alert_name>_YYYYMMDD_HHMMSS_mmm.mp4` format; collisions advance the
  timestamp by 1ms instead of adding a suffix that would break the parser.
- `evidence_recorder.output_dir` and retention are registered in
  `ApiServer::extractMeta`.
- Pipeline editor schema now exposes `evidence_recorder` fields.
- Added tests for UI filename compatibility, retention cleanup, and FLV muxing;
  the muxer reuses one `AVPacket`.
