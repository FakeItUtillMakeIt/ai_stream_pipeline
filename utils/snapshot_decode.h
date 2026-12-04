#pragma once

#include "ai_stream/core/packet.h"
#include <deque>
#include <memory>
#include <string>

namespace ai_stream {
namespace utils {

/**
 * @brief 从编码包环一次性解码出事件时刻画面并存 JPEG（证据快照用）。
 *
 * 取 ring 中 ≤ target_ts_ms 的最近关键帧为起点，解码推进到 ≤ target
 * 的最后一个包，末帧转 BGR 写 JPEG。每告警调用一次，非逐帧。
 * 空环/无关键帧/解码失败返回 false 并填 err，不抛异常。
 */
bool snapshotFromEncodedRing(
    const std::deque<std::shared_ptr<core::EncodedFramePacket>>& ring,
    int64_t target_ts_ms,
    const std::string& out_path,
    int quality,
    std::string& err);

} // namespace utils
} // namespace ai_stream
