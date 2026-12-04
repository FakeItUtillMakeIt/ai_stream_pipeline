#include "utils/snapshot_decode.h"

#include <algorithm>

#include <opencv2/opencv.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}

namespace ai_stream {
namespace utils {

bool snapshotFromEncodedRing(
        const std::deque<std::shared_ptr<core::EncodedFramePacket>>& ring,
        int64_t target_ts_ms,
        const std::string& out_path,
        int quality,
        std::string& err) {
    if (ring.empty()) { err = "empty ring"; return false; }

    // 回放/缓存告警的 detect_ms 可能早于 ring 窗口（AlertNode 跳帧回放，
    // 原始事件帧已出环不可恢复）：取环内最新帧=告警被处理的时刻（此时
    // 推理与告警 OSD 已活跃）；晚于环尾 likewise 取最新。
    const int64_t target = target_ts_ms < ring.front()->timestamp_ms
        ? ring.back()->timestamp_ms
        : std::min(target_ts_ms, ring.back()->timestamp_ms);
    // 起点：≤ target 的最近关键帧；GOP 大于 ring 窗口时回退环内第一个
    // 关键帧（与 startClip pre-roll 回退一致）；终点：≤ target 的最后包。
    int start = -1;
    int end = -1;
    for (int i = 0; i < static_cast<int>(ring.size()); ++i) {
        if (ring[i]->timestamp_ms > target) break;
        end = i;
        if (ring[i]->keyframe) start = i;
    }
    if (start < 0) {
        for (int i = 0; i < static_cast<int>(ring.size()); ++i) {
            if (ring[i]->keyframe) { start = i; break; }
        }
    }
    if (start < 0) { err = "no keyframe in ring"; return false; }
    if (end < start) end = start;

    const auto& first = ring[static_cast<size_t>(start)];
    const AVCodec* codec = avcodec_find_decoder(static_cast<AVCodecID>(first->codec_id));
    if (!codec) { err = "decoder not found"; return false; }

    AVCodecContext* ctx = avcodec_alloc_context3(codec);
    if (!ctx) { err = "alloc context failed"; return false; }
    if (!first->extradata.empty()) {
        ctx->extradata = static_cast<uint8_t*>(
            av_mallocz(first->extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (ctx->extradata) {
            memcpy(ctx->extradata, first->extradata.data(), first->extradata.size());
            ctx->extradata_size = static_cast<int>(first->extradata.size());
        }
    }
    if (avcodec_open2(ctx, codec, nullptr) < 0) {
        avcodec_free_context(&ctx);
        err = "open decoder failed";
        return false;
    }

    AVFrame* frame = av_frame_alloc();
    AVFrame* last = av_frame_alloc();
    AVPacket* pkt = av_packet_alloc();
    bool have_frame = false;
    bool decode_ok = true;

    auto drain = [&]() {
        while (avcodec_receive_frame(ctx, frame) == 0) {
            av_frame_unref(last);
            av_frame_move_ref(last, frame);
            have_frame = true;
        }
    };

    for (int i = start; i <= end && decode_ok; ++i) {
        const auto& p = ring[static_cast<size_t>(i)];
        av_packet_unref(pkt);
        pkt->data = const_cast<uint8_t*>(p->data.data());
        pkt->size = static_cast<int>(p->data.size());
        pkt->pts = p->pts;
        pkt->dts = p->dts;
        pkt->flags = p->keyframe ? AV_PKT_FLAG_KEY : 0;
        if (avcodec_send_packet(ctx, pkt) < 0) { decode_ok = false; break; }
        drain();
    }
    if (decode_ok) {
        avcodec_send_packet(ctx, nullptr);  // flush 缓冲帧
        drain();
    }

    bool ok = false;
    if (decode_ok && have_frame && last->width > 0 && last->height > 0) {
        SwsContext* sws = sws_getContext(
            last->width, last->height, static_cast<AVPixelFormat>(last->format),
            last->width, last->height, AV_PIX_FMT_BGR24,
            SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (sws) {
            cv::Mat bgr(last->height, last->width, CV_8UC3);
            uint8_t* dst[4] = { bgr.data, nullptr, nullptr, nullptr };
            int dst_stride[4] = { static_cast<int>(bgr.step), 0, 0, 0 };
            if (sws_scale(sws, last->data, last->linesize, 0, last->height,
                          dst, dst_stride) == last->height) {
                ok = cv::imwrite(out_path, bgr,
                                 { cv::IMWRITE_JPEG_QUALITY, quality });
                if (!ok) err = "imwrite failed";
            } else {
                err = "sws_scale failed";
            }
            sws_freeContext(sws);
        } else {
            err = "sws_getContext failed";
        }
    } else if (!decode_ok) {
        err = "decode failed";
    } else {
        err = "no frame decoded";
    }

    av_packet_free(&pkt);
    av_frame_free(&frame);
    av_frame_free(&last);
    avcodec_free_context(&ctx);
    return ok;
}

} // namespace utils
} // namespace ai_stream
