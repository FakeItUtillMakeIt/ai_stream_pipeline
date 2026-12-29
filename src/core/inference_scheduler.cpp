// src/core/inference_scheduler.cpp
#include "ai_stream/core/inference_scheduler.h"
#include "utils/time_util.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace ai_stream {
namespace core {

namespace {

int envInt(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
        return fallback;
    }
}

double clampFps(double value, int min_fps, int max_fps) {
    if (value < min_fps) value = min_fps;
    if (max_fps > 0 && value > max_fps) value = max_fps;
    return value;
}

int batchWarmupMs() {
    return std::max(0, envInt("AI_STREAM_BATCH_WARMUP_MS", 10000));
}

} // namespace

InferenceScheduler& InferenceScheduler::instance() {
    static InferenceScheduler scheduler;
    return scheduler;
}

void InferenceScheduler::registerNode(const std::string& pipeline_id,
                                      const std::string& node_id,
                                      int min_fps, int max_fps, int priority,
                                      bool batched, const std::string& worker_key,
                                      const std::string& role) {
    std::lock_guard<std::mutex> lock(mutex_);
    NodeKey key{pipeline_id, node_id};
    auto& st = nodes_[key];
    st.min_fps = std::max(1, min_fps);
    st.max_fps = std::max(0, max_fps);
    st.priority = std::clamp(priority, 0, 2);
    st.batched = batched;
    st.worker_key = worker_key;
    if (role == "analyze" || role == "record" || role == "stream") {
        st.role = role;
    } else {
        st.role = "stream";
    }
    st.registered_ms = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
    if (st.target_fps > 0.0) {
        st.target_fps = clampFps(st.target_fps, st.min_fps, st.max_fps);
    }
    // batched 节点在首个 tick 之前没有 worker 容量数据。若此时 target=0，
    // 多路会同时按源帧率满速提交，瞬间把共享 worker 队列和显存打满，
    // 超过 4 路时先保守启动，预热结束后再按容量调整。
    if (st.batched) {
        int clients = 0;
        for (const auto& [k, other] : nodes_) {
            if (other.batched && other.worker_key == worker_key) clients++;
        }
        if (clients > 4) {
            // 冷启动先按 2 FPS 跑，避免编码器/解码器初始化期间把 worker
            // 队列和显存瞬时打满；tick 完成 warmup 后再升到 min_fps。
            const int warmup_ms = batchWarmupMs();
            for (auto& [k, other] : nodes_) {
                if (!other.batched || other.worker_key != worker_key) continue;
                const bool warming = st.registered_ms >= other.registered_ms &&
                    st.registered_ms - other.registered_ms < warmup_ms;
                const int boot_fps = warming ? std::min(2, other.min_fps) : other.min_fps;
                if (other.target_fps <= 0.0 || (warming && other.target_fps > boot_fps))
                    other.target_fps = clampFps(boot_fps, 1, other.max_fps);
            }
        }
    }
}

void InferenceScheduler::setBatchedCapacity(const std::string& worker_key,
                                            double capacity_fps,
                                            int active_clients) {
    if (worker_key.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto& cap = batch_capacity_[worker_key];
    cap.capacity_fps = std::max(0.0, capacity_fps);
    cap.active_clients = std::max(0, active_clients);
    cap.updated_ms = static_cast<int64_t>(utils::TimeUtil::currentTimeMs());
}

void InferenceScheduler::unregisterNode(const std::string& pipeline_id,
                                        const std::string& node_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto node = nodes_.extract(NodeKey{pipeline_id, node_id});
    if (node.empty() || !node.mapped().batched) return;
    const auto& key = node.mapped().worker_key;
    // 最后一条路退出后，同名 worker 再启动时不能继承旧的容量和活跃路数。
    if (std::none_of(nodes_.begin(), nodes_.end(), [&](const auto& entry) {
            return entry.second.batched && entry.second.worker_key == key;
        })) {
        batch_capacity_.erase(key);
    }
}

bool InferenceScheduler::shouldRun(const std::string& pipeline_id,
                                   const std::string& node_id, int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nodes_.find(NodeKey{pipeline_id, node_id});
    if (it == nodes_.end()) return true;

    auto& st = it->second;
    const bool first = st.infer_count == 0;
    const bool backward = !first && now_ms < st.last_seen_ms;
    const bool jumped = !first && !backward && now_ms - st.last_seen_ms > 5000;
    st.last_seen_ms = now_ms;
    if (st.target_fps <= 0.0) {
        st.late_ms = 0.0;
        st.last_run_ms = now_ms;
        st.infer_count++;
        return true;
    }

    const double interval_ms = 1000.0 / st.target_fps;
    // 时钟异常按相邻输入判断；长时间未执行推理可能只是预算低，不能绕过限频。
    if (first || backward || jumped) {
        st.stale_count++;
        if (backward) st.backward_count++;
        if (jumped) st.jump_count++;
    }
    // 保留帧间量化误差，例如 25 FPS 输入采样到 2 FPS 时交替等待 13 和 12 帧。
    // 最多补偿半个周期，断流或错过整个周期时重新起算，不积攒补帧额度。
    const double elapsed = static_cast<double>(now_ms) - static_cast<double>(st.last_run_ms);
    const double due = interval_ms - std::min(st.late_ms, interval_ms * 0.5);
    if (first || backward || elapsed >= due) {
        st.late_ms = first || backward || jumped || elapsed >= due + interval_ms
            ? 0.0 : std::min(elapsed - due, interval_ms * 0.5);
        st.last_run_ms = now_ms;
        st.infer_count++;
        return true;
    }

    st.skip_count++;
    return false;
}

void InferenceScheduler::reportInference(const std::string& pipeline_id,
                                         const std::string& node_id,
                                         double latency_ms, double ingress_ms, bool success) {
    if (!std::isfinite(latency_ms) || latency_ms < 0.0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nodes_.find(NodeKey{pipeline_id, node_id});
    if (it == nodes_.end()) return;

    auto& st = it->second;
    if (!success) {
        ++st.failed_count;
        return;
    }
    ++st.completed_count;
    if (ingress_ms >= 0 && std::isfinite(ingress_ms)) st.ingress_latency.add(ingress_ms);
    if (!st.has_reported_latency) {
        st.ewma_latency_ms = latency_ms;
        st.has_reported_latency = true;
    } else {
        st.ewma_latency_ms = st.ewma_latency_ms * 0.8 + latency_ms * 0.2;
    }
}

void InferenceScheduler::tick(int64_t now_ms, int gpu_used_mb, int gpu_total_mb,
                              int gpu_util_percent, int process_cpu_percent,
                              int cpu_cores) {
    std::lock_guard<std::mutex> lock(mutex_);
    gpu_used_mb_ = std::max(0, gpu_used_mb);
    gpu_total_mb_ = std::max(0, gpu_total_mb);
    gpu_util_percent_ = gpu_util_percent;
    process_cpu_percent_ = std::max(0, process_cpu_percent);
    cpu_cores_ = std::max(0, cpu_cores);

    const double gpu_util = gpu_util_percent_ >= 0
        ? std::clamp(gpu_util_percent_ / 100.0, 0.0, 1.0) : 0.0;
    const double cpu_ratio = cpu_cores_ > 0
        ? std::clamp(static_cast<double>(process_cpu_percent_) / (cpu_cores_ * 100.0), 0.0, 1.0) : 0.0;
    // 显存占用是准入/告警指标，不是计算负载：降低推理 FPS 不会释放模型权重。
    load_ = std::max(gpu_util, cpu_ratio);

    if (load_ >= 0.70) constrained_ = true;
    else if (load_ < 0.55) constrained_ = false;

    std::unordered_map<std::string, int> nodes_per_pipeline;
    std::unordered_map<std::string, int> batched_clients;
    struct WorkerRoleCount {
        int video = 0;
        int analyze = 0;
        double video_floor = 0.0;
    };
    std::unordered_map<std::string, WorkerRoleCount> worker_roles;
    for (const auto& [key, st] : nodes_) {
        // batched 节点由共享 worker 限流，不参与非 batched 的公平分配；
        // 统计时排除它们，避免抬高 pipeline/sibling 分母拉低其他节点。
        if (!st.batched) {
            nodes_per_pipeline[key.pipeline]++;
        } else {
            batched_clients[st.worker_key]++;
            auto& roles = worker_roles[st.worker_key];
            if (st.role == "analyze") {
                roles.analyze++;
            } else {
                roles.video++;
                roles.video_floor += st.min_fps;
            }
        }
    }
    const int pipeline_count = static_cast<int>(nodes_per_pipeline.size());
    // 同一 pipeline 的多个检测模型不算“多路”，否则单路双模型会被默认降频。
    const bool constrained = pipeline_count > 1 || constrained_;
    const double load_factor = load_ >= 0.85 ? 0.50 : (load_ >= 0.70 ? 0.75 : 1.0);
    // 冷启动窗口内先压到 2 FPS，等解码/编码器初始化完成后再升到 min_fps。
    const int warmup_ms = batchWarmupMs();

    for (auto& [key, st] : nodes_) {

        if (st.last_tick_ms > 0 && now_ms > st.last_tick_ms) {
            const double seconds = (now_ms - st.last_tick_ms) / 1000.0;
            st.admitted_fps = (st.infer_count - st.tick_infer_count) / seconds;
            st.measured_fps = (st.completed_count - st.tick_completed) / seconds;
            st.measured_skip_fps = (st.skip_count - st.tick_skip_count) / seconds;
        }
        st.tick_completed = st.completed_count;
        st.tick_infer_count = st.infer_count;
        st.tick_skip_count = st.skip_count;
        st.last_tick_ms = now_ms;

        // 共享合批节点：显式 max_fps 优先；否则按 worker 上报的
        // capacity / 活跃客户端数公平分配。容量足够时 target 会高于输入帧率，
        // shouldRun 自然每帧放行，即自动满帧推理。
        if (st.batched) {
            double desired = static_cast<double>(st.max_fps);
            auto capacity_it = batch_capacity_.find(st.worker_key);
            const bool has_capacity =
                capacity_it != batch_capacity_.end() &&
                capacity_it->second.active_clients > 0 &&
                capacity_it->second.capacity_fps > 0.0;
            // 扩路时上次上报的客户端数可能偏小，至少要覆盖当前已注册的节点。
            const int clients = std::max(batched_clients.at(st.worker_key),
                has_capacity ? capacity_it->second.active_clients : 0);
            const auto& roles = worker_roles[st.worker_key];
            const bool mixed_roles = roles.video > 0 && roles.analyze > 0;
            const bool warming = warmup_ms > 0 && clients > 4 && st.registered_ms > 0 &&
                now_ms >= st.registered_ms &&
                now_ms - st.registered_ms < warmup_ms;

            if (has_capacity) {
                const double budget = capacity_it->second.capacity_fps * 0.9;
                if (!mixed_roles) {
                    // 单一角色：保持原有行为，避免回归。
                    if (st.max_fps > 0) {
                        desired = std::min(static_cast<double>(st.max_fps),
                                           budget / clients);
                    } else if (clients > 4) {
                        desired = budget / clients;
                    } else {
                        desired = 0.0;
                    }
                } else if (budget <= roles.video_floor) {
                    // 容量连视频路保底都不够：分析路先停（0.01 ≈ 暂停，
                    // 不能用 0，0 在 scheduler 里表示“不限制”），视频路按比例降。
                    if (st.role == "analyze") {
                        desired = 0.01;
                    } else {
                        desired = std::max(0.5, budget / std::max(1, roles.video));
                    }
                } else if (st.role == "analyze") {
                    // 视频保底先扣掉，剩余容量给纯分析路。
                    desired = (budget - roles.video_floor) /
                              std::max(1, roles.analyze);
                } else {
                    // 推流/录像路的 AI 只拿保底；视频本身不依赖 AI。
                    desired = static_cast<double>(st.min_fps);
                }
                if (st.max_fps > 0 && desired > 0.0) {
                    desired = std::min(desired, static_cast<double>(st.max_fps));
                }
            } else if (st.max_fps > 0) {
                desired = st.max_fps;
            } else if (clients > 4) {
                desired = st.min_fps;
            } else {
                desired = 0.0;
            }

            const int effective_min = warming
                ? std::min(2, std::max(1, st.min_fps))
                : std::max(1, st.min_fps);
            if (desired > 0.0) {
                if (mixed_roles) {
                    // 混合角色下允许分析路/容量不足的视频路低于单节点
                    // min_fps，否则硬下限会超发总预算。
                    desired = (st.role == "analyze")
                        ? std::max(0.01, desired)
                        : std::max(0.5, desired);
                    if (st.max_fps > 0) {
                        desired = std::min(desired, static_cast<double>(st.max_fps));
                    }
                } else {
                    desired = clampFps(desired, effective_min, st.max_fps);
                }
                if (warming) desired = std::min(desired, static_cast<double>(effective_min));
            }
            st.target_fps = desired;
            continue;
        }

        double desired = 0.0;
        if (constrained) {
            // 未显式配置上限时，多路/高负载场景按 15 FPS 作为自动上限。
            // 同一 pipeline 内多个检测模型再按模型数平方根分摊，避免总预算超发。
            const double cap = st.max_fps > 0 ? static_cast<double>(st.max_fps) : 15.0;
            const int siblings = std::max(1, nodes_per_pipeline[key.pipeline]);
            const double fair = cap / std::sqrt(
                static_cast<double>(std::max(1, pipeline_count) * siblings));
            const double priority_weight = 1.0 + (st.priority - 1) * 0.2;
            desired = fair * priority_weight * load_factor;
            desired = clampFps(desired, st.min_fps,
                               st.max_fps > 0 ? st.max_fps : static_cast<int>(cap));
        } else if (st.max_fps > 0) {
            desired = st.max_fps;
        }

        // 延迟反馈：共享引擎串行或前处理变慢时，单次推理耗时已经超过
        // 目标间隔，继续按 target 发帧只会积压队列；按 EWMA 上限收敛。
        if (desired > 0.0 && st.ewma_latency_ms > 1.0) {
            const double latency_cap = std::max(
                static_cast<double>(st.min_fps), 1000.0 / st.ewma_latency_ms);
            desired = std::min(desired, latency_cap);
            if (st.max_fps > 0) {
                desired = std::min(desired, static_cast<double>(st.max_fps));
            }
        }

        if (st.target_fps <= 0.0) {
            st.target_fps = desired;
        } else if (desired <= 0.0) {
            st.target_fps = 0.0;
        } else if (desired < st.target_fps) {
            // 压力上升立即降频，避免队列积压和延迟继续恶化。
            st.target_fps = desired;
        } else if (desired > st.target_fps && load_ < 0.65) {
            // 压力下降时缓慢升频，避免在阈值附近来回振荡。
            const double step = std::max(1.0, st.target_fps * 0.15);
            st.target_fps = std::min(desired, st.target_fps + step);
        }
    }

    last_tick_ms_ = now_ms;
}

InferenceScheduler::Admission InferenceScheduler::canAdmit(int running_pipelines,
                                                           int gpu_free_mb) const {
    Admission result;
    const int max_pipelines = envInt("AI_STREAM_MAX_PIPELINES", 16);
    // 默认关闭显存阈值，避免 CPU/OpenVINO/共享引擎管道被 GPU 占用误伤；
    // GPU 部署建议显式设置 AI_STREAM_MIN_FREE_GPU_MB=512。
    const int min_free_mb = envInt("AI_STREAM_MIN_FREE_GPU_MB", 0);

    if (max_pipelines > 0 && running_pipelines >= max_pipelines) {
        result.ok = false;
        result.reason = "已达到最大并行路数 " + std::to_string(max_pipelines) +
                        "，请先停止其他管道或调大 AI_STREAM_MAX_PIPELINES";
        return result;
    }
    if (min_free_mb > 0 && gpu_free_mb >= 0 && gpu_free_mb < min_free_mb) {
        result.ok = false;
        result.reason = "GPU 空闲显存不足（剩余 " + std::to_string(gpu_free_mb) +
                        " MB，要求至少 " + std::to_string(min_free_mb) +
                        " MB，可用 AI_STREAM_MIN_FREE_GPU_MB 调整）";
        return result;
    }
    return result;
}

nlohmann::json InferenceScheduler::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json out;
    out["active_nodes"] = nodes_.size();
    out["gpu_used_mb"] = gpu_used_mb_;
    out["gpu_total_mb"] = gpu_total_mb_;
    out["gpu_util_percent"] = gpu_util_percent_;
    out["process_cpu_percent"] = process_cpu_percent_;
    out["cpu_cores"] = cpu_cores_;
    out["load"] = load_;
    out["constrained"] = constrained_;
    out["last_tick_ms"] = last_tick_ms_;

    nlohmann::json nodes = nlohmann::json::array();
    for (const auto& [key, st] : nodes_) {
        nodes.push_back({
            {"pipeline", key.pipeline},
            {"node", key.node},
            {"min_fps", st.min_fps},
            {"max_fps", st.max_fps},
            {"priority", st.priority},
            {"role", st.role},
            {"batched", st.batched},
            {"target_fps", st.target_fps},
            {"actual_fps", st.measured_fps},
            {"admitted_fps", st.admitted_fps},
            {"completed_count", st.completed_count},
            {"failed_count", st.failed_count},
            {"ingress_samples", st.ingress_latency.size()},
            {"ingress_avg_ms", st.ingress_latency.mean()},
            {"ingress_p95_ms", st.ingress_latency.p95()},
            {"skip_fps", st.measured_skip_fps},
            {"latency_ms", st.ewma_latency_ms},
            {"last_run_ms", st.last_run_ms},
            {"infer_count", st.infer_count},
            {"skip_count", st.skip_count},
            {"stale_count", st.stale_count},
            {"backward_count", st.backward_count},
            {"jump_count", st.jump_count}
        });
    }
    out["nodes"] = std::move(nodes);
    return out;
}

void InferenceScheduler::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
    batch_capacity_.clear();
    gpu_used_mb_ = 0;
    gpu_total_mb_ = 0;
    gpu_util_percent_ = -1;
    process_cpu_percent_ = 0;
    cpu_cores_ = 0;
    load_ = 0.0;
    constrained_ = false;
    last_tick_ms_ = 0;
}

} // namespace core
} // namespace ai_stream
