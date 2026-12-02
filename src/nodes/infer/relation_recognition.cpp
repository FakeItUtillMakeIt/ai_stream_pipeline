// src/nodes/infer/relation_recognition.cpp
#include "relation_recognition.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/core/metrics.h"
#include "ai_stream/core/packet.h"
#include "registry/node_factory.h"
#include "utils/time_util.h"

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#ifdef WITH_CUDA
#include "ai_stream/hal/gpu_buffer_pool.h"
#include "ai_stream/hal/image_accelerator_factory.h"
#endif

namespace ai_stream {
namespace nodes {

namespace {
constexpr int kLetterboxPad = 114;   // 与检测侧/关系模型训练一致的灰底
}

namespace detail {

// 进程内共享的关系模型实例。多个 pipeline 配置相同时复用同一个引擎，
// 避免每路各加载一份大模型把显存打满；推理用 mutex 串行化。
struct SharedRelationEngine {
    std::mutex mutex;
    hal::RelationEnginePtr engine;

    ~SharedRelationEngine() {
        if (engine) {
            engine->unload();
            engine.reset();
        }
    }
};

namespace {

std::mutex g_relation_registry_mutex;
std::unordered_map<std::string, std::weak_ptr<SharedRelationEngine>> g_relation_engines;

std::string relationEngineKey(const hal::RelationConfig& c, hal::RelationBackend backend) {
    std::string k = c.model_path + "|" + c.predicate_bank_path + "|" +
                    std::to_string(static_cast<int>(backend)) + "|" + c.precision + "|" +
                    std::to_string(c.device_id) + "|" + std::to_string(c.img_size) + "|" +
                    std::to_string(c.max_boxes) + "|" + std::to_string(c.batch_size) + "|" +
                    std::to_string(c.score_threshold) + "|" + std::to_string(c.max_relations);
    for (const auto& p : c.predicates) k += "|p:" + p;
    for (const auto& kv : c.per_predicate_threshold)
        k += "|t:" + kv.first + "=" + std::to_string(kv.second);
    return k;
}

} // namespace
} // namespace detail

RelationRecognitionNode::RelationRecognitionNode() = default;

RelationRecognitionNode::~RelationRecognitionNode() {
    // 先停掉队列 worker（会触发 onShutdown 并 join 推理线程），再释放引擎，
    // 避免与并发推理发生 use-after-free。
    stop();
    shared_engine_.reset();
    engine_ = nullptr;
#ifdef WITH_CUDA
    if (cuda_stream_) {
        cudaStreamSynchronize(cuda_stream_);
        cudaStreamDestroy(cuda_stream_);
        cuda_stream_ = nullptr;
    }
    gpu_accel_.reset();
#endif
}

#ifdef WITH_CUDA
bool RelationRecognitionNode::ensureGpu() {
    if (!gpu_accel_) {
        gpu_accel_ = hal::ImageAcceleratorFactory::instance().create(
            hal::ImageAcceleratorBackend::AUTO);
    }
    if (!gpu_accel_ || !gpu_accel_->isAvailable()) {
        gpu_accel_.reset();
        return false;
    }
    if (!cuda_stream_) {
        if (cudaStreamCreate(&cuda_stream_) != cudaSuccess) {
            cuda_stream_ = nullptr;
            return false;
        }
    }
    // 注意：共享引擎的 CUDA stream 在真正推理时、持有共享锁的情况下设置，
    // 避免多个 pipeline 并发改同一引擎的 stream。
    return true;
}
#endif

void RelationRecognitionNode::setModelPath(const std::string& path) { cfg_.model_path = path; }
void RelationRecognitionNode::setPredicateBank(const std::string& path) { cfg_.predicate_bank_path = path; }
void RelationRecognitionNode::setImageSize(int size) { cfg_.image_size = size; }
void RelationRecognitionNode::setPredicates(const std::vector<std::string>& p) { cfg_.predicates = p; }
void RelationRecognitionNode::setScoreThreshold(float t) {
    cfg_.score_threshold = t;
    if (shared_engine_) {
        std::lock_guard<std::mutex> lock(shared_engine_->mutex);
        if (shared_engine_->engine)
            shared_engine_->engine->setScoreThreshold(t);
    }
}
void RelationRecognitionNode::setBoundaryClasses(const std::vector<std::string>& c) { cfg_.boundary_classes = c; }
void RelationRecognitionNode::setBoxConfidence(float c) { cfg_.box_confidence = c; }
void RelationRecognitionNode::setMaxBoxes(int n) { cfg_.max_boxes = n; }

bool RelationRecognitionNode::configureImpl(const std::string& node_id,
                                           const nlohmann::json& params) {
    node_id_ = node_id;
    model_metadata_.parse(params);
    try {
        if (params.contains("model_path"))
            cfg_.model_path = params["model_path"].get<std::string>();
        if (params.contains("predicate_bank"))
            cfg_.predicate_bank_path = params["predicate_bank"].get<std::string>();
        if (params.contains("predicate_bank_path"))
            cfg_.predicate_bank_path = params["predicate_bank_path"].get<std::string>();
        if (params.contains("img_size"))
            cfg_.image_size = params["img_size"].get<int>();
        if (params.contains("max_boxes"))
            cfg_.max_boxes = params["max_boxes"].get<int>();
        if (params.contains("predicates"))
            cfg_.predicates = params["predicates"].get<std::vector<std::string>>();
        if (params.contains("per_predicate_threshold")) {
            cfg_.per_predicate_threshold.clear();
            for (const auto& kv : params["per_predicate_threshold"].items())
                cfg_.per_predicate_threshold.emplace_back(
                    kv.key(), kv.value().get<float>());
        }
        if (params.contains("boundary_classes"))
            cfg_.boundary_classes = params["boundary_classes"].get<std::vector<std::string>>();
        if (params.contains("score_threshold"))
            cfg_.score_threshold = params["score_threshold"].get<float>();
        if (params.contains("box_confidence"))
            cfg_.box_confidence = params["box_confidence"].get<float>();
        if (params.contains("max_relations"))
            cfg_.max_relations = params["max_relations"].get<int>();
        if (params.contains("run_every_n_frames"))
            cfg_.run_every_n_frames = std::max(1, params["run_every_n_frames"].get<int>());
        if (params.contains("device_id"))
            cfg_.device_id = params["device_id"].get<int>();
        if (params.contains("backend")) {
            const std::string b = params["backend"].get<std::string>();
            if (b == "tensorrt") backend_ = hal::RelationBackend::TENSORRT;
            else if (b == "ascend") backend_ = hal::RelationBackend::ASCEND;
            else if (b == "onnxruntime") backend_ = hal::RelationBackend::ONNXRUNTIME;
            else if (b == "cpu") backend_ = hal::RelationBackend::CPU;
            else backend_ = hal::RelationBackend::AUTO;
        }
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[Relation] bad params for node {}: {}", node_id, e.what());
        return false;
    }
    return true;
}

bool RelationRecognitionNode::loadEngine() {
    auto& factory = hal::RelationFactory::instance();
    hal::RelationBackend selected = backend_;
    const auto ends_with = [&](const char* ext) {
        const std::string e(ext);
        return cfg_.model_path.size() >= e.size() &&
               cfg_.model_path.compare(cfg_.model_path.size() - e.size(), e.size(), e) == 0;
    };
    if (selected == hal::RelationBackend::AUTO) {
        if (ends_with(".om")) {
            if (factory.isBackendAvailable(hal::RelationBackend::ASCEND)) {
                selected = hal::RelationBackend::ASCEND;
            }
        } else if (ends_with(".engine")) {
            if (factory.isBackendAvailable(hal::RelationBackend::TENSORRT)) {
                selected = hal::RelationBackend::TENSORRT;
            }
        }
    }

    hal::RelationConfig hc;
    hc.model_path = cfg_.model_path;
    hc.predicate_bank_path = cfg_.predicate_bank_path;
    hc.img_size = cfg_.image_size > 0 ? cfg_.image_size : 448;
    hc.max_boxes = cfg_.max_boxes > 0 ? cfg_.max_boxes : 32;
    hc.batch_size = cfg_.batch_size;
    hc.precision = cfg_.precision;
    hc.predicates = cfg_.predicates;
    hc.per_predicate_threshold = cfg_.per_predicate_threshold;
    hc.score_threshold = cfg_.score_threshold;
    hc.max_relations = cfg_.max_relations;
    hc.device_id = cfg_.device_id;

    const std::string key = detail::relationEngineKey(hc, selected);
    std::shared_ptr<detail::SharedRelationEngine> holder;
    {
        std::lock_guard<std::mutex> reg_lock(detail::g_relation_registry_mutex);
        auto it = detail::g_relation_engines.find(key);
        if (it != detail::g_relation_engines.end())
            holder = it->second.lock();
        if (!holder) {
            auto created = factory.create(selected);
            if (!created) {
                LOG_ERROR("[Relation] no relation backend available "
                          "(check WITH_TENSORRT/WITH_ASCEND build options)");
                if (selected == hal::RelationBackend::AUTO) {
                    LOG_WARN("[Relation] running without relation inference");
                    return true;
                }
                return false;
            }
            if (!created->loadModel(hc)) {
                LOG_ERROR_FMT("[Relation] failed to load model: {}", cfg_.model_path);
                // AUTO（如旧配置仍指向 .engine，但本机只有 Ascend）降级为不做关系，不阻断管道
                if (selected == hal::RelationBackend::AUTO) {
                    LOG_WARN("[Relation] running without relation inference");
                    return true;
                }
                return false;
            }
            holder = std::make_shared<detail::SharedRelationEngine>();
            holder->engine = std::move(created);
            detail::g_relation_engines[key] = holder;
        }
    }

    shared_engine_ = holder;
    engine_ = holder->engine.get();
    image_size_ = cfg_.image_size > 0 ? cfg_.image_size : engine_->getInputSize().first;
    LOG_INFO_FMT("[Relation] model ready {} backend={} size={} predicates={} boundary={} shared_refs={}",
                 cfg_.model_path, engine_->getBackendName(), image_size_,
                 cfg_.predicates.empty() ? "(engine default)" : std::to_string(cfg_.predicates.size()),
                 std::to_string(cfg_.boundary_classes.size()),
                 static_cast<int>(holder.use_count()));
    return true;
}

bool RelationRecognitionNode::onStartup() {
    if (cfg_.model_path.empty()) {
        LOG_ERROR_FMT("[Relation] node {} has no model_path", node_id_);
        return false;
    }
    if (!loadEngine())
        return false;
    if (engine_)
        startInferenceWorker();
    is_initialized_ = true;
    return true;
}

void RelationRecognitionNode::onShutdown() {
    stopInferenceWorker();
    // 共享引擎不在这里 unload：可能还有其他 pipeline 在用。释放引用即可，
    // 最后一个持有者析构时统一卸载。
    shared_engine_.reset();
    engine_ = nullptr;
    is_initialized_ = false;
}

cv::Mat RelationRecognitionNode::letterbox(const cv::Mat& src, float& scale,
                                           int& pad_x, int& pad_y) const {
    cv::Mat out(image_size_, image_size_, CV_8UC3, cv::Scalar(kLetterboxPad, kLetterboxPad, kLetterboxPad));
    if (src.empty())
        return out;
    const double r = std::min(static_cast<double>(image_size_) / src.rows,
                               static_cast<double>(image_size_) / src.cols);
    scale = static_cast<float>(r);
    const int nw = std::max(1, static_cast<int>(std::round(src.cols * r)));
    const int nh = std::max(1, static_cast<int>(std::round(src.rows * r)));
    pad_x = (image_size_ - nw) / 2;
    pad_y = (image_size_ - nh) / 2;
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    resized.copyTo(out(cv::Rect(pad_x, pad_y, nw, nh)));
    return out;
}

void RelationRecognitionNode::fillTriplets(
        int64_t timestamp_ms,
        const std::vector<hal::RelationTriplet>& triplets,
        const std::vector<std::string>& all_classes,
        const std::vector<int>& box_track_ids,
        std::vector<core::InferenceResultPacket::RelationResult>& out) {
    out.clear();
    for (const auto& t : triplets) {
        if (t.subject_index < 0 || t.object_index < 0)
            continue;
        if (static_cast<size_t>(t.subject_index) >= all_classes.size() ||
            static_cast<size_t>(t.object_index) >= all_classes.size())
            continue;
        core::InferenceResultPacket::RelationResult r;
        r.subject_class = all_classes[static_cast<size_t>(t.subject_index)];
        r.object_class = all_classes[static_cast<size_t>(t.object_index)];
        r.predicate = t.predicate;
        r.confidence = t.score;
        r.timestamp_ms = timestamp_ms;
        r.subject_track_id = static_cast<size_t>(t.subject_index) < box_track_ids.size()
                                 ? box_track_ids[static_cast<size_t>(t.subject_index)]
                                 : -1;
        r.object_track_id = static_cast<size_t>(t.object_index) < box_track_ids.size()
                                ? box_track_ids[static_cast<size_t>(t.object_index)]
                                : -1;
        out.push_back(std::move(r));
    }
}

int RelationRecognitionNode::effectiveStride() {
    const int64_t now = utils::TimeUtil::currentTimeMs();
    if (stride_checked_ms_ == 0 || now - stride_checked_ms_ >= 1000) {
        dynamic_stride_ = core::inferenceStrideForActivePipelines(
            core::MetricsCollector::instance().activePipelineCount());
        stride_checked_ms_ = now;
    }
    return std::max(1, std::max(cfg_.run_every_n_frames, dynamic_stride_));
}

void RelationRecognitionNode::submitJob(RelationJob job) {
    {
        std::lock_guard<std::mutex> lock(job_mutex_);
        if (job_stop_) return;
        // 只保留最新一帧，旧任务被直接替换，避免推理慢时无限积压。
        pending_job_ = std::make_unique<RelationJob>(std::move(job));
    }
    job_cv_.notify_one();
}

void RelationRecognitionNode::attachLatestRelations(core::InferenceResultPacket& packet) {
    std::lock_guard<std::mutex> lock(result_mutex_);
    const int64_t now = utils::TimeUtil::currentTimeMs();
    // 推理结果最多复用 1.5s；超时后清空，避免模型停摆时旧关系一直触发规则。
    if (latest_result_ms_ > 0 && now - latest_result_ms_ <= 1500)
        packet.relations = latest_relations_;
    else
        packet.relations.clear();
}

void RelationRecognitionNode::startInferenceWorker() {
    stopInferenceWorker();
    {
        std::lock_guard<std::mutex> lock(job_mutex_);
        job_stop_ = false;
        pending_job_.reset();
    }
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        latest_relations_.clear();
        latest_result_ms_ = 0;
    }
    infer_thread_ = std::thread(&RelationRecognitionNode::inferenceLoop, this);
}

void RelationRecognitionNode::stopInferenceWorker() {
    {
        std::lock_guard<std::mutex> lock(job_mutex_);
        job_stop_ = true;
        pending_job_.reset();
    }
    job_cv_.notify_all();
    if (infer_thread_.joinable())
        infer_thread_.join();
}

void RelationRecognitionNode::inferenceLoop() {
    while (true) {
        std::unique_ptr<RelationJob> job;
        {
            std::unique_lock<std::mutex> lock(job_mutex_);
            job_cv_.wait(lock, [this] { return job_stop_ || pending_job_ != nullptr; });
            if (job_stop_)
                break;
            job = std::move(pending_job_);
        }
        if (!job)
            continue;

        std::vector<core::InferenceResultPacket::RelationResult> relations;
        const int64_t t0 = utils::TimeUtil::currentTimeMs();
        const bool ok = computeRelations(job->source_mat, job->detections,
                                         job->timestamp_ms, relations);
        const int64_t cost = utils::TimeUtil::currentTimeMs() - t0;
        last_infer_ms_ = cost;
        if (ok) {
            std::lock_guard<std::mutex> lock(result_mutex_);
            latest_relations_ = std::move(relations);
            latest_result_ms_ = utils::TimeUtil::currentTimeMs();
        }
    }
}

bool RelationRecognitionNode::computeRelations(
        const cv::Mat& source_mat,
        const std::vector<core::InferenceResultPacket::BBox>& detections,
        int64_t timestamp_ms,
        std::vector<core::InferenceResultPacket::RelationResult>& out) {
    out.clear();
    if (!engine_ || source_mat.empty() || source_mat.type() != CV_8UC3)
        return false;

    // 1) 收候选框：过置信度门限，并按置信度保留前 max_boxes 个
    std::vector<const core::InferenceResultPacket::BBox*> picked;
    picked.reserve(detections.size());
    for (const auto& d : detections) {
        if (d.confidence >= cfg_.box_confidence)
            picked.push_back(&d);
    }
    if (picked.empty())
        return true;
    const size_t cap = cfg_.max_boxes > 0 ? static_cast<size_t>(cfg_.max_boxes)
                                          : picked.size();
    if (picked.size() > cap) {
        std::stable_sort(picked.begin(), picked.end(),
                         [](const core::InferenceResultPacket::BBox* a,
                            const core::InferenceResultPacket::BBox* b) {
                             return a->confidence > b->confidence;
                         });
        picked.resize(cap);
    }

    // 2) letterbox 到关系图边长（不能用上游 640 那份变换，两边比例不同）
    hal::RelationInput meta;
    meta.is_bgr = true;
    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
    cv::Mat lb = letterbox(source_mat, scale, pad_x, pad_y);
    meta.image = lb.data;
    meta.image_width = lb.cols;
    meta.image_height = lb.rows;
    meta.image_stride = static_cast<int>(lb.step);

    // 3) 框映射到 letterbox 空间——关系图要求框与 image 同一坐标系
    std::vector<std::string> all_classes;
    std::vector<int> track_ids;
    meta.boxes.reserve(picked.size());
    for (const auto* d : picked) {
        hal::RelationInput::Box b;
        b.x1 = d->x * scale + pad_x;
        b.y1 = d->y * scale + pad_y;
        b.x2 = (d->x + d->w) * scale + pad_x;
        b.y2 = (d->y + d->h) * scale + pad_y;
        b.confidence = d->confidence;
        b.class_id = d->class_id;
        b.track_id = d->track_id;
        meta.boxes.push_back(b);
        all_classes.push_back(d->class_name);
        track_ids.push_back(d->track_id);
    }
    meta.class_names = all_classes;

    // 坐标系自检：整体越界说明 detections 不在原图坐标，继续跑只会得到假关系。
    if (!meta.boxes.empty()) {
        float max_x2 = 0.0f, max_y2 = 0.0f;
        for (const auto& b : meta.boxes) {
            max_x2 = std::max(max_x2, b.x2);
            max_y2 = std::max(max_y2, b.y2);
        }
        const bool inside = max_x2 <= static_cast<float>(image_size_) * 1.01f &&
                            max_y2 <= static_cast<float>(image_size_) * 1.01f;
        const bool all_zero = max_x2 <= 1.0f && max_y2 <= 1.0f;
        if (!inside || all_zero) {
            LOG_ERROR_FMT("[Relation] frame {} box coordinate space looks wrong "
                          "(max after remap = {:.1f},{:.1f}, canvas = {}); "
                          "detections are probably not in source-image coordinates",
                          timestamp_ms, max_x2, max_y2, image_size_);
            return false;
        }
    }

    // 4) 推理
    std::vector<hal::RelationTriplet> triplets;
    bool ok = false;
    {
        // 持有共享引擎的锁：同一模型实例在多个 pipeline 之间串行推理。
        std::shared_ptr<detail::SharedRelationEngine> holder = shared_engine_;
        if (holder) {
            std::lock_guard<std::mutex> lock(holder->mutex);
            if (holder->engine)
                ok = holder->engine->infer(meta, triplets);
        }
    }
    if (!ok) {
        LOG_WARN_FMT("[Relation] infer failed on frame {}", timestamp_ms);
        return false;
    }

    fillTriplets(timestamp_ms, triplets, all_classes, track_ids, out);
    LOG_DEBUG_FMT("[Relation] frame {} boxes={} relations={}",
                  timestamp_ms, meta.boxes.size(), out.size());
    return true;
}

void RelationRecognitionNode::processPacket(std::shared_ptr<core::BasePacket> packet) {
    if (!packet)
        return;
    if (packet->type == core::PacketType::STREAM_END) {
        broadcast(packet);
        return;
    }
    auto in = std::dynamic_pointer_cast<core::InferenceResultPacket>(packet);
    if (!in) {
        broadcast(packet);
        return;
    }
    if (!is_initialized_ || !engine_) {
        broadcast(packet);
        return;
    }

    // 隔帧降负载：非推理帧复用最近一次结果，不阻塞视频主链路。
    const int stride = effectiveStride();
    if (stride > 1 && (++frame_counter_ % stride) != 0) {
        attachLatestRelations(*in);
        broadcast(packet);
        return;
    }

    if (in->detections.empty() || !in->source_frame ||
        !in->source_frame->source_mat || in->source_frame->source_mat->empty() ||
        in->source_frame->source_mat->type() != CV_8UC3) {
        attachLatestRelations(*in);
        broadcast(packet);
        return;
    }

    // 只做一次原图深拷贝 + 框拷贝，真正的 letterbox/推理在独立线程完成。
    // packet 立即广播，sink 不再等待关系模型。
    RelationJob job;
    in->source_frame->source_mat->copyTo(job.source_mat);
    job.detections = in->detections;
    job.timestamp_ms = in->timestamp_ms;
    submitJob(std::move(job));

    attachLatestRelations(*in);
    broadcast(packet);
}

REGISTER_NODE("relation_recognition", RelationRecognitionNode)

} // namespace nodes
} // namespace ai_stream
