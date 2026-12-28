// src/core/pipeline_manager.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "ai_stream/core/alert_catalog.h"
#include "ai_stream/core/pipeline.h"
#include "nodes/registry/node_factory.h" // 内部工厂头文件
#include <nlohmann/json.hpp>
#include <queue>
#include <unordered_map>

namespace ai_stream
{
    namespace core
    {

        Pipeline::~Pipeline()
        {
            stop();
        }

        void Pipeline::publishMetrics() const
        {
            for (const auto& [id, node] : nodes_)
                MetricsCollector::instance().setNodeType(id_, id, node->getType());
        }

        bool Pipeline::buildFromJson(const nlohmann::json &config, bool publish_metrics)
        {
            ScopedLogContext log_ctx(id_, "pipeline");
            build_error_.clear();
            try
            {
                // 0. 告警规则必须能由当前模板里的模型能力满足
                const auto binding = validateAlertBindings(config);
                for (const auto& w : binding.warnings) {
                    LOG_WARN_FMT("[Pipeline {}] 告警模型校验: {}", id_, w);
                }
                if (!binding.ok) {
                    std::string msg;
                    for (const auto& e : binding.errors) {
                        LOG_ERROR_FMT("[Pipeline {}] 告警模型校验失败: {}", id_, e);
                        if (!msg.empty()) msg += "；";
                        msg += e;
                    }
                    build_error_ = "告警模型绑定校验失败: " + msg;
                    return false;
                }

                // 1. 解析节点配置并创建实例
                if (!config.contains("nodes") || !config["nodes"].is_array())
                {
                    build_error_ = "缺少 nodes 数组";
                    LOG_ERROR_FMT("[Pipeline {}] Invalid config: missing 'nodes' array", id_);
                    return false;
                }

                if (config["nodes"].empty()) {
                    build_error_ = "管道至少需要一个节点";
                    return false;
                }
                for (const auto &node_cfg : config["nodes"])
                {
                    std::string id = node_cfg.value("id", "");
                    std::string type = node_cfg.value("type", "");
                    nlohmann::json params = node_cfg.value("params", nlohmann::json::object());

                    LOG_INFO_FMT("[Pipeline {}] Node: id:{},type:{}", id_, id, type);

                    if (id.empty() || type.empty())
                    {
                        build_error_ = "有节点缺少 id 或 type";
                        LOG_ERROR_FMT("[Pipeline {}] Node missing 'id' or 'type'", id_);
                        return false;
                    }

                    // 节点创建/配置期间的日志归属到具体节点
                    ScopedLogContext node_ctx(id_, id);

                    if (nodes_.find(id) != nodes_.end())
                    {
                        build_error_ = "节点 id 重复: " + id;
                        LOG_ERROR_FMT("[Pipeline {}] Duplicate node id: {}", id_, id);
                        return false;
                    }

                    auto node = NodeFactory::instance().create(type, params);
                    if (!node)
                    {
                        build_error_ = "无法创建节点类型: " + type + " (id=" + id + ")";
                        LOG_ERROR_FMT("[Pipeline {}] Failed to create node type: {}", id_, type);
                        return false;
                    }

                    // 节点自行解析参数（模型加载等初始化也在此完成）
                    if (!node->configure(id, params))
                    {
                        build_error_ = "节点配置失败: " + id + " (type=" + type + ")，检查其必填参数";
                        LOG_ERROR_FMT("[Pipeline {}] Failed to configure node: {} (type: {})", id_, id, type);
                        return false;
                    }

                    // 节点名统一为配置 id：日志/指标/producer_id 均以此区分同类节点实例
                    node->setName(id);
                    node->setType(type);

                    nodes_[id] = node;
                    LOG_INFO_FMT("[Pipeline {}] Created node: {} (type: {})", id_, id, type);
                }

                // 2. 收集边（建立连接推迟到 GPU 需求传播之后）
                struct EdgeDef {
                    std::string from;
                    std::string to;
                    std::string to_port;
                };
                std::vector<std::pair<std::string, std::string>> edge_list;
                std::vector<EdgeDef> edge_defs;
                if (config.contains("edges") && config["edges"].is_array())
                {
                    for (const auto &edge : config["edges"])
                    {
                        std::string from = edge.value("from", "");
                        std::string to = edge.value("to", "");
                        std::string to_port = edge.value("to_port", "in");
                        if (to_port.empty()) to_port = "in";

                        auto it_from = nodes_.find(from);
                        auto it_to = nodes_.find(to);
                        if (it_from == nodes_.end() || it_to == nodes_.end())
                        {
                            build_error_ = "边引用了不存在的节点: " + from + " -> " + to;
                            LOG_ERROR_FMT("[Pipeline {}] Invalid edge: {} -> {}", id_, from, to);
                            return false;
                        }

                        edge_list.emplace_back(from, to);
                        edge_defs.push_back({from, to, to_port});
                        LOG_INFO_FMT("[Pipeline {}] Connected: {} -> {} (port={})",
                                     id_, from, to, to_port);
                    }
                }

                // 3. 计算拓扑序（用于启停顺序），并检测环
                if (!computeTopologicalOrder(edge_list))
                {
                    if (build_error_.empty()) build_error_ = "图存在环，无法确定拓扑序";
                    return false;
                }

                // 3.5 GPU 需求反向传播：按逆拓扑序计算每个节点的下游子图
                // 是否包含 GPU 消费者（acceptsGpuFrame==true）。GPU payload
                // 必须能穿过中间的 CPU 节点（tracker/alert 等）到达更远处的
                // GPU 节点（osd_draw / pose_infer 等）；纯 CPU 子图分支则在
                // 广播时裁剪掉 GPU 指针，避免显存随 packet 驻留。
                std::unordered_map<std::string, bool> subtree_needs_gpu;
                for (auto it = topo_order_.rbegin(); it != topo_order_.rend(); ++it)
                {
                    bool needs = nodes_[*it]->acceptsGpuFrame();
                    for (const auto &[from, to] : edge_list)
                    {
                        if (from == *it && subtree_needs_gpu.count(to))
                        {
                            needs = needs || subtree_needs_gpu[to];
                        }
                    }
                    subtree_needs_gpu[*it] = needs;
                }

                for (const auto &edge : edge_defs)
                {
                    nodes_[edge.from]->addDownstream(
                        nodes_[edge.to], subtree_needs_gpu[edge.to], edge.to_port);
                }

                // 4. 为每个节点设置管道弱引用（便于节点访问全局上下文）
                auto weak_self = weak_from_this();
                for (auto &[_, node] : nodes_)
                {
                    node->setPipeline(weak_self);
                }
                if (publish_metrics) publishMetrics();

                return true;
            }
            catch (const std::exception &e)
            {
                build_error_ = std::string("构建异常: ") + e.what();
                LOG_ERROR_FMT("[Pipeline {}] Exception during build: {}", id_, e.what());
                return false;
            }
        }

        bool Pipeline::computeTopologicalOrder(const std::vector<std::pair<std::string, std::string>> &edges)
        {
            std::unordered_map<std::string, int> in_degree;
            std::unordered_map<std::string, std::vector<std::string>> adjacency;
            for (const auto &[name, node] : nodes_)
            {
                in_degree[name] = 0;
            }
            for (const auto &[from, to] : edges)
            {
                adjacency[from].push_back(to);
                in_degree[to]++;
            }

            std::queue<std::string> ready;
            for (const auto &[name, deg] : in_degree)
            {
                if (deg == 0)
                {
                    ready.push(name);
                }
            }

            topo_order_.clear();
            while (!ready.empty())
            {
                std::string name = ready.front();
                ready.pop();
                topo_order_.push_back(name);
                for (const auto &next : adjacency[name])
                {
                    if (--in_degree[next] == 0)
                    {
                        ready.push(next);
                    }
                }
            }

            if (topo_order_.size() != nodes_.size())
            {
                LOG_ERROR_FMT("[Pipeline {}] Cycle detected in pipeline graph", id_);
                return false;
            }
            return true;
        }

        bool Pipeline::start()
        {
            ScopedLogContext log_ctx(id_, "pipeline");
            if (topo_order_.empty()) return false;
            if (running_)
            {
                bool any_running = false;
                bool all_running = !nodes_.empty();
                for (const auto &[name, node] : nodes_)
                {
                    (void)name;
                    const bool node_running = node->isRunning();
                    any_running = any_running || node_running;
                    all_running = all_running && node_running;
                }

                // STREAM_END can leave the graph partially stopped. A start request in
                // that state must reap the old workers before launching fresh workers.
                if (all_running) return true;
                if (any_running) stop();
                running_ = false;
            }

            // 按逆拓扑序启动：下游（sink/draw）先就绪，source 最后启动，
            // 避免数据到达未启动的节点被丢弃
            bool all_started = true;
            for (auto it = topo_order_.rbegin(); it != topo_order_.rend(); ++it)
            {
                ScopedLogContext node_ctx(id_, *it);
                auto &node = nodes_[*it];
                LOG_INFO_FMT("[Pipeline {}] Starting node: {}", id_, *it);
                if (!node->start())
                {
                    LOG_ERROR_FMT("[Pipeline {}] Failed to start node: {}", id_, *it);
                    all_started = false;
                    break;
                }
            }

            if (all_started)
            {
                running_ = true;
                LOG_INFO_FMT("[Pipeline {}] All nodes started successfully", id_);
                return true;
            }

            // 回滚：按拓扑序停止所有节点（stop() 因 running_ 未置位不会生效，需显式执行）
            for (const auto &name : topo_order_)
            {
                auto it = nodes_.find(name);
                if (it != nodes_.end())
                {
                    ScopedLogContext node_ctx(id_, name);
                    it->second->stop();
                }
            }
            return false;
        }

        void Pipeline::stop()
        {
            ScopedLogContext log_ctx(id_, "pipeline");
            const bool was_running = running_.exchange(false);

            // 按拓扑序停止：source 最先停止，阻止新数据进入，下游自然排空
            for (const auto &name : topo_order_)
            {
                auto it = nodes_.find(name);
                if (it == nodes_.end())
                {
                    continue;
                }
                ScopedLogContext node_ctx(id_, name);
                LOG_INFO_FMT("[Pipeline {}] Stopping node: {}", id_, name);
                it->second->stop();
            }
            if (was_running)
            {
                LOG_INFO_FMT("[Pipeline {}] Pipeline stopped", id_);
            }
        }

        std::shared_ptr<Node> Pipeline::getNode(const std::string &name)
        {
            auto it = nodes_.find(name);
            if (it != nodes_.end())
            {
                return it->second;
            }
            return nullptr;
        }

        bool Pipeline::isRunning() const{
            std::lock_guard<std::mutex> lock(mutex_);
            for(const auto& node : nodes_)
            {
                if(node.second->isRunning())
                {
                    return true;
                }
            }
            return false;
        }

    } // namespace core
} // namespace ai_stream
