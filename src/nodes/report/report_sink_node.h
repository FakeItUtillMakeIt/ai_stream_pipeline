// src/nodes/report/report_sink_node.h
#pragma once

#include "ai_stream/core/queued_node.h"
#include "ai_stream/nodes/i_report_node.h"
#include "ai_stream/core/packet.h"

#include "report_outbox.h"
#include <string>

namespace ai_stream {
namespace nodes {

/**
 * @brief 告警上报出口：本地入库后由独立线程向 webhook 发送。
 *        上游是 evidence(无 gate) 还是 vlm_gate(有 gate) 由管道接线决定，
 *        本节点无条件逻辑——只上报它收到的事件。
 */
class ReportSinkNode : public core::QueuedNode<IReportNode> {
public:
    ReportSinkNode();
    ~ReportSinkNode() override;

    void setReportConfig(const ReportConfig& config) override;

protected:
    bool onStartup() override;
    void onShutdown() override;
    void processPacket(std::shared_ptr<core::BasePacket> packet) override;

private:
    ReportConfig cfg_;
    ReportOutbox outbox_;
};

}  // namespace nodes
}  // namespace ai_stream
