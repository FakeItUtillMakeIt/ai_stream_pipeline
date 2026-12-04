#include "ai_stream/hal/trt_engine_check.h"
#include "trt_core.h"

namespace ai_stream {
namespace hal {

bool checkTrtEngineFile(const std::string& path, std::string& err) {
    TrtCore core;
    if (!core.loadEngine(path, "EngineCheck")) {
        err = "deserializeCudaEngine failed (文件损坏或与本机 TensorRT 版本/显卡架构不匹配)";
        return false;
    }
    // TrtCore 析构释放 runtime/engine/context 与设备缓冲
    return true;
}

} // namespace hal
} // namespace ai_stream
