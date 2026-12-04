#include "utils/trt_engine_check.h"
#include "src/hal/infer/nvidia/trt_core.h"

namespace ai_stream {
namespace utils {

bool checkTrtEngineFile(const std::string& path, std::string& err) {
    hal::TrtCore core;
    if (!core.loadEngine(path, "EngineCheck")) {
        err = "deserializeCudaEngine failed (文件损坏或与本机 TensorRT 版本/显卡架构不匹配)";
        return false;
    }
    // TrtCore 析构释放 runtime/engine/context 与设备缓冲
    return true;
}

} // namespace utils
} // namespace ai_stream
