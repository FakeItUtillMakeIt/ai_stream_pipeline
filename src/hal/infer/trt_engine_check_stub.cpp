#include "ai_stream/hal/trt_engine_check.h"

namespace ai_stream {
namespace hal {

// 非 TensorRT 构建：无法校验 engine，恒拒绝（上传端点返回明确错误）。
bool checkTrtEngineFile(const std::string& /*path*/, std::string& err) {
    err = "TensorRT not enabled in this build; cannot validate engine";
    return false;
}

} // namespace hal
} // namespace ai_stream
