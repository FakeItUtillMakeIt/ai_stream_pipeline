#pragma once

#include <string>

namespace ai_stream {
namespace utils {

/**
 * @brief 校验 TensorRT engine 文件能否在本机反序列化（上传准入用）。
 *
 * WITH_TENSORRT 构建：TrtCore::loadEngine 真加载，RAII 析构即释放 GPU 资源；
 * 失败（文件损坏/平台或 TensorRT 版本不匹配）返回 false 并填 err。
 * 非 TRT 构建：恒 false，err 明示 TensorRT 未启用（上传端点据此拒收 engine）。
 */
bool checkTrtEngineFile(const std::string& path, std::string& err);

} // namespace utils
} // namespace ai_stream
