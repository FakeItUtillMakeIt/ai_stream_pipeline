
add_library(ai_stream_core SHARED
    node.cpp
    pipeline_manager.cpp
    async_pipeline_manager.cpp
    metrics.cpp
    inference_scheduler.cpp
    encoder_budget.cpp
    alert_store.cpp
    alert_catalog.cpp
    ${PROJECT_SOURCE_DIR}/3rd_party/log_mgr/log_mgr.cpp
    # bounded_queue.h / queued_node.h 是 header-only，无需加入源列表
)

set_target_properties(ai_stream_core PROPERTIES EXPORT_NAME core)

target_include_directories(ai_stream_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src          # 这使得可以使用 "nodes/registry/node_factory.h"
        ${PROJECT_SOURCE_DIR}
)

# GPU 利用率通过 dlopen 动态加载 NVML，避免对 nvidia-ml 的硬链接依赖
target_link_libraries(ai_stream_core PUBLIC ${CMAKE_DL_LIBS})

# CUDA 配置
if(WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(ai_stream_core PUBLIC WITH_CUDA)
    target_link_libraries(ai_stream_core PUBLIC CUDA::cudart)
endif()
