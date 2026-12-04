
if(WITH_TRACK)
    add_subdirectory(track)
endif()

# 基本节点源文件
set(NODES_SOURCES
    decode/decoder_pool.cpp
    source/rtsp_source.cpp
    source/file_source.cpp
    decode/ffmpeg_decode.cpp
    draw/osd_draw.cpp
    draw/draw_panel.cpp
    sink/rtmp_sink.cpp
    sink/mp4_save.cpp
    sink/encoder_base.cpp
    sink/encoded_packet_muxer.cpp
    preprocess/resize_normalize.cpp
    preprocess/ai_sampler.cpp
    preprocess/media_color.cpp
    postprocess/detection_post.cpp
    fusion/fusion_node.cpp
    fusion/overlay_publish.cpp
    fusion/latest_overlay_merge.cpp
    fusion/frame_tee.cpp
    ../../utils/snapshot_decode.cpp
)

# 预处理节点：根据 CUDA 支持选择 CPU 或 GPU 版本
if(WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# 统一推理节点（HAL 抽象，自动选择后端）
# 所有平台都编译：无 CUDA/RKNN/Ascend 后端时节点以 mock 模式运行
# （生成假检测框），保证流水线可在无推理硬件的环境构建与验证。
list(APPEND NODES_SOURCES infer/detection_infer.cpp)
list(APPEND NODES_SOURCES infer/shared_batch_worker.cpp)
list(APPEND NODES_SOURCES infer/shared_batch_worker_pool.cpp)

# 无 CUDA 平台：detection_infer 中的 CUDA Runtime 调用由链接桩满足
if(NOT WITH_CUDA)
    list(APPEND NODES_SOURCES infer/cuda_stub.cpp)
endif()
list(APPEND NODES_SOURCES
    infer/pose_infer.cpp
    infer/action_recognition_videomae.cpp
    # 视觉关系节点：模型经 HAL 加载，没有关系后端时靠 factory 报错，不会静默降级
    infer/relation_recognition.cpp
)
# INT8 校准仅 TensorRT 需要
if(WITH_TENSORRT)
    list(APPEND NODES_SOURCES infer/int8_calibrator.cpp)
endif()

# 动态库
add_library(ai_stream_nodes SHARED ${NODES_SOURCES})
set_target_properties(ai_stream_nodes PROPERTIES EXPORT_NAME nodes)

# 编译定义
if(WITH_TENSORRT)
    target_compile_definitions(ai_stream_nodes PRIVATE WITH_TENSORRT)
endif()

target_include_directories(ai_stream_nodes
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/registry
)

# ==================== CUDA 配置 ====================
if(WITH_CUDA)
    # 必须开启，解决设备链接问题
    set_target_properties(ai_stream_nodes PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        POSITION_INDEPENDENT_CODE ON
    )

    target_compile_definitions(ai_stream_nodes PRIVATE WITH_CUDA)

    target_link_libraries(ai_stream_nodes
        PRIVATE
            FFmpeg::FFmpeg
            CUDA::cudart
            CUDA::nppc
            CUDA::nppig
            CUDA::nppicc
            CUDA::cublas
            CUDA::cusolver
    )
else()
    target_link_libraries(ai_stream_nodes
        PRIVATE
            FFmpeg::FFmpeg
    )
endif()

# ==================== RKNN 配置 ====================
if(WITH_RKNN)
    target_compile_definitions(ai_stream_nodes PRIVATE WITH_RKNN)
    target_include_directories(ai_stream_nodes PRIVATE
        ${RKNN_INCLUDE_DIRS}
        ${CMAKE_SOURCE_DIR}/3rd_party/rk_series/mpp/include
        ${CMAKE_SOURCE_DIR}/3rd_party/rk_series/rga/include)
    # librknnrt.so 是 aarch64 库，x86_64 编译主机不链接（dlopen 动态加载）
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_link_libraries(ai_stream_nodes PRIVATE ${RKNN_LIBRARIES})
    else()
        target_link_libraries(ai_stream_nodes PRIVATE dl)
    endif()
endif()

# ==================== Ascend 配置 ====================
if(WITH_ASCEND)
    target_compile_definitions(ai_stream_nodes PRIVATE WITH_ASCEND)
    target_include_directories(ai_stream_nodes PRIVATE ${Ascend_INCLUDE_DIRS})
    target_link_libraries(ai_stream_nodes PRIVATE ${Ascend_LIBRARIES})
endif()

if(WITH_TRACK)
    target_include_directories(ai_stream_nodes
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/track
            ${PROJECT_SOURCE_DIR}/3rd_party/tracker
            )

    target_sources(ai_stream_nodes
        PRIVATE
            $<TARGET_OBJECTS:ai_stream_track>
    )
    target_link_libraries(ai_stream_nodes
        PUBLIC
            ai_stream_core
        PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,--whole-archive>
            ai_stream_hal
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,--no-whole-archive>
            ocsort
            bytetrack
            Eigen3::Eigen
    )
else()
    target_link_libraries(ai_stream_nodes
        PUBLIC
            ai_stream_core
        PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,--whole-archive>
            ai_stream_hal
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,--no-whole-archive>
    )
endif()

if(WITH_ALERT)
    target_include_directories(ai_stream_nodes
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/alert
            ${CMAKE_CURRENT_SOURCE_DIR}/../rules/alert
    )

    target_sources(ai_stream_nodes
        PRIVATE
            $<TARGET_OBJECTS:alert_node>
            $<TARGET_OBJECTS:alert_rules>
    )

    target_link_libraries(ai_stream_nodes

        PRIVATE
            nlohmann_json::nlohmann_json
    )
endif()

# Evidence node
add_subdirectory(evidence)
target_include_directories(ai_stream_nodes
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/evidence
)
target_sources(ai_stream_nodes
    PRIVATE
        $<TARGET_OBJECTS:evidence_node>
)
if(WITH_FTP)
    target_link_libraries(ai_stream_nodes
        PRIVATE
            CURL::libcurl
    )
endif()

# VLM 告警闸门 + 上报节点（依赖 libcurl）
if(WITH_VLM)
    add_subdirectory(gate)
    add_subdirectory(report)
    target_include_directories(ai_stream_nodes
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/gate
            ${CMAKE_CURRENT_SOURCE_DIR}/report
    )
    target_sources(ai_stream_nodes
        PRIVATE
            $<TARGET_OBJECTS:gate_node>
            $<TARGET_OBJECTS:report_node>
    )
    target_link_libraries(ai_stream_nodes
        PRIVATE
            CURL::libcurl
    )
endif()
