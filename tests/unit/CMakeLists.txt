# tests/unit/CMakeLists.txt
# 核心框架单元测试（不依赖 GPU/CUDA/TensorRT，仅链接 ai_stream_core）

add_executable(test_core
    temp_environment.cpp
    core/test_bounded_queue.cpp
    core/test_queued_node.cpp
    core/test_pipeline.cpp
    core/test_packet.cpp
    core/test_metrics.cpp
    core/test_alert_catalog.cpp
    core/test_alert_history.cpp
    core/test_inference_scheduler.cpp
    core/test_encoder_budget.cpp
    core/test_trt_engine_check.cpp
    core/test_alert_store_patch.cpp
)

target_include_directories(test_core PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_core PRIVATE
    ai_stream_core
    ai_stream_hal
    GTest::gtest
    GTest::gtest_main
)

gtest_discover_tests(test_core)

# 节点层测试（链接 ai_stream_nodes，含 fusion/tracker 等逻辑）
add_executable(test_nodes
    temp_environment.cpp
    nodes/test_fusion.cpp
    nodes/test_tracker_match.cpp
    nodes/test_falling_rule.cpp
    nodes/test_alert_semantics.cpp
    nodes/test_alert_node.cpp
    nodes/test_source_lifecycle.cpp
    nodes/test_ffmpeg_decode.cpp
    nodes/test_detection_scheduler.cpp
    nodes/test_engine_pool.cpp
    nodes/test_shared_batch_worker.cpp
    nodes/test_encoder_packet_tap.cpp
    nodes/test_encoded_packet_muxer.cpp
    nodes/test_evidence_recorder.cpp
    nodes/test_ai_sampler.cpp
    nodes/test_overlay_merge.cpp
    nodes/test_media_color.cpp
    nodes/test_rtmp_sink_budget.cpp
    nodes/test_resize_normalize_sampling.cpp
    nodes/test_snapshot_decode.cpp
    nodes/test_node_metrics.cpp
    nodes/test_vlm_response.cpp
)

if(WITH_VLM)
    target_sources(test_nodes PRIVATE nodes/test_report_outbox.cpp)
endif()

target_compile_definitions(test_nodes PRIVATE
    TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data"
)

# 测试数据缺失时提前告警（file-source 相关用例会失败）
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/tests/data/sample_5s.mp4")
    message(WARNING "Test data tests/data/sample_5s.mp4 not found; file-source tests may fail")
endif()

target_include_directories(test_nodes PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/nodes
    ${PROJECT_SOURCE_DIR}/src/nodes/fusion
    ${PROJECT_SOURCE_DIR}/src/nodes/track
)

target_link_libraries(test_nodes PRIVATE
    ai_stream_nodes
    ai_stream_core
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
    FFmpeg::FFmpeg
    GTest::gtest
    GTest::gtest_main
)

gtest_discover_tests(test_nodes)

# 关系解码器的 host 端回归测试。纯逻辑，不依赖 GPU 与模型文件——
# 这些断言锁住的正是"只有真跑模型才会暴露、且不报错"的坑。
add_executable(test_relation_decode
    nodes/test_relation_decode.cpp
    ${PROJECT_SOURCE_DIR}/src/hal/infer/common/relation_decode.cpp
)

target_include_directories(test_relation_decode PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/hal/infer/common
)

add_test(NAME test_relation_decode COMMAND test_relation_decode)
