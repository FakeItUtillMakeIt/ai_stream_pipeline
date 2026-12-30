# src/nodes/report/CMakeLists.txt

set(REPORT_SOURCES
    report_sink_node.cpp
    report_outbox.cpp
)

add_library(report_node OBJECT ${REPORT_SOURCES})
set_target_properties(report_node PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(report_node
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${OpenCV_INCLUDE_DIRS}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/nodes
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include/ai_stream/nodes
)

target_link_libraries(report_node
    PUBLIC
        nlohmann_json::nlohmann_json
        ai_stream_core
    PRIVATE
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
        CURL::libcurl
        FFmpeg::FFmpeg
)

target_compile_features(report_node PRIVATE cxx_std_17)
