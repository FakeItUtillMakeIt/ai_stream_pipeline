# ==============================================================================
# ai_stream_pipeline - Top-level CMakeLists.txt
# ==============================================================================
cmake_minimum_required(VERSION 3.16)
project(ai_stream_pipeline
    VERSION 1.0.0
    DESCRIPTION "Modular AI-driven video stream processing pipeline"
    LANGUAGES CXX
)

# 使用 <PACKAGE>_ROOT 变量（如 FFMPEG_ROOT）作为 find_package 的搜索根，
# 避免 CMake 3.27+ 的 CMP0144 开发警告刷屏
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "ai_stream_pipeline currently supports Linux only; use a Linux target or add a platform port first")
endif()

# 交叉编译（CMAKE_FIND_ROOT_PATH_MODE=ONLY）时，源码树内的 find_* 候选路径
# 需要登记为合法 root，否则会被 reroot 而失效（如 3rd_party 内置 SDK 库）
list(APPEND CMAKE_FIND_ROOT_PATH "${CMAKE_SOURCE_DIR}")

# ------------------------------------------------------------------------------
# 1. 选项配置
# ------------------------------------------------------------------------------
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build, options are: Debug Release MinSizeRel RelWithDebInfo.")
option(BUILD_HTTP_SERVER "Build HTTP API server executable" ON)
option(BUILD_TESTS       "Build unit and integration tests" OFF)
option(BUILD_EXAMPLES    "Build example applications" ON)
option(BUILD_TOOLS       "Build development tools (benchmark)" ON)
option(ENABLE_COVERAGE   "Enable code coverage instrumentation" OFF)
option(INSTALL_HEADERS   "Install public headers" ON)

# 推理后端选项
# 注：ONNX Runtime 支持（原 WITH_ONNX）已移除——环境中无 ONNXRuntime 且无对应节点实现，
# 如需引入请同时提供 onnx_infer 节点代码与依赖查找模块
option(WITH_TENSORRT     "Enable TensorRT inference support" OFF)

# GPU 加速选项
option(WITH_CUDA "Enable CUDA support for GPU acceleration" OFF)
option(WITH_NPP "Deprecated no-op (NPP is enabled via WITH_CUDA)" OFF)
# Intel/AMD VAAPI 硬件编解码：仅依赖 FFmpeg 的 VAAPI hwaccel 与运行时驱动，
# 不需要链接 libva；运行时按 /dev/dri/renderD* 可访问性自动启用。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
    set(_WITH_VAAPI_DEFAULT ON)
else()
    set(_WITH_VAAPI_DEFAULT OFF)
endif()
option(WITH_VAAPI "Enable VAAPI hardware video decode/encode (Intel/AMD GPU)" ${_WITH_VAAPI_DEFAULT})

# Intel iGPU 推理（OpenVINO C API）：找到 OpenVINO 后启用检测引擎
option(WITH_OPENVINO "Enable Intel OpenVINO inference backend (CPU/GPU)" OFF)

# 新平台推理后端
option(WITH_RKNN  "Enable RKNN inference support (RK3588)" OFF)
option(WITH_ASCEND "Enable Ascend CANN inference support" OFF)
option(WITH_HORIZON "Enable Horizon BPU inference support (RDK S100P)" OFF)
option(RKNN_ALLOW_X86_SIMULATOR "Allow RKNN backend on x86_64 for simulator-only builds" OFF)

# CPU fallback：无 GPU 时用 CPU 实现预处理/后处理/绘制
option(WITH_CPU_FALLBACK "Deprecated no-op (CPU fallback backends are always built)" ON)

option(WITH_TRACK "Enable tracking node" ON)
option(WITH_ALERT "Enable alert node" ON)
option(WITH_FTP "Enable FTP upload (libcurl)" ON)
option(WITH_VLM "Enable VLM gate & report nodes (needs libcurl)" ON)

# ------------------------------------------------------------------------------
# 2. 全局编译设置
# ------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA 语言按需启用
if(WITH_CUDA)
    # nvcc 通常不在默认 PATH（如 Jetson 上的 /usr/local/cuda/bin）。
    # 先按 PATH 查找，保持 x86 上 module/环境选择 CUDA 版本的既有行为；
    # 只有 PATH 里找不到时才探测常见安装路径，避免 enable_language 失败后污染缓存。
    if(NOT CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER MATCHES "NOTFOUND$")
        find_program(CMAKE_CUDA_COMPILER NAMES nvcc)
    endif()
    if(NOT CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER MATCHES "NOTFOUND$")
        find_program(CMAKE_CUDA_COMPILER
            NAMES nvcc
            HINTS
                $ENV{CUDA_HOME}
                $ENV{CUDA_PATH}
                /usr/local/cuda
                /usr/local/cuda-13
                /usr/local/cuda-12
            PATH_SUFFIXES bin
        )
    endif()
    if(NOT CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER MATCHES "NOTFOUND$")
        message(FATAL_ERROR
            "WITH_CUDA=ON but nvcc was not found. Install the CUDA toolkit or "
            "point CMake at it with -DCMAKE_CUDA_COMPILER=/path/to/nvcc "
            "(e.g. /usr/local/cuda/bin/nvcc), and make sure it is on PATH.")
    endif()

    # 之前失败配置可能把空的 CMAKE_CUDA_ARCHITECTURES 写进缓存，
    # 这种情况下 enable_language 会直接报 "must be non-empty"，需先清除。
    if(DEFINED CACHE{CMAKE_CUDA_ARCHITECTURES}
       AND CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        unset(CMAKE_CUDA_ARCHITECTURES CACHE)
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
    set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS ON)

    # 旧版 nvcc（如 CUDA 11.x）不认识 -pthread 等宿主编译器参数
    # （spdlog 的 Threads::Threads 会经链接接口传播到 CUDA 编译命令行）。
    # nvcc 支持该选项时，把未知参数转发给宿主编译器而不是直接报错。
    execute_process(
        COMMAND ${CMAKE_CUDA_COMPILER} --help
        OUTPUT_VARIABLE _nvcc_help_output
        ERROR_VARIABLE _nvcc_help_output)
    if(_nvcc_help_output MATCHES "forward-unknown-to-host-compiler")
        string(APPEND CMAKE_CUDA_FLAGS " --forward-unknown-to-host-compiler")
    endif()
    unset(_nvcc_help_output)
endif()

# 导出 compile_commands.json（用于 IDE 和 clang-tidy）
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 默认构建类型为 Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 覆盖率编译标志
if(ENABLE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fprofile-arcs -ftest-coverage")
    endif()
endif()

# 将 cmake/ 目录加入模块搜索路径
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# 安装目录变量（需在所有 add_subdirectory 之前定义，供子目录 install 规则使用）
include(GNUInstallDirs)

# ------------------------------------------------------------------------------
# 3. 依赖管理
# ------------------------------------------------------------------------------
include(cmake/dependencies.cmake)

# 查找或获取基础依赖（spdlog, nlohmann_json）
# 顺序：仓库内置源码（离线可构建）→ 系统安装 → GitHub FetchContent
set(SPDLOG_BUNDLED_DIR "${CMAKE_SOURCE_DIR}/3rd_party/spdlog")
if(EXISTS "${SPDLOG_BUNDLED_DIR}/CMakeLists.txt")
    message(STATUS "Using bundled spdlog: ${SPDLOG_BUNDLED_DIR}")
    set(SPDLOG_BUILD_SHARED ON CACHE BOOL "" FORCE)
    set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
    set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
    set(SPDLOG_BUILD_BENCH OFF CACHE BOOL "" FORCE)
    add_subdirectory("${SPDLOG_BUNDLED_DIR}" "${CMAKE_BINARY_DIR}/3rd_party/spdlog")
    # 供后续 install 规则复用
    set(spdlog_SOURCE_DIR "${SPDLOG_BUNDLED_DIR}")
    set(SPDLOG_FETCHED TRUE)
else()
    find_package(spdlog QUIET)
    if(NOT spdlog_FOUND)
        message(STATUS "System spdlog not found, fetching v1.9.2 from GitHub...")
        include(FetchContent)
        FetchContent_Declare(
            spdlog
            GIT_REPOSITORY https://github.com/gabime/spdlog.git
            GIT_TAG v1.9.2
            GIT_SHALLOW TRUE
        )
        set(SPDLOG_BUILD_SHARED ON CACHE BOOL "" FORCE)
        set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(spdlog)
        # 注意：FetchContent_MakeAvailable 会自动创建 spdlog::spdlog 目标
        # 设置一个变量表示使用FetchContent版本
        set(SPDLOG_FETCHED TRUE)
    else()
        find_package(spdlog REQUIRED)
        set(SPDLOG_FETCHED FALSE)
    endif()
endif()

# FetchContent 方式获取的 spdlog 是普通（非 find_package 导入）目标，
# 无法被 install(EXPORT) 引用，否则生成阶段报
# "requires target spdlog that is not in any export set"。
# 因此把 spdlog 一并加入导出集并随包安装（含头文件）。
if(SPDLOG_FETCHED)
    set_target_properties(spdlog PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES
            "$<BUILD_INTERFACE:${spdlog_SOURCE_DIR}/include>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )
    install(TARGETS spdlog
        EXPORT ai_stream_pipeline-targets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(DIRECTORY ${spdlog_SOURCE_DIR}/include/spdlog
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
endif()

# 不再需要再次 find_package(spdlog REQUIRED)
# 直接使用 spdlog::spdlog 目标
find_package(nlohmann_json REQUIRED)

# 视频/图像处理核心依赖
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio dnn)

# 可选的 OpenCV freetype 模块（用于中文绘制等高级文本渲染）
# 当系统安装了 opencv_freetype 组件时，OpenCVConfig.cmake 会导出 opencv_freetype target
if(TARGET opencv_freetype)
    set(HAVE_OPENCV_FREETYPE TRUE)
    message(STATUS "OpenCV freetype module available")
else()
    set(HAVE_OPENCV_FREETYPE FALSE)
    message(STATUS "OpenCV freetype module not found, text rendering will use cv::putText fallback")
endif()
find_package(FFmpeg REQUIRED COMPONENTS avcodec avformat avutil swscale)

# FTP上传依赖（可选）——与 spdlog 同策略：
# 优先系统 libcurl，找不到则从 GitHub FetchContent 拉取构建
set(CURL_FETCHED FALSE)   # 供安装包配置模板使用，确保始终有定义
if(WITH_FTP)
    find_package(CURL QUIET)
    if(CURL_FOUND)
        message(STATUS "Found CURL: ${CURL_LIBRARIES}")
        set(CURL_FETCHED FALSE)
    else()
        message(STATUS "System CURL not found, fetching libcurl from GitHub...")
        include(FetchContent)
        # curl 默认启用 OpenSSL 后端；系统缺少 OpenSSL 开发包时
        # find_package(OpenSSL REQUIRED) 会直接失败，这里回退到无 TLS 构建，
        # 保证 FTP 上传（明文）可用；HTTPS/FTPS 需安装 libssl-dev 后重配。
        find_package(OpenSSL QUIET)
        if(NOT OpenSSL_FOUND)
            message(WARNING
                "OpenSSL development files not found: libcurl will be built "
                "without TLS. HTTPS/FTPS transfers (e.g. VLM reporting) will "
                "fail at runtime. Install libssl-dev (and libcurl4-openssl-dev) "
                "to enable TLS.")
            set(CURL_USE_OPENSSL OFF CACHE BOOL "" FORCE)
        else()
            # 之前无 OpenSSL 时可能把 OFF 写进缓存，装上开发包后要恢复 TLS
            set(CURL_USE_OPENSSL ON CACHE BOOL "" FORCE)
        endif()
        FetchContent_Declare(
            curl
            GIT_REPOSITORY https://github.com/curl/curl.git
            GIT_TAG curl-8_7_1
            GIT_SHALLOW TRUE
        )
        # 最小化构建：仅静态 libcurl，禁用测试/示例与不必要协议，
        # 避免拉入 OpenSSL/PSL 等额外依赖（FTP/FTPS 无需 TLS 后端也可用）
        set(BUILD_CURL_EXE OFF CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
        set(CURL_DISABLE_LDAP ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_LDAPS ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_DICT ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_TELNET ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_TFTP ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_POP3 ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_IMAP ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_SMTP ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_GOPHER ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_SMB ON CACHE BOOL "" FORCE)
        set(CURL_DISABLE_MQTT ON CACHE BOOL "" FORCE)
        set(CURL_USE_LIBPSL OFF CACHE BOOL "" FORCE)
        set(CURL_USE_LIBSSH2 OFF CACHE BOOL "" FORCE)
        set(CURL_USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
        # 仅本子工程内静态构建 + 位置无关（静态库要链接进共享的 ai_stream_nodes，
        # 必须 -fPIC），不污染全局 BUILD_SHARED_LIBS
        set(_saved_build_shared_libs "${BUILD_SHARED_LIBS}")
        set(_had_position_independent FALSE)
        if(DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
            set(_had_position_independent TRUE)
            set(_saved_position_independent "${CMAKE_POSITION_INDEPENDENT_CODE}")
        endif()
        set(BUILD_SHARED_LIBS OFF)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        FetchContent_MakeAvailable(curl)
        set(BUILD_SHARED_LIBS "${_saved_build_shared_libs}")
        # 必须恢复为“未定义”而不是空字符串：CMAKE_POSITION_INDEPENDENT_CODE
        # 一旦被定义为空值，后续 SHARED 目标将不再默认加 -fPIC
        if(_had_position_independent)
            set(CMAKE_POSITION_INDEPENDENT_CODE "${_saved_position_independent}")
        else()
            unset(CMAKE_POSITION_INDEPENDENT_CODE)
        endif()
        # curl 的 CMake 自带 CURL::libcurl 别名（普通目标，PRIVATE 链接无需导出）
        if(NOT TARGET CURL::libcurl)
            add_library(CURL::libcurl ALIAS libcurl)
        endif()
        set(CURL_FETCHED TRUE)
    endif()
else()
    message(STATUS "FTP upload disabled (WITH_FTP=OFF)")
endif()

# VLM gate/report 也依赖 libcurl，但不能绑死 WITH_FTP：FTP 关时单独找一次系统 curl。
# 找不到就跳过 VLM 节点编译（不阻断整包构建）。
if(WITH_VLM AND NOT TARGET CURL::libcurl)
    find_package(CURL QUIET)
    if(CURL_FOUND)
        message(STATUS "VLM: found system CURL ${CURL_VERSION_STRING}")
    else()
        message(STATUS "VLM gate/report disabled: libcurl not found")
        set(WITH_VLM OFF)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # 注意：此前此处有 -Wl,--allow-multiple-definition 全局 hack，
    # 用于掩盖 FFmpeg/libgcc 相关的符号重复定义问题，已移除。
    # 若链接报 multiple definition，请定位具体重复符号并修复根因。
    message(STATUS "FFmpeg libgcc workaround removed; link errors will surface root cause")
endif()

# HTTP 服务依赖（如果构建 HTTP 服务器）
if(BUILD_HTTP_SERVER)
    set(HTTPLIB_BUNDLED_DIR "${CMAKE_SOURCE_DIR}/3rd_party/httplib")
    if(EXISTS "${HTTPLIB_BUNDLED_DIR}/httplib.h")
        message(STATUS "Using bundled cpp-httplib: ${HTTPLIB_BUNDLED_DIR}")
        add_library(httplib_bundled INTERFACE)
        target_include_directories(httplib_bundled INTERFACE "${HTTPLIB_BUNDLED_DIR}")
        add_library(httplib::httplib ALIAS httplib_bundled)
        find_package(ZLIB QUIET)
        if(ZLIB_FOUND)
            target_link_libraries(httplib_bundled INTERFACE ZLIB::ZLIB)
            target_compile_definitions(httplib_bundled INTERFACE CPPHTTPLIB_ZLIB_SUPPORT)
        endif()
    else()
        include(FetchContent)
        FetchContent_Declare(
            httplib
            GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
            GIT_TAG        v0.14.3   # 或者使用最新的稳定版本
        )
        FetchContent_MakeAvailable(httplib)
        # 注意：FetchContent 之后，httplib 的目标名称通常是 httplib::httplib
    endif()
endif()

# 推理后端可选依赖
if(WITH_TENSORRT)
    if(NOT WITH_CUDA)
        message(FATAL_ERROR "WITH_TENSORRT requires WITH_CUDA=ON")
    endif()
    find_package(TensorRT QUIET)
    if(TensorRT_FOUND)
        message(STATUS "Found TensorRT: ${TensorRT_INCLUDE_DIRS}")
    else()
        message(WARNING "TensorRT not found. TensorRT inference node will be disabled.")
        set(WITH_TENSORRT OFF)
    endif()
endif()

if(WITH_CUDA)
    # CUDA 架构：未显式指定时通过 nvidia-smi 探测本机 GPU 计算能力（如 8.6 → 86），
    # 并钳制到当前 nvcc 支持的范围内（如 CUDA 12.6 不支持 compute_120）
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        find_program(NVIDIA_SMI nvidia-smi)
        set(_GPU_ARCH "")
        if(NVIDIA_SMI)
            execute_process(COMMAND ${NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                            OUTPUT_VARIABLE _GPU_COMPUTE_CAP
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_QUIET RESULT_VARIABLE _NVSMI_RET)
            if(_NVSMI_RET EQUAL 0 AND _GPU_COMPUTE_CAP MATCHES "([0-9]+)\\.([0-9]+)")
                string(REPLACE "." "" _GPU_ARCH "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
            endif()
        endif()

        # 钳制到 nvcc 支持的最高不超过探测值/默认值的架构
        execute_process(COMMAND ${CMAKE_CUDA_COMPILER} --list-gpu-arch
                        OUTPUT_VARIABLE _NVCC_ARCH_LIST
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET RESULT_VARIABLE _NVCC_LIST_RET)
        set(_SUPPORTED_ARCHS "")
        if(_NVCC_LIST_RET EQUAL 0)
            string(REPLACE "\n" ";" _NVCC_ARCH_LINES "${_NVCC_ARCH_LIST}")
            foreach(_line ${_NVCC_ARCH_LINES})
                if(_line MATCHES "compute_([0-9]+)")
                    list(APPEND _SUPPORTED_ARCHS "${CMAKE_MATCH_1}")
                endif()
            endforeach()
        endif()

        set(_TARGET_ARCH "")
        if(NOT _GPU_ARCH STREQUAL "")
            set(_TARGET_ARCH "${_GPU_ARCH}")
            message(STATUS "Detected GPU compute capability ${_GPU_ARCH}")
        else()
            set(_TARGET_ARCH "80")
            message(STATUS "No GPU detected, defaulting to CUDA arch 80")
        endif()

        if(_SUPPORTED_ARCHS)
            # 数值比较取最大值（list(SORT) 是字典序，会把 90 排在 121 之后）
            set(_MAX_SUPPORTED "")
            foreach(_arch ${_SUPPORTED_ARCHS})
                if(_MAX_SUPPORTED STREQUAL "" OR _arch GREATER _MAX_SUPPORTED)
                    set(_MAX_SUPPORTED "${_arch}")
                endif()
            endforeach()
            if(_GPU_ARCH GREATER _MAX_SUPPORTED)
                message(WARNING
                    "Local GPU compute capability ${_GPU_ARCH} exceeds max architecture "
                    "${_MAX_SUPPORTED} supported by ${CMAKE_CUDA_COMPILER} "
                    "(CUDA ${CMAKE_CUDA_COMPILER_VERSION}). Building for ${_MAX_SUPPORTED}; "
                    "the binary may not run on this GPU. Upgrade CUDA toolkit to support it.")
                set(_TARGET_ARCH "${_MAX_SUPPORTED}")
            endif()
        endif()

        set(CMAKE_CUDA_ARCHITECTURES "${_TARGET_ARCH}" CACHE STRING "CUDA architectures" FORCE)
        message(STATUS "Using CUDA arch: ${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()

# RKNN 后端（RK3588）
if(WITH_RKNN)
    find_package(RKNN QUIET)
    if(RKNN_FOUND)
        message(STATUS "Found RKNN: ${RKNN_INCLUDE_DIRS}")
    else()
        message(WARNING "RKNN not found. RKNN inference node will be disabled.")
        set(WITH_RKNN OFF)
    endif()
endif()

# Ascend CANN 后端
if(WITH_ASCEND)
    find_package(Ascend QUIET)
    if(Ascend_FOUND)
        message(STATUS "Found Ascend CANN: ${Ascend_INCLUDE_DIRS}")
    else()
        message(WARNING "Ascend CANN not found. Ascend inference node will be disabled.")
        set(WITH_ASCEND OFF)
    endif()
endif()

# Horizon BPU 后端（RDK S100P）
if(WITH_HORIZON)
    find_package(HorizonDNN QUIET)
    if(HORIZON_DNN_FOUND)
        message(STATUS "Found Horizon DNN: ${HORIZON_DNN_INCLUDE_DIRS}")
    else()
        message(WARNING "Horizon DNN not found. Horizon BPU inference node will be disabled.")
        set(WITH_HORIZON OFF)
    endif()
endif()

# OpenVINO 推理后端（Intel CPU/iGPU/NPU，C API，支持 pip wheel / 官方 Runtime）
if(WITH_OPENVINO)
    find_package(OpenVINO QUIET)
    if(OpenVINO_FOUND)
        message(STATUS "Found OpenVINO: ${OPENVINO_INCLUDE_DIRS}")
    else()
        message(WARNING "OpenVINO not found. Intel OpenVINO inference backend will be disabled "
                        "(set OPENVINO_ROOT or install openvino runtime).")
        set(WITH_OPENVINO OFF)
    endif()
endif()

if(WITH_TRACK)
    find_package(Eigen3 QUIET)
    if(EIGEN3_FOUND)
        message(STATUS "Found Eigen3: ${EIGEN3_INCLUDE_DIR}")
        add_subdirectory(${PROJECT_SOURCE_DIR}/3rd_party/tracker)
    else()
        message(WARNING "Eigen3 not found. Tracking node will be disabled.")
        set(WITH_TRACK OFF)
    endif()
endif()

if(WITH_ALERT)
    add_subdirectory(src/rules/alert)
    add_subdirectory(src/nodes/alert)
endif()

# 测试依赖
if(BUILD_TESTS)
    find_package(GTest REQUIRED)
    include(GoogleTest)
endif()

# ------------------------------------------------------------------------------
# 4. 核心库构建
# ------------------------------------------------------------------------------
add_subdirectory(src/core)

# 公开头文件目录
target_include_directories(ai_stream_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${OpenCV_INCLUDE_DIRS}
        ${spdlog_INCLUDE_DIRS}
)

# 核心库链接基础依赖
target_link_libraries(ai_stream_core
    PUBLIC
        spdlog::spdlog
        nlohmann_json::nlohmann_json
    PRIVATE
        opencv_core
        opencv_imgproc
)

# 设置核心库属性
set_target_properties(ai_stream_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    EXPORT_NAME core
)

# ------------------------------------------------------------------------------
# 4.5 硬件抽象层（HAL）
# ------------------------------------------------------------------------------
add_subdirectory(src/hal)

# ------------------------------------------------------------------------------
# 5. 节点库构建（插件）
# ------------------------------------------------------------------------------
add_subdirectory(src/nodes)


target_link_libraries(ai_stream_nodes
    PUBLIC
        ai_stream_core
        ai_stream_hal
    PRIVATE
        opencv_core
        opencv_imgproc
        opencv_videoio
        FFmpeg::FFmpeg
)

# 条件链接 OpenCV freetype 模块
if(HAVE_OPENCV_FREETYPE)
    target_link_libraries(ai_stream_nodes PRIVATE opencv_freetype)
    target_compile_definitions(ai_stream_nodes PRIVATE HAVE_OPENCV_FREETYPE)
endif()

# 条件链接推理后端
if(WITH_TENSORRT)
    target_compile_definitions(ai_stream_nodes PRIVATE WITH_TENSORRT)
    target_include_directories(ai_stream_nodes PRIVATE ${TensorRT_INCLUDE_DIRS})
    target_link_libraries(ai_stream_nodes PRIVATE ${TensorRT_LIBRARIES} nvinfer_plugin)
endif()

# ------------------------------------------------------------------------------
# 6. HTTP 服务器可执行文件
# ------------------------------------------------------------------------------
if(BUILD_HTTP_SERVER)
    add_subdirectory(src/http)
    
    target_link_libraries(http_server
        PRIVATE
            ai_stream_core
            ai_stream_nodes
            httplib::httplib
    )
    
    # 如果节点库使用了 whole-archive，这里要关闭
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_link_options(http_server PRIVATE -Wl,--no-whole-archive)
    endif()
endif()

# ------------------------------------------------------------------------------
# 7. 测试
# ------------------------------------------------------------------------------
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ------------------------------------------------------------------------------
# 8. 示例
# ------------------------------------------------------------------------------
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ------------------------------------------------------------------------------
# 8.5 开发工具
# ------------------------------------------------------------------------------
if(BUILD_TOOLS)
    add_subdirectory(tools/benchmark)
endif()

# ------------------------------------------------------------------------------
# 9. 安装规则
# ------------------------------------------------------------------------------
include(GNUInstallDirs)

# 安装公开头文件
if(INSTALL_HEADERS)
    install(DIRECTORY include/ai_stream
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        COMPONENT devel
    )
    # 公开头文件（node.h / i_alert_rule.h）依赖 utils/ 下的 header-only 工具
    install(DIRECTORY utils/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/utils
        COMPONENT devel
        FILES_MATCHING PATTERN "*.h"
    )
endif()

# 安装核心库和节点库（跟踪库仅在启用时存在，需一并导出以满足 PRIVATE 链接依赖）
set(_INSTALL_EXPORT_TARGETS ai_stream_core ai_stream_nodes ai_stream_hal)
if(WITH_TRACK)
    list(APPEND _INSTALL_EXPORT_TARGETS ocsort bytetrack)
endif()


install(TARGETS ${_INSTALL_EXPORT_TARGETS}
    EXPORT ai_stream_pipeline-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# 安装 HTTP 服务器
if(BUILD_HTTP_SERVER)
    install(TARGETS http_server
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

# 安装 CMake 导出文件
install(EXPORT ai_stream_pipeline-targets
    FILE ai_stream_pipelineTargets.cmake
    NAMESPACE ai_stream_pipeline::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ai_stream_pipeline
)

# 生成并安装版本文件与包配置文件
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ai_stream_pipelineConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ai_stream_pipelineConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ai_stream_pipelineConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ai_stream_pipeline
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/ai_stream_pipelineConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ai_stream_pipelineConfigVersion.cmake"
    # 自定义 Find 模块随包安装，供 Config 的 find_dependency 使用
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindFFmpeg.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindTensorRT.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindRKNN.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindAscend.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindHorizonDNN.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindOpenVINO.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ai_stream_pipeline
)

# 安装运行时配置文件目录
install(DIRECTORY config/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/ai_stream_pipeline/config
    COMPONENT runtime
)

# ------------------------------------------------------------------------------
# 10. 输出构建摘要
# ------------------------------------------------------------------------------
message(STATUS "")
message(STATUS "=== ai_stream_pipeline Configuration Summary ===")
message(STATUS "  Build type:           ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard:         ${CMAKE_CXX_STANDARD}")
message(STATUS "  HTTP Server:          ${BUILD_HTTP_SERVER}")
message(STATUS "  Build tests:          ${BUILD_TESTS}")
message(STATUS "  Build examples:       ${BUILD_EXAMPLES}")
message(STATUS "  CUDA support:         ${WITH_CUDA}")
message(STATUS "  TensorRT support:     ${WITH_TENSORRT}")
message(STATUS "  VAAPI codec support:  ${WITH_VAAPI}")
message(STATUS "  OpenVINO inference:   ${WITH_OPENVINO}")
message(STATUS "  RKNN support:         ${WITH_RKNN}")
message(STATUS "  Ascend support:       ${WITH_ASCEND}")
message(STATUS "  Horizon BPU support:  ${WITH_HORIZON}")
message(STATUS "  CPU fallback:         ${WITH_CPU_FALLBACK}")
message(STATUS "  WITH_FTP:             ${WITH_FTP}")
message(STATUS "  Install prefix:       ${CMAKE_INSTALL_PREFIX}")
message(STATUS "===============================================")
