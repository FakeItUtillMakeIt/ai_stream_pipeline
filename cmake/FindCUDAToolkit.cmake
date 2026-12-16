# ==============================================================================
# FindCUDAToolkit 兼容层
# ------------------------------------------------------------------------------
# FindCUDAToolkit 从 CMake 3.17 才开始内置，而本项目最低支持 3.16（例如 Jetson
# 上 Ubuntu 20.04 自带的 CMake 3.16.3）。在旧版本 CMake 上，根据 nvcc 的位置
# 手工合成项目用到的 CUDA::* 导入目标，使 find_package(CUDAToolkit) 可用。
# ==============================================================================

# 新版 CMake 直接委托给内置模块（本文件位于 CMAKE_MODULE_PATH，会优先于内置模块）
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.17
   AND EXISTS "${CMAKE_ROOT}/Modules/FindCUDAToolkit.cmake")
    include("${CMAKE_ROOT}/Modules/FindCUDAToolkit.cmake")
    return()
endif()

# 通常顶层 CMakeLists.txt 已通过 enable_language(CUDA) 设置好编译器；这里兜底查找
if(NOT CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER
        NAMES nvcc
        HINTS $ENV{CUDA_HOME} $ENV{CUDA_PATH} /usr/local/cuda
        PATH_SUFFIXES bin)
endif()

if(NOT CMAKE_CUDA_COMPILER)
    set(CUDAToolkit_FOUND FALSE)
    return()
endif()

get_filename_component(_cuda_bin_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
get_filename_component(CUDAToolkit_ROOT "${_cuda_bin_dir}" DIRECTORY)
set(CUDAToolkit_INCLUDE_DIR "${CUDAToolkit_ROOT}/include")
if(CMAKE_CUDA_COMPILER_VERSION)
    set(CUDAToolkit_VERSION "${CMAKE_CUDA_COMPILER_VERSION}")
endif()

# 库目录：桌面 Linux 在 lib64/lib，Jetson 等交叉布局在 targets/<triple>/lib
set(_cuda_lib_hints
    "${CUDAToolkit_ROOT}/lib64"
    "${CUDAToolkit_ROOT}/lib"
)
file(GLOB _cuda_target_lib_dirs LIST_DIRECTORIES true
    "${CUDAToolkit_ROOT}/targets/*/lib")
list(APPEND _cuda_lib_hints ${_cuda_target_lib_dirs})

# 包含目录：Jetson 上部分头文件只在 targets/<triple>/include 下
set(_cuda_include_dirs "${CUDAToolkit_INCLUDE_DIR}")
file(GLOB _cuda_target_include_dirs LIST_DIRECTORIES true
    "${CUDAToolkit_ROOT}/targets/*/include")
list(APPEND _cuda_include_dirs ${_cuda_target_include_dirs})

# 本项目用到的 CUDA 组件（与内置 FindCUDAToolkit 提供的目标名一致）
foreach(_cuda_lib cudart cublas cusolver nppc nppig nppicc)
    if(NOT TARGET CUDA::${_cuda_lib})
        find_library(CUDAToolkit_${_cuda_lib}_LIBRARY
            NAMES ${_cuda_lib}
            HINTS ${_cuda_lib_hints})
        if(NOT CUDAToolkit_${_cuda_lib}_LIBRARY)
            message(FATAL_ERROR
                "CMake ${CMAKE_VERSION} 没有内置 FindCUDAToolkit，且在 "
                "${CUDAToolkit_ROOT} 下找不到 lib${_cuda_lib}.so。"
                "请安装完整的 CUDA Toolkit，或升级 CMake 到 3.17 及以上。")
        endif()
        add_library(CUDA::${_cuda_lib} UNKNOWN IMPORTED GLOBAL)
        set_target_properties(CUDA::${_cuda_lib} PROPERTIES
            IMPORTED_LOCATION "${CUDAToolkit_${_cuda_lib}_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${_cuda_include_dirs}")
    endif()
endforeach()

set(CUDAToolkit_FOUND TRUE)
