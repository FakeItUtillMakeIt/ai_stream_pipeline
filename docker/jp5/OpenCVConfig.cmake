# ==============================================================================
# OpenCV 4.2 package config for the JetPack 5 image
# ------------------------------------------------------------------------------
# Ubuntu 20.04 ships OpenCV split into module packages.  The stock
# OpenCVConfig.cmake exported by libopencv-dev references every module built
# for the distribution (including VTK/Qt/Java modules), so installing only the
# modules used by ai_stream_pipeline makes find_package(OpenCV) fail while it
# checks for files that are not installed.
#
# This config imports just the modules installed in docker/Dockerfile.jp5:
#   core imgproc imgcodecs videoio dnn (+ optional freetype)
# It exposes the imported targets the project links against and preserves the
# upstream inter-module link dependencies (e.g. videoio -> imgcodecs), plus
# opencv_freetype when the Dockerfile has extracted it from
# libopencv-contrib-dev / libopencv-contrib4.2.
# ==============================================================================

set(OpenCV_VERSION "4.2.0")
set(OpenCV_VERSION_MAJOR 4)
set(OpenCV_VERSION_MINOR 2)
set(OpenCV_VERSION_PATCH 0)

set(OpenCV_INCLUDE_DIRS "/usr/include/opencv4")
if(EXISTS "/usr/include/freetype2")
    list(APPEND OpenCV_INCLUDE_DIRS "/usr/include/freetype2")
endif()

set(OpenCV_LIBS "")
set(OpenCV_FOUND TRUE)

# 模块 -> 上游 OpenCV 的 PUBLIC 依赖（OpenCVModules.cmake 中的
# INTERFACE_LINK_LIBRARIES；必须保留，否则使用 videoio/imgcodecs 的目标在
# 链接阶段会缺 cv::imread/imwrite/imencode 等符号）。
set(_OPENCV_MODULE_DEPS
    "core|"
    "imgproc|core"
    "imgcodecs|imgproc,core"
    "videoio|imgcodecs,imgproc,core"
    "dnn|core,imgproc"
    "freetype|imgproc,core")
foreach(_entry ${_OPENCV_MODULE_DEPS})
    string(REPLACE "|" ";" _parts "${_entry}")
    list(GET _parts 0 _mod)
    list(GET _parts 1 _raw_deps)
    string(REPLACE "," ";" _deps "${_raw_deps}")
    find_library(OpenCV_${_mod}_LIBRARY
        NAMES opencv_${_mod}
        PATHS /usr/lib/aarch64-linux-gnu
        NO_DEFAULT_PATH)
    if(OpenCV_${_mod}_LIBRARY)
        set(OpenCV_${_mod}_FOUND TRUE)
        if(NOT TARGET opencv_${_mod})
            add_library(opencv_${_mod} SHARED IMPORTED)
            set(_link_interfaces "")
            foreach(_dep ${_deps})
                if(_dep)
                    list(APPEND _link_interfaces opencv_${_dep})
                endif()
            endforeach()
            set_target_properties(opencv_${_mod} PROPERTIES
                IMPORTED_LOCATION "${OpenCV_${_mod}_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${OpenCV_INCLUDE_DIRS}"
                INTERFACE_LINK_LIBRARIES "${_link_interfaces}")
        endif()
        list(APPEND OpenCV_LIBS opencv_${_mod})
    else()
        set(OpenCV_${_mod}_FOUND FALSE)
    endif()
endforeach()

set(OpenCV_LIBRARIES "${OpenCV_LIBS}")

foreach(_comp ${OpenCV_FIND_COMPONENTS})
    if(NOT OpenCV_${_comp}_FOUND)
        set(OpenCV_FOUND FALSE)
    endif()
endforeach()
