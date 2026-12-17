/*
 * Trimmed OpenCV module list for the JetPack 5 image.
 *
 * Ubuntu 20.04's libopencv-core-dev installs opencv_modules.hpp generated for
 * the full distribution build (calib3d, highgui, viz, cuda*, ...).  opencv.hpp
 * includes the headers for every HAVE_OPENCV_* module, but the JP5 image only
 * installs the modules used by ai_stream_pipeline.  Keeping this file in sync
 * with those modules lets <opencv2/opencv.hpp> compile without pulling in the
 * full VTK/Qt/Java development stack.
 */
#ifndef OPENCV_MODULES_HPP
#define OPENCV_MODULES_HPP

#define HAVE_OPENCV_CORE
#define HAVE_OPENCV_DNN
#define HAVE_OPENCV_IMGCODECS
#define HAVE_OPENCV_IMGPROC
#define HAVE_OPENCV_VIDEOIO

#endif
