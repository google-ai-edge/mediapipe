// Copyright 2022 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Helper functions for working with ImageFrame and OpenCV.
#ifndef MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_FRAME_OPENCV_H_
#define MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_FRAME_OPENCV_H_

#include <cstddef>
#include <cstdint>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/port/opencv_core_inc.h"

namespace mediapipe {
namespace formats {

namespace internal {
template <typename T>
struct MatViewType {
  using ElemType = T;
  using MatType = cv::Mat_<T>;
};

template <typename ElemT>
struct MatViewType<cv::Mat_<ElemT>> {
  using ElemType = ElemT;
  using MatType = cv::Mat_<ElemT>;
};

inline int GetMatTypeForFormat(ImageFormat::Format format) {
  switch (format) {
    case ImageFormat::GRAY8:
      return CV_8UC1;
    case ImageFormat::SRGB:
    case ImageFormat::LAB8:
      return CV_8UC3;
    case ImageFormat::SRGBA:
    case ImageFormat::SBGRA:
      return CV_8UC4;
    case ImageFormat::GRAY16:
      return CV_16UC1;
    case ImageFormat::SRGB48:
      return CV_16UC3;
    case ImageFormat::SRGBA64:
      return CV_16UC4;
    case ImageFormat::VEC32F1:
      return CV_32FC1;
    case ImageFormat::VEC32F2:
      return CV_32FC2;
    case ImageFormat::VEC32F4:
      return CV_32FC4;
    case ImageFormat::VEC16F1:
      return CV_16FC1;
    case ImageFormat::VEC16F2:
      return CV_16FC2;
    case ImageFormat::VEC16F4:
      return CV_16FC4;
    default:
      return -1;
  }
}
}  // namespace internal

// ImageFrame to OpenCV helper conversion function.
// A view into existing data is created (zero copy).
// When converting a const ImageFrame into a cv::Mat,
// the const modifier is lost.  The caller must be careful
// not to use the returned object to modify the data in a const ImageFrame,
// even though the returned data is mutable.
cv::Mat MatView(const ImageFrame* image);

// Typed zero-copy OpenCV view of `image`. `T` may be either an element type
// (e.g. `uint8_t`, `cv::Vec3b`, `cv::Vec4b`, `float`) or a `cv::Mat_<...>`
// specialization (e.g. `cv::Mat1b`, `cv::Mat3b`, `cv::Mat4b`, `cv::Mat1f`).
// Crashes with `ABSL_CHECK_EQ` if `image`'s format does not match `T`'s OpenCV
// type. Returning `cv::Mat_<...>` preserves compile-time `FIXED_TYPE` metadata
// across `cv::InputArray` / `cv::OutputArray` boundaries.
template <typename T>
typename internal::MatViewType<T>::MatType MatView(const ImageFrame* image) {
  using ElemT = typename internal::MatViewType<T>::ElemType;
  using MatT = typename internal::MatViewType<T>::MatType;
  ABSL_CHECK(image != nullptr);
  ABSL_CHECK_EQ(internal::GetMatTypeForFormat(image->Format()),
                static_cast<int>(cv::traits::Type<ElemT>::value));
  const size_t step = image->WidthStep() > 0
                          ? static_cast<size_t>(image->WidthStep())
                          : cv::Mat::AUTO_STEP;
  return MatT(
      image->Height(), image->Width(),
      reinterpret_cast<ElemT*>(const_cast<uint8_t*>(image->PixelData())), step);
}

}  // namespace formats
}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_FRAME_OPENCV_H_
