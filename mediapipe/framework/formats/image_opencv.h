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
#ifndef MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_OPENCV_H_
#define MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_OPENCV_H_

#include <cstddef>
#include <cstdint>
#include <memory>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/port/opencv_core_inc.h"

namespace mediapipe {
namespace formats {

// Image to OpenCV helper conversion function.
// A view into existing data is created (zero copy).
// The pixel data remains owned and maintained by mediapipe::Image.
// When converting a const Image into a cv::Mat,
// the const modifier is lost.  The caller must be careful
// not to use the returned object to modify the data in a const Image,
// even though the returned data is mutable.
// Note: this returns a shared_ptr so it can keep the CPU memory referenced
// by the Mat alive.
std::shared_ptr<cv::Mat> MatView(const mediapipe::Image* image);

// Typed zero-copy OpenCV view of `image`. `T` may be either an element type
// (e.g. `uint8_t`, `cv::Vec3b`, `cv::Vec4b`, `float`) or a `cv::Mat_<...>`
// specialization (e.g. `cv::Mat1b`, `cv::Mat3b`, `cv::Mat4b`, `cv::Mat1f`).
// Crashes with `ABSL_CHECK` if `image` is null, its pixel data is null, or its
// format does not match `T`'s OpenCV type. Acquires a `PixelWriteLock`
// (downloading GPU data to CPU if needed) held by the returned `shared_ptr` to
// keep the referenced CPU pixel memory alive. Strips `const`, so callers must
// not modify pixel data through a view of a `const Image`. Returning
// `cv::Mat_<...>` preserves compile-time `FIXED_TYPE` metadata across
// `cv::InputArray` / `cv::OutputArray` boundaries.
template <typename T>
std::shared_ptr<typename internal::MatViewType<T>::MatType> MatView(
    const mediapipe::Image* image) {
  using ElemT = typename internal::MatViewType<T>::ElemType;
  using MatT = typename internal::MatViewType<T>::MatType;
  struct TypedMatWithPixelLock {
    explicit TypedMatWithPixelLock(mediapipe::Image* img) : lock(img) {}
    mediapipe::PixelWriteLock lock;
    MatT mat;
  };
  ABSL_CHECK(image != nullptr);
  ABSL_CHECK_EQ(internal::GetMatTypeForFormat(image->image_format()),
                static_cast<int>(cv::traits::Type<ElemT>::value));
  auto owner = std::make_shared<TypedMatWithPixelLock>(
      const_cast<mediapipe::Image*>(image));
  uint8_t* data_ptr = owner->lock.Pixels();
  ABSL_CHECK(data_ptr != nullptr);
  const int width_step = image->step();
  const size_t step =
      width_step > 0 ? static_cast<size_t>(width_step) : cv::Mat::AUTO_STEP;
  owner->mat = MatT(image->height(), image->width(),
                    reinterpret_cast<ElemT*>(data_ptr), step);
  return std::shared_ptr<MatT>(owner, &owner->mat);
}

}  // namespace formats
}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_FRAME_OPENCV_H_
