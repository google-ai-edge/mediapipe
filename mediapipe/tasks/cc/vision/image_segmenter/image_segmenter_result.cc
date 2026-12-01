/* Copyright 2026 The MediaPipe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "mediapipe/tasks/cc/vision/image_segmenter/image_segmenter_result.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"

namespace mediapipe {
namespace tasks {
namespace vision {
namespace image_segmenter {
namespace internal {

Image NormalizeCategoryMaskToGray8(const Image& mask) {
  if (mask.image_format() != ImageFormat::VEC32F1) {
    return mask;
  }
  const ImageFrameSharedPtr src_frame = mask.GetImageFrameSharedPtr();
  if (!src_frame || src_frame->IsEmpty()) {
    return mask;
  }
  const int width = src_frame->Width();
  const int height = src_frame->Height();
  auto gray_frame = std::make_shared<ImageFrame>(
      ImageFormat::GRAY8, width, height, /*alignment_boundary=*/1);
  const uint8_t* src_bytes = src_frame->PixelData();
  uint8_t* dst_bytes = gray_frame->MutablePixelData();
  const size_t src_step = static_cast<size_t>(src_frame->WidthStep());
  const size_t dst_step = static_cast<size_t>(gray_frame->WidthStep());
  for (int y = 0; y < height; ++y) {
    const float* src_row = reinterpret_cast<const float*>(
        src_bytes + static_cast<size_t>(y) * src_step);
    uint8_t* dst_row = dst_bytes + static_cast<size_t>(y) * dst_step;
    for (int x = 0; x < width; ++x) {
      const float normalized_value = src_row[x];
      const float clamped = std::isnan(normalized_value)
                                ? 0.0f
                                : std::clamp(normalized_value, 0.0f, 1.0f);
      dst_row[x] = static_cast<uint8_t>(std::lround(clamped * 255.0f));
    }
  }
  return Image(std::move(gray_frame));
}

}  // namespace internal
}  // namespace image_segmenter
}  // namespace vision
}  // namespace tasks
}  // namespace mediapipe
