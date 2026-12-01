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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/port/gtest.h"

namespace mediapipe {
namespace tasks {
namespace vision {
namespace image_segmenter {
namespace {

// Quantizes a finite non-negative float32 value in [0.0, 1.0] to IEEE 754
// binary16 (round-to-nearest-even) and returns the widened float32 value.
float RoundToFloat16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if (bits == 0) {
    return 0.0f;
  }
  const int exp = static_cast<int>((bits >> 23) & 0xFF) - 127;
  uint32_t mantissa = bits & 0x7FFFFFu;
  // Round 23-bit mantissa to 10-bit binary16 mantissa (nearest-even).
  const uint32_t half_lsb = 1u << 12;
  const uint32_t round_bits = mantissa & ((1u << 13) - 1u);
  mantissa >>= 13;
  if (round_bits > half_lsb || (round_bits == half_lsb && (mantissa & 1u))) {
    ++mantissa;
  }
  int new_exp = exp;
  if (mantissa == (1u << 10)) {
    mantissa = 0;
    ++new_exp;
  }
  uint32_t rounded_bits =
      (static_cast<uint32_t>(new_exp + 127) << 23) | (mantissa << 13);
  float result = 0.0f;
  std::memcpy(&result, &rounded_bits, sizeof(result));
  return result;
}

TEST(NormalizeCategoryMaskToGray8Test,
     RecoversAll256HalfPrecisionClassIndices) {
  auto float_frame = std::make_shared<ImageFrame>(
      ImageFormat::VEC32F1, /*width=*/256, /*height=*/1,
      ImageFrame::kGlDefaultAlignmentBoundary);
  float* src = reinterpret_cast<float*>(float_frame->MutablePixelData());
  for (int k = 0; k < 256; ++k) {
    src[k] = RoundToFloat16(static_cast<float>(k) / 255.0f);
  }

  Image normalized = internal::NormalizeCategoryMaskToGray8(Image(float_frame));
  EXPECT_EQ(normalized.image_format(), ImageFormat::GRAY8);
  EXPECT_EQ(normalized.width(), 256);
  EXPECT_EQ(normalized.height(), 1);
  const ImageFrameSharedPtr out_frame = normalized.GetImageFrameSharedPtr();
  ASSERT_NE(out_frame, nullptr);
  const uint8_t* dst = out_frame->PixelData();
  for (int k = 0; k < 256; ++k) {
    EXPECT_EQ(dst[k], static_cast<uint8_t>(k)) << "class index " << k;
  }
}

TEST(NormalizeCategoryMaskToGray8Test, HandlesPaddedStrideAndSpecialValues) {
  constexpr int kWidth = 3;
  constexpr int kHeight = 2;
  auto float_frame = std::make_shared<ImageFrame>(
      ImageFormat::VEC32F1, kWidth, kHeight, /*alignment_boundary=*/64);
  ASSERT_GT(float_frame->WidthStep(), kWidth * 4);
  std::memset(float_frame->MutablePixelData(), 0xFF,
              static_cast<size_t>(float_frame->Height()) *
                  static_cast<size_t>(float_frame->WidthStep()));

  const float input[kHeight][kWidth] = {
      {-1.0f, std::numeric_limits<float>::quiet_NaN(),
       -std::numeric_limits<float>::infinity()},
      {1.5f, std::numeric_limits<float>::infinity(), 15.0f / 255.0f},
  };
  constexpr uint8_t kExpected[kHeight][kWidth] = {
      {0, 0, 0},
      {255, 255, 15},
  };
  for (int y = 0; y < kHeight; ++y) {
    float* row = reinterpret_cast<float*>(
        float_frame->MutablePixelData() +
        static_cast<size_t>(y) * static_cast<size_t>(float_frame->WidthStep()));
    for (int x = 0; x < kWidth; ++x) {
      row[x] = input[y][x];
    }
  }

  Image normalized = internal::NormalizeCategoryMaskToGray8(Image(float_frame));
  EXPECT_EQ(normalized.image_format(), ImageFormat::GRAY8);
  const ImageFrameSharedPtr out_frame = normalized.GetImageFrameSharedPtr();
  ASSERT_NE(out_frame, nullptr);
  EXPECT_TRUE(out_frame->IsContiguous());
  for (int y = 0; y < kHeight; ++y) {
    const uint8_t* row =
        out_frame->PixelData() +
        static_cast<size_t>(y) * static_cast<size_t>(out_frame->WidthStep());
    for (int x = 0; x < kWidth; ++x) {
      EXPECT_EQ(row[x], kExpected[y][x]) << "at (" << x << ", " << y << ")";
    }
  }
}

TEST(NormalizeCategoryMaskToGray8Test, PassesThroughGray8AndEmptyFrames) {
  auto gray_frame = std::make_shared<ImageFrame>(ImageFormat::GRAY8, 2, 1, 1);
  gray_frame->MutablePixelData()[0] = 7;
  gray_frame->MutablePixelData()[1] = 21;

  Image gray_out = internal::NormalizeCategoryMaskToGray8(Image(gray_frame));
  EXPECT_EQ(gray_out.image_format(), ImageFormat::GRAY8);
  EXPECT_EQ(gray_out.GetImageFrameSharedPtr()->PixelData()[0], 7);
  EXPECT_EQ(gray_out.GetImageFrameSharedPtr()->PixelData()[1], 21);

  auto empty_float =
      std::make_shared<ImageFrame>(ImageFormat::VEC32F1, 0, 0, 1);
  Image empty_out = internal::NormalizeCategoryMaskToGray8(Image(empty_float));
  EXPECT_EQ(empty_out.width(), 0);
  EXPECT_EQ(empty_out.height(), 0);
}

}  // namespace
}  // namespace image_segmenter
}  // namespace vision
}  // namespace tasks
}  // namespace mediapipe
