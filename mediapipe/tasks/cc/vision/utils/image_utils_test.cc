/* Copyright 2022 The MediaPipe Authors.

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

#include "mediapipe/tasks/cc/vision/utils/image_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "absl/status/status.h"    // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gmock.h"
#include "mediapipe/framework/port/gtest.h"

namespace mediapipe::tasks::vision::utils {
namespace {

using ::mediapipe::Tensor;

TEST(ImageUtilsTest, FailedImageFromBuffer) {
  constexpr int width = 1;
  constexpr int height = 1;
  constexpr int max_channels = 1;
  const std::vector<uint8_t> buffer(width * height * max_channels, 0);

  const ImageFormat::Format format = ImageFormat::UNKNOWN;
  const absl::StatusOr<Image> image =
      CreateImageFromBuffer(format, &buffer[0], width, height);
  EXPECT_EQ(image.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(image.status().message(),
            "Expected image of SRGB, SRGBA or SBGRA format, but found 0.");
}

TEST(ImageUtilsTest, FailedGetImageLikeTensorShape) {
  Tensor tensor(Tensor::ElementType::kFloat32, Tensor::Shape{9});

  auto shape = GetImageLikeTensorShape(tensor);
  EXPECT_EQ(shape.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(shape.status().message(),
            "Tensor should have 2, 3, or 4 dims, received: 1");
}

class ImageUtilsParamTest
    : public ::testing::TestWithParam<ImageFormat::Format> {};

TEST_P(ImageUtilsParamTest, SuccessfulImageFromBuffer) {
  constexpr int width = 4;
  constexpr int height = 4;
  constexpr int max_channels = 4;
  const std::vector<uint8_t> buffer(width * height * max_channels, 0);

  const ImageFormat::Format format = GetParam();
  const absl::StatusOr<Image> image =
      CreateImageFromBuffer(format, &buffer[0], width, height);
  EXPECT_TRUE(image.status().ok());
  EXPECT_EQ(image->GetImageFrameSharedPtr()->Format(), format);
  EXPECT_EQ(image->GetImageFrameSharedPtr()->Width(), width);
  EXPECT_EQ(image->GetImageFrameSharedPtr()->Height(), height);
}

INSTANTIATE_TEST_SUITE_P(ImageUtilsTests, ImageUtilsParamTest,
                         testing::Values(ImageFormat::SRGB, ImageFormat::SRGBA,
                                         ImageFormat::SBGRA));

TEST(NormalizeSrgbaMaskToVec32F1Test, HandlesPaddedRowStrideAndBoundaryValues) {
  constexpr int kWidth = 3;
  constexpr int kHeight = 2;
  // 16-byte row alignment pads 3 * 4 = 12 bytes/row out to 16 bytes/row.
  auto srgba_frame =
      std::make_shared<ImageFrame>(ImageFormat::SRGBA, kWidth, kHeight,
                                   ImageFrame::kDefaultAlignmentBoundary);
  ASSERT_GT(srgba_frame->WidthStep(), kWidth * 4);
  std::memset(srgba_frame->MutablePixelData(), 0xAB,
              static_cast<size_t>(srgba_frame->Height()) *
                  static_cast<size_t>(srgba_frame->WidthStep()));

  constexpr uint8_t kRedValues[kHeight][kWidth] = {{0, 127, 255},
                                                   {1, 128, 254}};
  for (int y = 0; y < kHeight; ++y) {
    uint8_t* row =
        srgba_frame->MutablePixelData() +
        static_cast<size_t>(y) * static_cast<size_t>(srgba_frame->WidthStep());
    for (int x = 0; x < kWidth; ++x) {
      row[4 * x + 0] = kRedValues[y][x];
      row[4 * x + 1] = 17;
      row[4 * x + 2] = 99;
      row[4 * x + 3] = 200;
    }
  }

  Image converted = NormalizeSrgbaMaskToVec32F1(Image(srgba_frame));
  EXPECT_EQ(converted.image_format(), ImageFormat::VEC32F1);
  EXPECT_EQ(converted.width(), kWidth);
  EXPECT_EQ(converted.height(), kHeight);
  ImageFrameSharedPtr out_frame = converted.GetImageFrameSharedPtr();
  for (int y = 0; y < kHeight; ++y) {
    const float* out_row = reinterpret_cast<const float*>(
        out_frame->PixelData() +
        static_cast<size_t>(y) * static_cast<size_t>(out_frame->WidthStep()));
    for (int x = 0; x < kWidth; ++x) {
      EXPECT_FLOAT_EQ(out_row[x],
                      static_cast<float>(kRedValues[y][x]) / 255.0f);
    }
  }
}

TEST(NormalizeSrgbaMaskToVec32F1Test, PassesThroughVec32F1Unchanged) {
  auto float_frame =
      std::make_shared<ImageFrame>(ImageFormat::VEC32F1, 2, 1, 1);
  float* data = reinterpret_cast<float*>(float_frame->MutablePixelData());
  data[0] = 0.25f;
  data[1] = 0.75f;

  Image input(float_frame);
  Image output = NormalizeSrgbaMaskToVec32F1(input);
  EXPECT_EQ(output.image_format(), ImageFormat::VEC32F1);
  const float* out_data = reinterpret_cast<const float*>(
      output.GetImageFrameSharedPtr()->PixelData());
  EXPECT_FLOAT_EQ(out_data[0], 0.25f);
  EXPECT_FLOAT_EQ(out_data[1], 0.75f);
}

TEST(NormalizeSrgbaMaskToVec32F1Test, HandlesEmptyMaskSafely) {
  auto empty_srgba = std::make_shared<ImageFrame>(ImageFormat::SRGBA, 0, 0, 1);
  Image output = NormalizeSrgbaMaskToVec32F1(Image(empty_srgba));
  EXPECT_EQ(output.width(), 0);
  EXPECT_EQ(output.height(), 0);
}

}  // namespace
}  // namespace mediapipe::tasks::vision::utils
