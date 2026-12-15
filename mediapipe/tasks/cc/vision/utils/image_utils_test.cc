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
#include <fstream>
#include <ios>
#include <memory>
#include <string>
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

std::string WriteTempBytes(const std::string& filename,
                           const std::vector<uint8_t>& bytes) {
  const std::string path = testing::TempDir() + "/" + filename;
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  out.close();
  return path;
}

std::vector<uint8_t> MakeSoftimagePicPoC() {
  std::vector<uint8_t> data = {0x53, 0x80, 0xF6, 0x34};
  data.resize(88, 0);
  data.insert(data.end(), {'P', 'I', 'C', 'T'});
  // width=1, height=1, ratio=0, fields=0, pad=0
  data.insert(data.end(), {0x00, 0x01, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0});
  // packet: chained=0, size=8, type=99 (invalid), channel=0xE0 (RGB, no alpha)
  data.insert(data.end(), {0x00, 0x08, 0x63, 0xE0});
  return data;
}

TEST(DecodeImageFromFileTest, RejectsUnsupportedImageFormats) {
  const std::string pic_path =
      WriteTempBytes("malformed_pic_poc.pic", MakeSoftimagePicPoC());
  absl::StatusOr<Image> pic_result = DecodeImageFromFile(pic_path);
  EXPECT_EQ(pic_result.status().code(), absl::StatusCode::kInvalidArgument);

  const std::string gif_path = WriteTempBytes(
      "test.gif", {'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0, 0, 0, 0, 0});
  EXPECT_EQ(DecodeImageFromFile(gif_path).status().code(),
            absl::StatusCode::kInvalidArgument);

  const std::string hdr_path = WriteTempBytes(
      "test.hdr", {'#', '?', 'R', 'A', 'D', 'I', 'A', 'N', 'C', 'E', '\n'});
  EXPECT_EQ(DecodeImageFromFile(hdr_path).status().code(),
            absl::StatusCode::kInvalidArgument);

  const std::string pnm_path = WriteTempBytes(
      "test.ppm",
      {'P', '6', '\n', '1', ' ', '1', '\n', '2', '5', '5', '\n', 0, 0, 0});
  EXPECT_EQ(DecodeImageFromFile(pnm_path).status().code(),
            absl::StatusCode::kInvalidArgument);

  const std::string psd_path = WriteTempBytes(
      "test.psd",
      {'8', 'B', 'P', 'S', 0, 1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1});
  EXPECT_EQ(DecodeImageFromFile(psd_path).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(DecodeImageFromFileTest, DecodesSupportedBmpAndTgaFiles) {
  // Minimal 1x1 24-bit uncompressed BMP (58 bytes).
  const std::vector<uint8_t> bmp_bytes = {
      'B', 'M', 58, 0, 0, 0, 0, 0, 0, 0,    54,   0,    0,    0,  40,
      0,   0,   0,  1, 0, 0, 0, 1, 0, 0,    0,    1,    0,    24, 0,
      0,   0,   0,  0, 4, 0, 0, 0, 0, 0,    0,    0,    0,    0,  0,
      0,   0,   0,  0, 0, 0, 0, 0, 0, 0x10, 0x20, 0x30, 0x00,
  };
  const std::string bmp_path = WriteTempBytes("valid_1x1.bmp", bmp_bytes);
  absl::StatusOr<Image> bmp_image = DecodeImageFromFile(bmp_path);
  ASSERT_TRUE(bmp_image.ok()) << bmp_image.status();
  EXPECT_EQ(bmp_image->width(), 1);
  EXPECT_EQ(bmp_image->height(), 1);
  EXPECT_EQ(bmp_image->channels(), 3);

  // Minimal 1x1 24-bit uncompressed TGA (21 bytes).
  const std::vector<uint8_t> tga_bytes = {
      0, 0, 2, 0, 0, 0,  0,    0,    0,    0,    0,
      0, 1, 0, 1, 0, 24, 0x20, 0x10, 0x20, 0x30,
  };
  const std::string tga_path = WriteTempBytes("valid_1x1.tga", tga_bytes);
  absl::StatusOr<Image> tga_image = DecodeImageFromFile(tga_path);
  ASSERT_TRUE(tga_image.ok()) << tga_image.status();
  EXPECT_EQ(tga_image->width(), 1);
  EXPECT_EQ(tga_image->height(), 1);
  EXPECT_EQ(tga_image->channels(), 3);
}

}  // namespace
}  // namespace mediapipe::tasks::vision::utils
