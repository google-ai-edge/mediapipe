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

#include "mediapipe/framework/formats/image_frame_opencv.h"

#include <cstdint>
#include <memory>
#include <type_traits>

#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_opencv.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/opencv_core_inc.h"

namespace mediapipe {
namespace {

// Set image_frame to a constant per-channel pix_value.
template <class T>
void SetToColor(const T* pix_value, ImageFrame* image_frame) {
  const int cols = image_frame->Width();
  const int rows = image_frame->Height();
  const int channels = image_frame->NumberOfChannels();
  const int width_padding =
      image_frame->WidthStep() / (sizeof(T)) - cols * channels;
  T* pixel = reinterpret_cast<T*>(image_frame->MutablePixelData());
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      for (int channel = 0; channel < channels; ++channel) {
        pixel[channel] = pix_value[channel];
      }
      pixel += channels;
    }
    pixel += width_padding;
  }
}

TEST(ImageFrameOpencvTest, ConvertToMat) {
  const int i_width = 123, i_height = 45;
  ImageFrame frame1(ImageFormat::GRAY8, i_width, i_height);
  ImageFrame frame2(ImageFormat::GRAY8, i_width, i_height);

  // Check adding constant images.
  const uint8_t frame1_val = 12;
  const uint8_t frame2_val = 34;
  SetToColor<uint8_t>(&frame1_val, &frame1);
  SetToColor<uint8_t>(&frame2_val, &frame2);
  // Get Mat wrapper around ImageFrame memory (zero copy).
  cv::Mat frame1_mat = formats::MatView(&frame1);
  cv::Mat frame2_mat = formats::MatView(&frame2);
  // Use OpenCV functions directly on ImageFrame data.
  cv::Mat frame_sum = frame1_mat + frame2_mat;
  const auto frame_avg = static_cast<int>(cv::mean(frame_sum)[0]);
  EXPECT_EQ(frame_avg, frame1_val + frame2_val);

  // Check setting min/max pixels.
  uint8_t* frame1_ptr = frame1.MutablePixelData();
  frame1_ptr[(i_width - 5) + (i_height - 5) * frame1.WidthStep()] = 1;
  frame1_ptr[(i_width - 6) + (i_height - 6) * frame1.WidthStep()] = 100;
  double min, max;
  cv::Point min_loc, max_loc;
  cv::minMaxLoc(frame1_mat, &min, &max, &min_loc, &max_loc);
  EXPECT_EQ(min, 1);
  EXPECT_EQ(min_loc.x, i_width - 5);
  EXPECT_EQ(min_loc.y, i_height - 5);
  EXPECT_EQ(max, 100);
  EXPECT_EQ(max_loc.x, i_width - 6);
  EXPECT_EQ(max_loc.y, i_height - 6);
}

TEST(ImageFrameOpencvTest, ConvertToIpl) {
  const int i_width = 123, i_height = 45;
  ImageFrame frame1(ImageFormat::GRAY8, i_width, i_height);
  ImageFrame frame2(ImageFormat::GRAY8, i_width, i_height);

  // Check adding constant images.
  const uint8_t frame1_val = 12;
  const uint8_t frame2_val = 34;
  SetToColor<uint8_t>(&frame1_val, &frame1);
  SetToColor<uint8_t>(&frame2_val, &frame2);
  const cv::Mat frame1_mat = formats::MatView(&frame1);
  const cv::Mat frame2_mat = formats::MatView(&frame2);
  const cv::Mat frame_sum = frame1_mat + frame2_mat;
  const auto frame_avg = static_cast<int>(cv::mean(frame_sum).val[0]);
  EXPECT_EQ(frame_avg, frame1_val + frame2_val);

  // Check setting min/max pixels.
  uint8_t* frame1_ptr = frame1.MutablePixelData();
  frame1_ptr[(i_width - 5) + (i_height - 5) * frame1.WidthStep()] = 1;
  frame1_ptr[(i_width - 6) + (i_height - 6) * frame1.WidthStep()] = 100;
  double min, max;
  cv::Point min_loc, max_loc;
  cv::minMaxLoc(frame1_mat, &min, &max, &min_loc, &max_loc);
  EXPECT_EQ(min, 1);
  EXPECT_EQ(min_loc.x, i_width - 5);
  EXPECT_EQ(min_loc.y, i_height - 5);
  EXPECT_EQ(max, 100);
  EXPECT_EQ(max_loc.x, i_width - 6);
  EXPECT_EQ(max_loc.y, i_height - 6);
}

TEST(ImageFrameOpencvTest, ImageFormats) {
  const int i_width = 123, i_height = 45;
  ImageFrame frame_g8(ImageFormat::GRAY8, i_width, i_height);
  ImageFrame frame_g16(ImageFormat::GRAY16, i_width, i_height);
  ImageFrame frame_v32f1(ImageFormat::VEC32F1, i_width, i_height);
  ImageFrame frame_v32f2(ImageFormat::VEC32F2, i_width, i_height);
  ImageFrame frame_v32f4(ImageFormat::VEC32F4, i_width, i_height);
  ImageFrame frame_v16f1(ImageFormat::VEC16F1, i_width, i_height);
  ImageFrame frame_v16f2(ImageFormat::VEC16F2, i_width, i_height);
  ImageFrame frame_v16f4(ImageFormat::VEC16F4, i_width, i_height);
  ImageFrame frame_c3(ImageFormat::SRGB, i_width, i_height);
  ImageFrame frame_c4(ImageFormat::SRGBA, i_width, i_height);

  cv::Mat mat_g8 = formats::MatView(&frame_g8);
  cv::Mat mat_g16 = formats::MatView(&frame_g16);
  cv::Mat mat_v32f1 = formats::MatView(&frame_v32f1);
  cv::Mat mat_v32f2 = formats::MatView(&frame_v32f2);
  cv::Mat mat_v32f4 = formats::MatView(&frame_v32f4);
  cv::Mat mat_v16f1 = formats::MatView(&frame_v16f1);
  cv::Mat mat_v16f2 = formats::MatView(&frame_v16f2);
  cv::Mat mat_v16f4 = formats::MatView(&frame_v16f4);
  cv::Mat mat_c3 = formats::MatView(&frame_c3);
  cv::Mat mat_c4 = formats::MatView(&frame_c4);

  EXPECT_EQ(mat_g8.type(), CV_8UC1);
  EXPECT_EQ(mat_g16.type(), CV_16UC1);
  EXPECT_EQ(mat_v32f1.type(), CV_32FC1);
  EXPECT_EQ(mat_v32f2.type(), CV_32FC2);
  EXPECT_EQ(mat_v32f4.type(), CV_32FC4);
  EXPECT_EQ(mat_v16f1.type(), CV_16FC1);
  EXPECT_EQ(mat_v16f2.type(), CV_16FC2);
  EXPECT_EQ(mat_v16f4.type(), CV_16FC4);
  EXPECT_EQ(mat_c3.type(), CV_8UC3);
  EXPECT_EQ(mat_c4.type(), CV_8UC4);
}

TEST(ImageFrameOpencvTest, TypedMatViewPreservesStaticTypesAndZeroCopy) {
  ImageFrame frame_g8(ImageFormat::GRAY8, 31, 17);
  ImageFrame frame_srgb(ImageFormat::SRGB, 31, 17);
  ImageFrame frame_srgba(ImageFormat::SRGBA, 31, 17);
  ImageFrame frame_f32(ImageFormat::VEC32F1, 31, 17);

  auto mat_g8_elem = formats::MatView<uint8_t>(&frame_g8);
  auto mat_g8_mat = formats::MatView<cv::Mat1b>(&frame_g8);
  auto mat_srgb = mediapipe::formats::MatView<cv::Vec3b>(&frame_srgb);
  auto mat_srgba = formats::MatView<cv::Mat4b>(&frame_srgba);
  auto mat_f32 = formats::MatView<float>(&frame_f32);

  static_assert(std::is_same_v<decltype(mat_g8_elem), cv::Mat1b>);
  static_assert(std::is_same_v<decltype(mat_g8_mat), cv::Mat1b>);
  static_assert(std::is_same_v<decltype(mat_srgb), cv::Mat3b>);
  static_assert(std::is_same_v<decltype(mat_srgba), cv::Mat4b>);
  static_assert(std::is_same_v<decltype(mat_f32), cv::Mat1f>);

  EXPECT_TRUE(cv::OutputArray(mat_srgb).fixedType());

  mat_srgb(5, 7) = cv::Vec3b(11, 22, 33);
  const uint8_t* row = frame_srgb.PixelData() + 5 * frame_srgb.WidthStep();
  EXPECT_EQ(row[7 * 3 + 0], 11);
  EXPECT_EQ(row[7 * 3 + 1], 22);
  EXPECT_EQ(row[7 * 3 + 2], 33);

  auto shared_frame = std::make_shared<ImageFrame>(ImageFormat::SRGB, 19, 13);
  Image image(shared_frame);
  auto img_mat = formats::MatView<cv::Vec3b>(&image);
  auto img_mat_typed = formats::MatView<cv::Mat3b>(&image);
  static_assert(std::is_same_v<decltype(img_mat), std::shared_ptr<cv::Mat3b>>);
  static_assert(
      std::is_same_v<decltype(img_mat_typed), std::shared_ptr<cv::Mat3b>>);
  EXPECT_TRUE(cv::OutputArray(*img_mat).fixedType());
  (*img_mat)(2, 3) = cv::Vec3b(44, 55, 66);
  const uint8_t* img_row =
      shared_frame->PixelData() + 2 * shared_frame->WidthStep();
  EXPECT_EQ(img_row[3 * 3 + 0], 44);
  EXPECT_EQ(img_row[3 * 3 + 1], 55);
  EXPECT_EQ(img_row[3 * 3 + 2], 66);
  EXPECT_EQ((*img_mat_typed)(2, 3), cv::Vec3b(44, 55, 66));
}

TEST(ImageFrameOpencvTest, TypedMatViewAdditionalFormats) {
  ImageFrame frame_g16(ImageFormat::GRAY16, 11, 7);
  ImageFrame frame_srgb48(ImageFormat::SRGB48, 11, 7);
  ImageFrame frame_srgba64(ImageFormat::SRGBA64, 11, 7);
  ImageFrame frame_v32f2(ImageFormat::VEC32F2, 11, 7);
  ImageFrame frame_v32f4(ImageFormat::VEC32F4, 11, 7);
  ImageFrame frame_lab8(ImageFormat::LAB8, 11, 7);
  ImageFrame frame_sbgra(ImageFormat::SBGRA, 11, 7);

  auto mat_g16 = formats::MatView<uint16_t>(&frame_g16);
  auto mat_srgb48 = formats::MatView<cv::Vec3w>(&frame_srgb48);
  auto mat_srgba64 = formats::MatView<cv::Vec4w>(&frame_srgba64);
  auto mat_v32f2 = formats::MatView<cv::Vec2f>(&frame_v32f2);
  auto mat_v32f4 = formats::MatView<cv::Vec4f>(&frame_v32f4);
  auto mat_lab8 = formats::MatView<cv::Vec3b>(&frame_lab8);
  auto mat_sbgra = formats::MatView<cv::Vec4b>(&frame_sbgra);

  static_assert(std::is_same_v<decltype(mat_g16), cv::Mat1w>);
  static_assert(std::is_same_v<decltype(mat_srgb48), cv::Mat3w>);
  static_assert(std::is_same_v<decltype(mat_srgba64), cv::Mat4w>);
  static_assert(std::is_same_v<decltype(mat_v32f2), cv::Mat2f>);
  static_assert(std::is_same_v<decltype(mat_v32f4), cv::Mat4f>);
  static_assert(std::is_same_v<decltype(mat_lab8), cv::Mat3b>);
  static_assert(std::is_same_v<decltype(mat_sbgra), cv::Mat4b>);

  EXPECT_EQ(mat_g16.type(), CV_16UC1);
  EXPECT_EQ(mat_srgb48.type(), CV_16UC3);
  EXPECT_EQ(mat_srgba64.type(), CV_16UC4);
  EXPECT_EQ(mat_v32f2.type(), CV_32FC2);
  EXPECT_EQ(mat_v32f4.type(), CV_32FC4);
  EXPECT_EQ(mat_lab8.type(), CV_8UC3);
  EXPECT_EQ(mat_sbgra.type(), CV_8UC4);
}

TEST(ImageFrameOpencvTest, TypedMatViewZeroWidthStep) {
  ImageFrame empty_frame(ImageFormat::GRAY8, 0, 0);
  ASSERT_EQ(empty_frame.WidthStep(), 0);
  cv::Mat1b empty_mat = formats::MatView<uint8_t>(&empty_frame);
  EXPECT_EQ(empty_mat.rows, 0);
  EXPECT_EQ(empty_mat.cols, 0);
  EXPECT_EQ(empty_mat.type(), CV_8UC1);

  auto empty_shared = std::make_shared<ImageFrame>(ImageFormat::GRAY8, 0, 0,
                                                   /*alignment_boundary=*/1);
  ASSERT_EQ(empty_shared->WidthStep(), 0);
  Image empty_image(empty_shared);
  std::shared_ptr<cv::Mat1b> empty_img_mat =
      formats::MatView<uint8_t>(&empty_image);
  EXPECT_EQ(empty_img_mat->rows, 0);
  EXPECT_EQ(empty_img_mat->cols, 0);
  EXPECT_EQ(empty_img_mat->type(), CV_8UC1);
}

TEST(ImageFrameOpencvTest, TypedMatViewInvalidInputsCheckFail) {
  ImageFrame frame_g8(ImageFormat::GRAY8, 31, 17);
  auto shared_frame = std::make_shared<ImageFrame>(ImageFormat::SRGB, 19, 13);
  Image image(shared_frame);
  ImageFrame unknown_frame;
  Image unknown_image;
  const ImageFrame* null_frame = nullptr;
  const Image* null_image = nullptr;

  EXPECT_DEATH(formats::MatView<cv::Vec3b>(&frame_g8), "Check failed");
  EXPECT_DEATH(formats::MatView<cv::Vec4b>(&image), "Check failed");
  EXPECT_DEATH(formats::MatView<uint8_t>(null_frame), "Check failed");
  EXPECT_DEATH(formats::MatView<uint8_t>(null_image), "Check failed");
  EXPECT_DEATH(formats::MatView<uint8_t>(&unknown_frame), "Check failed");
  EXPECT_DEATH(formats::MatView<uint8_t>(&unknown_image), "Check failed");
}

}  // namespace
}  // namespace mediapipe
