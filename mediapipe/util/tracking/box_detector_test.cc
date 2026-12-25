// Copyright 2026 The MediaPipe Authors.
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

#include "mediapipe/util/tracking/box_detector.h"

#include <memory>
#include <vector>

#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/opencv_core_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/util/tracking/box_detector.pb.h"
#include "mediapipe/util/tracking/box_tracker.pb.h"

namespace mediapipe {
namespace {

TimedBoxProtoList MakeReacquisitionBoxList() {
  TimedBoxProtoList tracked_boxes;
  TimedBoxProto* box = tracked_boxes.add_box();
  box->set_id(0);
  box->set_left(0.05f);
  box->set_right(0.95f);
  box->set_top(0.05f);
  box->set_bottom(0.95f);
  box->set_rotation(0.0f);
  box->set_reacquisition(true);
  return tracked_boxes;
}

cv::Mat MakeCheckerboardRgb(int width, int height, const cv::Vec3b& color_a,
                            const cv::Vec3b& color_b, int cell_size) {
  cv::Mat image(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const bool use_a = ((x / cell_size) + (y / cell_size)) % 2 == 0;
      image.at<cv::Vec3b>(y, x) = use_a ? color_a : color_b;
    }
  }
  return image;
}

cv::Mat MakeMultiColorPatternRgb(int width, int height, int cell_size) {
  cv::Mat image(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int tx = x / cell_size;
      const int ty = y / cell_size;
      const int variant = (tx * 7 + ty * 13) % 4;
      if (variant == 0) {
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 10, 10);
      } else if (variant == 1) {
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(10, 10, 255);
      } else if (variant == 2) {
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(220, 40, 20);
      } else {
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(20, 60, 200);
      }
    }
  }
  return image;
}

std::vector<float> ExtractIndexedKeypoints(const cv::Mat& image,
                                           const BoxDetectorOptions& options) {
  std::unique_ptr<BoxDetectorInterface> detector =
      BoxDetectorInterface::Create(options);
  TimedBoxProtoList detected_boxes;
  detector->DetectAndAddBox(image, MakeReacquisitionBoxList(),
                            /*timestamp_msec=*/0, &detected_boxes);
  const BoxDetectorIndex index = detector->ObtainBoxDetectorIndex();
  if (index.box_entry_size() == 0 ||
      index.box_entry(0).frame_entry_size() == 0) {
    return {};
  }
  const auto& keypoints = index.box_entry(0).frame_entry(0).keypoints();
  return std::vector<float>(keypoints.begin(), keypoints.end());
}

TEST(BoxDetectorTest, ThreeChannelRgbMatchesFourChannelRgbaAndGrayscale) {
  const cv::Mat rgb =
      MakeMultiColorPatternRgb(/*width=*/256, /*height=*/256, /*cell_size=*/16);
  cv::Mat rgba;
  cv::cvtColor(rgb, rgba, cv::COLOR_RGB2RGBA);
  cv::Mat gray;
  cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);

  BoxDetectorOptions options;
  const std::vector<float> rgb_keypoints =
      ExtractIndexedKeypoints(rgb, options);
  const std::vector<float> rgba_keypoints =
      ExtractIndexedKeypoints(rgba, options);
  const std::vector<float> gray_keypoints =
      ExtractIndexedKeypoints(gray, options);

  ASSERT_FALSE(rgb_keypoints.empty());
  EXPECT_EQ(rgb_keypoints, rgba_keypoints);
  EXPECT_EQ(rgb_keypoints, gray_keypoints);

  // Confirm conversion does not depend on the alpha channel value.
  cv::Mat rgba_half_alpha = rgba.clone();
  for (int y = 0; y < rgba_half_alpha.rows; ++y) {
    for (int x = 0; x < rgba_half_alpha.cols; ++x) {
      rgba_half_alpha.at<cv::Vec4b>(y, x)[3] = 128;
    }
  }
  EXPECT_EQ(rgb_keypoints, ExtractIndexedKeypoints(rgba_half_alpha, options));
}

TEST(BoxDetectorTest, UsesRgbWeightsForLuminanceNotBgr) {
  // Rec.601 grayscale conversion gives Y(255, 0, 0) = 76 and Y(0, 0, 255) = 29.
  // Under COLOR_BGR2GRAY those weights swap, inverting contrast against grays
  // 29 and 76.
  const cv::Vec3b kPureRed(255, 0, 0);
  const cv::Vec3b kPureBlue(0, 0, 255);
  const cv::Vec3b kBlueLumaGray(29, 29, 29);
  const cv::Vec3b kRedLumaGray(76, 76, 76);

  BoxDetectorOptions options;

  // Red on gray-29 has high contrast (76 vs 29) in RGB, zero contrast in BGR.
  const cv::Mat red_on_29_rgb =
      MakeCheckerboardRgb(256, 256, kPureRed, kBlueLumaGray, /*cell_size=*/16);
  cv::Mat red_on_29_rgba;
  cv::cvtColor(red_on_29_rgb, red_on_29_rgba, cv::COLOR_RGB2RGBA);
  const std::vector<float> red_on_29_rgb_kp =
      ExtractIndexedKeypoints(red_on_29_rgb, options);
  const std::vector<float> red_on_29_rgba_kp =
      ExtractIndexedKeypoints(red_on_29_rgba, options);
  EXPECT_FALSE(red_on_29_rgb_kp.empty());
  EXPECT_EQ(red_on_29_rgb_kp, red_on_29_rgba_kp);

  // Blue on gray-29 is isoluminant (29 vs 29) in RGB, high contrast in BGR.
  const cv::Mat blue_on_29_rgb =
      MakeCheckerboardRgb(256, 256, kPureBlue, kBlueLumaGray, /*cell_size=*/16);
  cv::Mat blue_on_29_rgba;
  cv::cvtColor(blue_on_29_rgb, blue_on_29_rgba, cv::COLOR_RGB2RGBA);
  EXPECT_TRUE(ExtractIndexedKeypoints(blue_on_29_rgb, options).empty());
  EXPECT_TRUE(ExtractIndexedKeypoints(blue_on_29_rgba, options).empty());

  // Red on gray-76 is isoluminant (76 vs 76) in RGB, high contrast in BGR.
  const cv::Mat red_on_76_rgb =
      MakeCheckerboardRgb(256, 256, kPureRed, kRedLumaGray, /*cell_size=*/16);
  cv::Mat red_on_76_rgba;
  cv::cvtColor(red_on_76_rgb, red_on_76_rgba, cv::COLOR_RGB2RGBA);
  EXPECT_TRUE(ExtractIndexedKeypoints(red_on_76_rgb, options).empty());
  EXPECT_TRUE(ExtractIndexedKeypoints(red_on_76_rgba, options).empty());

  // Blue on gray-76 has high contrast (29 vs 76) in RGB, zero contrast in BGR.
  const cv::Mat blue_on_76_rgb =
      MakeCheckerboardRgb(256, 256, kPureBlue, kRedLumaGray, /*cell_size=*/16);
  cv::Mat blue_on_76_rgba;
  cv::cvtColor(blue_on_76_rgb, blue_on_76_rgba, cv::COLOR_RGB2RGBA);
  const std::vector<float> blue_on_76_rgb_kp =
      ExtractIndexedKeypoints(blue_on_76_rgb, options);
  const std::vector<float> blue_on_76_rgba_kp =
      ExtractIndexedKeypoints(blue_on_76_rgba, options);
  EXPECT_FALSE(blue_on_76_rgb_kp.empty());
  EXPECT_EQ(blue_on_76_rgb_kp, blue_on_76_rgba_kp);
}

TEST(BoxDetectorTest, DownscaledThreeChannelRgbMatchesFourChannelRgba) {
  const cv::Mat rgb =
      MakeMultiColorPatternRgb(/*width=*/320, /*height=*/240, /*cell_size=*/16);
  cv::Mat rgba;
  cv::cvtColor(rgb, rgba, cv::COLOR_RGB2RGBA);
  cv::Mat gray;
  cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);

  BoxDetectorOptions options;
  options.mutable_image_query_settings()->set_pyramid_bottom_size(160);

  const std::vector<float> rgb_keypoints =
      ExtractIndexedKeypoints(rgb, options);
  const std::vector<float> rgba_keypoints =
      ExtractIndexedKeypoints(rgba, options);
  const std::vector<float> gray_keypoints =
      ExtractIndexedKeypoints(gray, options);

  ASSERT_FALSE(rgb_keypoints.empty());
  EXPECT_EQ(rgb_keypoints, rgba_keypoints);
  EXPECT_EQ(rgb_keypoints, gray_keypoints);
}

}  // namespace
}  // namespace mediapipe
