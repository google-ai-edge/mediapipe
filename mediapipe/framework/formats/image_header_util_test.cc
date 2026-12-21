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

#include "mediapipe/framework/formats/image_header_util.h"

#include <cstdint>
#include <vector>

#include "mediapipe/framework/port/gtest.h"

namespace mediapipe {
namespace {

TEST(ImageHeaderUtilTest, RejectsNullOrTruncated) {
  EXPECT_FALSE(IsSupportedImageHeader(nullptr, 18));
  const uint8_t empty[] = {0xFF};
  EXPECT_FALSE(IsSupportedImageHeader(empty, 0));
  EXPECT_FALSE(IsSupportedImageHeader(empty, 1));
}

TEST(ImageHeaderUtilTest, AcceptsPngAndJpegHeaders) {
  const uint8_t png[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  EXPECT_TRUE(IsSupportedImageHeader(png, sizeof(png)));

  const uint8_t jpeg[] = {0xFF, 0xD8};
  EXPECT_TRUE(IsSupportedImageHeader(jpeg, sizeof(jpeg)));

  const uint8_t jpeg_padded[] = {0xFF, 0xFF, 0xFF, 0xD8};
  EXPECT_TRUE(IsSupportedImageHeader(jpeg_padded, sizeof(jpeg_padded)));

  const uint8_t not_jpeg[] = {0xFF, 0x00, 0xD8};
  EXPECT_FALSE(IsSupportedImageHeader(not_jpeg, sizeof(not_jpeg)));
}

TEST(ImageHeaderUtilTest, ValidatesBmpAndTgaHeaders) {
  std::vector<uint8_t> bmp(18, 0);
  bmp[0] = 'B';
  bmp[1] = 'M';
  bmp[14] = 40;
  EXPECT_TRUE(IsSupportedImageHeader(bmp.data(), bmp.size()));

  bmp[14] = 99;
  EXPECT_FALSE(IsSupportedImageHeader(bmp.data(), bmp.size()));

  std::vector<uint8_t> tga(18, 0);
  tga[2] = 2;   // uncompressed true-color
  tga[12] = 1;  // width = 1
  tga[14] = 1;  // height = 1
  tga[16] = 24;
  EXPECT_TRUE(IsSupportedImageHeader(tga.data(), tga.size()));

  tga[16] = 7;  // invalid bpp
  EXPECT_FALSE(IsSupportedImageHeader(tga.data(), tga.size()));
}

TEST(ImageHeaderUtilTest, RejectsDisabledStbImageFormats) {
  std::vector<uint8_t> pic = {0x53, 0x80, 0xF6, 0x34};
  pic.resize(18, 0);
  EXPECT_FALSE(IsSupportedImageHeader(pic.data(), pic.size()));

  std::vector<uint8_t> gif = {'G', 'I', 'F', '8', '9', 'a'};
  gif.resize(18, 0);
  EXPECT_FALSE(IsSupportedImageHeader(gif.data(), gif.size()));

  std::vector<uint8_t> hdr = {'#', '?', 'R', 'A', 'D', 'I', 'A', 'N', 'C', 'E'};
  hdr.resize(18, 0);
  EXPECT_FALSE(IsSupportedImageHeader(hdr.data(), hdr.size()));

  std::vector<uint8_t> pnm = {'P', '6',  '\n', '1', ' ',
                              '1', '\n', '2',  '5', '5'};
  pnm.resize(18, 0);
  EXPECT_FALSE(IsSupportedImageHeader(pnm.data(), pnm.size()));

  std::vector<uint8_t> psd = {'8', 'B', 'P', 'S', 0, 1};
  psd.resize(18, 0);
  EXPECT_FALSE(IsSupportedImageHeader(psd.data(), psd.size()));
}

}  // namespace
}  // namespace mediapipe
