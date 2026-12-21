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

#ifndef MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_HEADER_UTIL_H_
#define MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_HEADER_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mediapipe {

// Returns true if `data` (of length `size` bytes) starts with a header
// matching one of the image formats supported by MediaPipe's stb_image
// configuration (PNG, JPEG, BMP, or TGA).
//
// Callers reading from a file should pass at least 18 bytes when available so
// BMP DIB header sizes and TGA headers can be validated.
inline bool IsSupportedImageHeader(const uint8_t* data, size_t size) {
  if (data == nullptr || size < 2) {
    return false;
  }
  static constexpr uint8_t kPngMagic[8] = {0x89, 'P',  'N',  'G',
                                           '\r', '\n', 0x1A, '\n'};
  if (size >= sizeof(kPngMagic) &&
      std::memcmp(data, kPngMagic, sizeof(kPngMagic)) == 0) {
    return true;  // PNG
  }
  if (data[0] == 0xFF) {
    size_t i = 1;
    while (i < size && data[i] == 0xFF) {
      ++i;
    }
    if (i < size && data[i] == 0xD8) {
      return true;  // JPEG
    }
  }
  if (size < 18) {
    return false;
  }
  if (data[0] == 'B' && data[1] == 'M') {
    const uint32_t dib_size = static_cast<uint32_t>(data[14]) |
                              (static_cast<uint32_t>(data[15]) << 8) |
                              (static_cast<uint32_t>(data[16]) << 16) |
                              (static_cast<uint32_t>(data[17]) << 24);
    // BMP
    return dib_size == 12 || dib_size == 40 || dib_size == 56 ||
           dib_size == 108 || dib_size == 124;
  }
  // TGA has no magic bytes; validate the 18-byte header per stbi__tga_test.
  // color_map_type <= 1 prevents matching GIF/PSD/PIC/PNM/HDR headers.
  const uint8_t color_map_type = data[1];
  const uint8_t image_type = data[2];
  const uint16_t width =
      static_cast<uint16_t>(data[12]) | (static_cast<uint16_t>(data[13]) << 8);
  const uint16_t height =
      static_cast<uint16_t>(data[14]) | (static_cast<uint16_t>(data[15]) << 8);
  const uint8_t bpp = data[16];
  if (width < 1 || height < 1 || color_map_type > 1) {
    return false;
  }
  if (color_map_type == 1) {
    const uint8_t palette_bits = data[7];
    // Color-mapped TGA
    return (image_type == 1 || image_type == 9) &&
           (palette_bits == 8 || palette_bits == 15 || palette_bits == 16 ||
            palette_bits == 24 || palette_bits == 32) &&
           (bpp == 8 || bpp == 16);
  }
  // True-color or grayscale TGA
  return (image_type == 2 || image_type == 3 || image_type == 10 ||
          image_type == 11) &&
         (bpp == 8 || bpp == 15 || bpp == 16 || bpp == 24 || bpp == 32);
}

}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_FORMATS_IMAGE_HEADER_UTIL_H_
