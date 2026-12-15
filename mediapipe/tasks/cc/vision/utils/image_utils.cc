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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"       // from @com_google_absl
#include "absl/status/statusor.h"     // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_header_util.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/gpu/gpu_buffer.h"
#include "stb_image.h"  // from @stblib

namespace mediapipe {
namespace tasks {
namespace vision {
namespace {

constexpr std::array<float, 256> MakeUint8ToUnitFloatTable() {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i) {
    table[i] = static_cast<float>(i) / 255.0f;
  }
  return table;
}

constexpr std::array<float, 256> kUint8ToUnitFloat =
    MakeUint8ToUnitFloatTable();

}  // namespace

absl::StatusOr<Image> DecodeImageFromFile(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return absl::InternalError(
        absl::StrFormat("Image decoding failed (can't fopen): %s", path));
  }
  std::vector<uint8_t> file_bytes;
  std::vector<uint8_t> buffer(65536);
  bool header_checked = false;
  while (true) {
    const size_t bytes_read = std::fread(buffer.data(), 1, buffer.size(), file);
    if (bytes_read > 0) {
      if (bytes_read > static_cast<size_t>(std::numeric_limits<int>::max()) -
                           file_bytes.size()) {
        std::fclose(file);
        return absl::InvalidArgumentError(
            absl::StrFormat("Image file too large: %s", path));
      }
      file_bytes.insert(file_bytes.end(), buffer.begin(),
                        buffer.begin() + bytes_read);
      if (!header_checked && file_bytes.size() >= 18) {
        if (!IsSupportedImageHeader(file_bytes.data(), file_bytes.size())) {
          std::fclose(file);
          return absl::InvalidArgumentError(
              absl::StrFormat("Unsupported image format: %s", path));
        }
        header_checked = true;
      }
    }
    if (bytes_read < buffer.size()) {
      if (std::ferror(file)) {
        std::fclose(file);
        return absl::InternalError(
            absl::StrFormat("Image decoding failed (fread): %s", path));
      }
      break;
    }
  }
  std::fclose(file);
  if (!header_checked &&
      !IsSupportedImageHeader(file_bytes.data(), file_bytes.size())) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Unsupported image format: %s", path));
  }

  int width;
  int height;
  int channels;
  auto* image_data = stbi_load_from_memory(
      file_bytes.data(), static_cast<int>(file_bytes.size()), &width, &height,
      &channels, /*desired_channels=*/0);
  if (image_data == nullptr) {
    return absl::InternalError(absl::StrFormat("Image decoding failed (%s): %s",
                                               stbi_failure_reason(), path));
  }
  std::unique_ptr<unsigned char, decltype(&stbi_image_free)> image_guard(
      image_data, stbi_image_free);
  ImageFrameSharedPtr image_frame;
  switch (channels) {
    case 1:
      image_frame =
          std::make_shared<ImageFrame>(ImageFormat::GRAY8, width, height, width,
                                       image_data, stbi_image_free);
      image_guard.release();
      break;
    case 3:
      image_frame =
          std::make_shared<ImageFrame>(ImageFormat::SRGB, width, height,
                                       3 * width, image_data, stbi_image_free);
      image_guard.release();
      break;
    case 4:
      image_frame =
          std::make_shared<ImageFrame>(ImageFormat::SRGBA, width, height,
                                       4 * width, image_data, stbi_image_free);
      image_guard.release();
      break;
    default:
      return absl::InvalidArgumentError(
          absl::StrFormat("Expected image with 1 (grayscale), 3 (RGB) or 4 "
                          "(RGBA) channels, found %d channels.",
                          channels));
  }
  return Image(std::move(image_frame));
}

absl::StatusOr<Image> CreateImageFromBuffer(ImageFormat::Format format,
                                            const uint8_t* pixel_data,
                                            int width, int height) {
  int width_step = 0;
  switch (format) {
    case ImageFormat::GRAY8:
      width_step = width;
      break;
    case ImageFormat::SRGB:
      width_step = 3 * width;
      break;
    case ImageFormat::SRGBA:
      width_step = 4 * width;
      break;
    case ImageFormat::SBGRA:
      width_step = 4 * width;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrFormat(
          "Expected image of SRGB, SRGBA or SBGRA format, but found %d.",
          format));
  }
  ImageFrameSharedPtr image_frame = std::make_shared<ImageFrame>(
      format, width, height, width_step, const_cast<uint8_t*>(pixel_data),
      ImageFrame::PixelDataDeleter::kNone);
  return Image(std::move(image_frame));
}

absl::StatusOr<Shape> GetImageLikeTensorShape(const mediapipe::Tensor& tensor) {
  int width = 0;
  int height = 0;
  int channels = 1;
  const int dims_size = tensor.shape().dims.size();
  switch (dims_size) {
    case 2: {
      height = tensor.shape().dims[0];
      width = tensor.shape().dims[1];
      break;
    }
    case 3: {
      height = tensor.shape().dims[0];
      width = tensor.shape().dims[1];
      channels = tensor.shape().dims[2];
      break;
    }
    case 4: {
      height = tensor.shape().dims[1];
      width = tensor.shape().dims[2];
      channels = tensor.shape().dims[3];
      break;
    }
    default:
      return absl::InvalidArgumentError(absl::StrFormat(
          "Tensor should have 2, 3, or 4 dims, received: %d", dims_size));
  }
  return {{height, width, channels}};
}

Image NormalizeSrgbaMaskToVec32F1(const Image& mask) {
  if (!mask || mask.image_format() != ImageFormat::SRGBA) {
    return mask;
  }
  const std::shared_ptr<const ImageFrame> src_frame =
      mask.GetGpuBuffer(/*upload_to_gpu=*/false).GetReadView<ImageFrame>();
  if (!src_frame || src_frame->IsEmpty()) {
    return mask;
  }
  const int width = src_frame->Width();
  const int height = src_frame->Height();
  auto float_frame =
      std::make_shared<ImageFrame>(ImageFormat::VEC32F1, width, height,
                                   ImageFrame::kGlDefaultAlignmentBoundary);
  const uint8_t* src_data = src_frame->PixelData();
  uint8_t* dst_data = float_frame->MutablePixelData();
  const size_t src_step = static_cast<size_t>(src_frame->WidthStep());
  const size_t dst_step = static_cast<size_t>(float_frame->WidthStep());
  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = src_data + static_cast<size_t>(y) * src_step;
    float* dst_row =
        reinterpret_cast<float*>(dst_data + static_cast<size_t>(y) * dst_step);
    for (int x = 0; x < width; ++x) {
      dst_row[x] = kUint8ToUnitFloat[src_row[4 * static_cast<size_t>(x)]];
    }
  }
  return Image(std::move(float_frame));
}

}  // namespace vision
}  // namespace tasks
}  // namespace mediapipe
