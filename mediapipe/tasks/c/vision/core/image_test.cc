#include "mediapipe/tasks/c/vision/core/image.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"           // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mediapipe/framework/deps/file_path.h"
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/tasks/c/core/mp_status.h"
#include "mediapipe/tasks/c/vision/core/image_frame_util.h"
#include "mediapipe/tasks/c/vision/core/image_test_util.h"

namespace {

using ::mediapipe::Image;
using ::mediapipe::ImageFrame;
using ::mediapipe::tasks::vision::core::CreateEmptyGpuMpImage;
using ::mediapipe::tasks::vision::core::GetValue;
using ::mediapipe::tasks::vision::core::ScopedMpImage;

constexpr char kTestDataDirectory[] = "/mediapipe/tasks/testdata/vision/";
constexpr char kImageFile[] = "portrait.jpg";

std::string GetFullPath(absl::string_view file_name) {
  return mediapipe::file::JoinPath("./", kTestDataDirectory, file_name);
}

TEST(ImageTest, CreateFromUint8Data) {
  const int width = 10;
  const int height = 20;
  const int channels = 3;
  const std::vector<uint8_t> pixel_data(width * height * channels, 128);

  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint8Data(
      kMpImageFormatSrgb, width, height, pixel_data.data(), pixel_data.size(),
      &image_ptr, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  EXPECT_EQ(MpImageGetWidth(image.get()), width);
  EXPECT_EQ(MpImageGetHeight(image.get()), height);
  EXPECT_EQ(MpImageGetChannels(image.get()), channels);
  EXPECT_EQ(MpImageGetFormat(image.get()), kMpImageFormatSrgb);
  EXPECT_EQ(MpImageGetByteDepth(image.get()), 1);
  EXPECT_FALSE(MpImageIsContiguous(image.get()));
  EXPECT_FALSE(MpImageIsEmpty(image.get()));

  const uint8_t* data = nullptr;
  status = MpImageDataUint8(image.get(), &data, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(data[0], 128);
}

TEST(ImageTest, CreateFromFile) {
  const std::string image_path = GetFullPath(kImageFile);
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromFile(image_path.c_str(), &image_ptr,
                                          /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  // portrait.jpg is 820x1024, 3 channels (SRGB)
  EXPECT_EQ(MpImageGetWidth(image.get()), 820);
  EXPECT_EQ(MpImageGetHeight(image.get()), 1024);
  EXPECT_EQ(MpImageGetChannels(image.get()), 3);
  EXPECT_EQ(MpImageGetFormat(image.get()), kMpImageFormatSrgb);
}

TEST(ImageTest, CreateFromFileWithExifOrientation) {
  // cat.jpg is 600x400 with normal EXIF orientation (1).
  // cat_exif_rotated.jpg is physically unrotated on disk (600x400) but carries
  // EXIF orientation 6 (Rotate 90 CW). MpImageCreateFromFile should parse the
  // EXIF metadata and rotate it to 400x600.
  const std::string exif_image_path = GetFullPath("cat_exif_rotated.jpg");
  MpImagePtr test_image_ptr = nullptr;
  MpStatus status = MpImageCreateFromFile(
      exif_image_path.c_str(), &test_image_ptr, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  auto test_image = ScopedMpImage{test_image_ptr};

  EXPECT_EQ(MpImageGetWidth(test_image.get()), 400);
  EXPECT_EQ(MpImageGetHeight(test_image.get()), 600);
  EXPECT_EQ(MpImageGetChannels(test_image.get()), 3);

  // We compare the output exactly with cat_rotated.jpg, which is physically
  // pre-rotated on disk (400x600).
  const std::string expected_image_path = GetFullPath("cat_rotated.jpg");
  MpImagePtr expected_image_ptr = nullptr;
  status = MpImageCreateFromFile(expected_image_path.c_str(),
                                 &expected_image_ptr, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  auto expected_image = ScopedMpImage{expected_image_ptr};

  EXPECT_EQ(MpImageGetWidth(expected_image.get()), 400);
  EXPECT_EQ(MpImageGetHeight(expected_image.get()), 600);

  const uint8_t* test_data = nullptr;
  status = MpImageDataUint8(test_image.get(), &test_data,
                            /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(test_data, nullptr);

  const uint8_t* expected_data = nullptr;
  status = MpImageDataUint8(expected_image.get(), &expected_data,
                            /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(expected_data, nullptr);

  // Check that all pixel bytes match within a small tolerance to account for
  // lossy JPEG compression differences.
  const int num_pixels = 400 * 600 * 3;
  for (int i = 0; i < num_pixels; ++i) {
    ASSERT_NEAR(static_cast<int>(test_data[i]),
                static_cast<int>(expected_data[i]), 5)
        << "Pixel byte mismatch at index " << i;
  }
}

TEST(ImageTest, CreateFromImageFrame) {
  const std::string image_path = GetFullPath(kImageFile);
  MpImagePtr original_image_ptr = nullptr;
  MpStatus status = MpImageCreateFromFile(
      image_path.c_str(), &original_image_ptr, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  auto original_image = ScopedMpImage{original_image_ptr};

  MpImagePtr copied_image_ptr = nullptr;
  status = MpImageCreateFromImageFrame(original_image.get(), &copied_image_ptr,
                                       /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(copied_image_ptr, nullptr);

  // portrait.jpg is 820x1024, 3 channels (SRGB)
  auto copied_image = ScopedMpImage{copied_image_ptr};
  EXPECT_EQ(MpImageGetWidth(copied_image.get()), 820);
  EXPECT_EQ(MpImageGetHeight(copied_image.get()), 1024);
  EXPECT_EQ(MpImageGetChannels(copied_image.get()), 3);
  EXPECT_EQ(MpImageGetFormat(copied_image.get()), kMpImageFormatSrgb);
}

TEST(ImageTest, GetValueUint8) {
  const int width = 2;
  const int height = 2;
  const std::vector<uint8_t> pixel_data = {1, 2, 3, 4,  5,  6,
                                           7, 8, 9, 10, 11, 12};
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint8Data(
      kMpImageFormatSrgb, width, height, pixel_data.data(), pixel_data.size(),
      &image_ptr, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  int pos1[] = {0, 1, 1};  // row 0, col 1, channel 1
  uint8_t value1 = 0;
  status = MpImageGetValueUint8(image.get(), pos1, 3, &value1,
                                /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value1, 5);

  int pos2[] = {1, 0, 2};  // row 1, col 0, channel 2
  uint8_t value2 = 0;
  status = MpImageGetValueUint8(image.get(), pos2, 3, &value2,
                                /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value2, 9);
}

TEST(ImageTest, GetValueUint8Grayscale) {
  const int width = 2;
  const int height = 2;
  const std::vector<uint8_t> pixel_data = {1, 2, 3, 4};
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint8Data(
      kMpImageFormatGray8, width, height, pixel_data.data(), pixel_data.size(),
      &image_ptr, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  int pos1[] = {0, 1};  // row 0, col 1
  uint8_t value1 = 0;
  status = MpImageGetValueUint8(image.get(), pos1, 2, &value1,
                                /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value1, 2);

  int pos2[] = {1, 0};  // row 1, col 0
  uint8_t value2 = 0;
  status = MpImageGetValueUint8(image.get(), pos2, 2, &value2,
                                /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value2, 3);
}

TEST(ImageTest, GetValueUint16) {
  const int width = 2;
  const int height = 2;
  const std::vector<uint16_t> pixel_data = {100, 200, 300, 400,  500,  600,
                                            700, 800, 900, 1000, 1100, 1200};
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint16Data(
      kMpImageFormatSrgb48, width, height, pixel_data.data(), pixel_data.size(),
      &image_ptr, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  int pos1[] = {0, 1, 1};  // row 0, col 1, channel 1
  uint16_t value1 = 0;
  status = MpImageGetValueUint16(image.get(), pos1, 3, &value1,
                                 /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value1, 500);

  int pos2[] = {1, 0, 0};  // row 1, col 0, channel 0
  uint16_t value2 = 0;
  status = MpImageGetValueUint16(image.get(), pos2, 3, &value2,
                                 /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_EQ(value2, 700);
}

TEST(ImageTest, GetValueFloat32) {
  const int width = 2;
  const int height = 2;
  const std::vector<float> pixel_data = {1.0f, 2.0f, 3.0f, 4.0f,
                                         5.0f, 6.0f, 7.0f, 8.0f};
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromFloatData(
      kMpImageFormatVec32F2, width, height, pixel_data.data(),
      pixel_data.size(), &image_ptr, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(image_ptr, nullptr);
  auto image = ScopedMpImage{image_ptr};

  int pos1[] = {0, 1, 1};  // row 0, col 1, channel 1
  float value1 = 0.0f;
  status = MpImageGetValueFloat32(image.get(), pos1, 3, &value1,
                                  /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_FLOAT_EQ(value1, 4.0f);

  int pos2[] = {1, 0, 0};  // row 1, col 0, channel 0
  float value2 = 0.0f;
  status = MpImageGetValueFloat32(image.get(), pos2, 3, &value2,
                                  /* error_msg= */ nullptr);
  EXPECT_EQ(status, kMpOk);
  EXPECT_FLOAT_EQ(value2, 5.0f);
}

TEST(ImageTest, CreateFromUint8DataError) {
  const int width = 10;
  const int height = 20;
  const int channels = 3;

  // one byte too small
  const std::vector<uint8_t> pixel_data(width * height * channels - 1, 128);
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint8Data(kMpImageFormatSrgb, width,
                                               height, pixel_data.data(),
                                               pixel_data.size(), &image_ptr,
                                               /*error_msg=*/nullptr);

  EXPECT_EQ(status, kMpInvalidArgument);
  EXPECT_EQ(image_ptr, nullptr);
}

TEST(ImageTest, GetDataFromContiguousImageFrame) {
  const std::string filename = mediapipe::file::JoinPath(
      "./", "mediapipe/tasks/testdata/vision/burger.jpg");
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromFile(filename.c_str(), &image_ptr,
                                          /* error_msg= */ nullptr);
  ASSERT_NE(image_ptr, nullptr);

  auto image = ScopedMpImage{image_ptr};
  EXPECT_TRUE(MpImageIsContiguous(image.get()));

  const uint8_t* result_data = nullptr;
  status =
      MpImageDataUint8(image.get(), &result_data, /* error_msg= */ nullptr);

  ASSERT_EQ(status, kMpOk);
  ASSERT_NE(result_data, nullptr);
}

TEST(ImageTest, GetDataFromNonContiguousImageFrame) {
  const int width = 10;
  const int height = 20;
  const int channels = 3;
  const int pixel_data_size = width * height * channels;
  const std::vector<uint8_t> pixel_data(pixel_data_size, 128);
  MpImagePtr image_ptr = nullptr;
  MpStatus status = MpImageCreateFromUint8Data(
      kMpImageFormatSrgb, width, height, pixel_data.data(), pixel_data.size(),
      &image_ptr, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);

  auto image = ScopedMpImage{image_ptr};
  EXPECT_FALSE(MpImageIsContiguous(image.get()));

  const uint8_t* result_data = nullptr;
  status =
      MpImageDataUint8(image.get(), &result_data, /* error_msg= */ nullptr);
  ASSERT_EQ(status, kMpOk);
  ASSERT_EQ(std::vector<uint8_t>(result_data, result_data + pixel_data_size),
            pixel_data);
}

struct ImageFormatTestData {
  MpImageFormat format;
  int channels;
  int byte_depth;
};

TEST(ImageTest, ImageFormatRoundtrip) {
  const int width = 1;
  const int height = 1;

  const std::vector<ImageFormatTestData> test_data = {
      {kMpImageFormatSrgb, 3, 1},    {kMpImageFormatSrgba, 4, 1},
      {kMpImageFormatGray8, 1, 1},   {kMpImageFormatGray16, 1, 2},
      {kMpImageFormatSrgb48, 3, 2},  {kMpImageFormatSrgba64, 4, 2},
      {kMpImageFormatVec32F1, 1, 4}, {kMpImageFormatVec32F2, 2, 4},
      {kMpImageFormatVec32F4, 4, 4},
  };

  for (const auto& data : test_data) {
    SCOPED_TRACE(data.format);
    MpImagePtr image_ptr = nullptr;
    MpStatus status;
    int pixel_data_size = width * height * data.channels * data.byte_depth;

    if (data.byte_depth == 1) {
      std::vector<uint8_t> pixel_data(width * height * data.channels, 0);
      status = MpImageCreateFromUint8Data(data.format, width, height,
                                          pixel_data.data(), pixel_data_size,
                                          &image_ptr, /* error_msg= */ nullptr);
    } else if (data.byte_depth == 2) {
      std::vector<uint16_t> pixel_data(width * height * data.channels, 0);
      status = MpImageCreateFromUint16Data(
          data.format, width, height, pixel_data.data(), pixel_data_size,
          &image_ptr, /* error_msg= */ nullptr);
    } else if (data.byte_depth == 4) {
      std::vector<float> pixel_data(width * height * data.channels, 0.0f);
      status = MpImageCreateFromFloatData(data.format, width, height,
                                          pixel_data.data(), pixel_data_size,
                                          &image_ptr, /* error_msg= */ nullptr);
    } else {
      FAIL() << "Unsupported byte depth: " << data.byte_depth;
    }

    ASSERT_EQ(status, kMpOk);
    auto image = ScopedMpImage{image_ptr};
    EXPECT_EQ(MpImageGetFormat(image.get()), data.format);
    EXPECT_EQ(MpImageGetByteDepth(image.get()), data.byte_depth);
    EXPECT_EQ(MpImageGetChannels(image.get()), data.channels);
  }
}

TEST(ImageTest, DataAccessRejectsMismatchedChannelSizeWithoutAbort) {
  // Non-contiguous SRGB image (width=10, 30 bytes/row padded to 32 bytes/row).
  // Previously MpImageDataFloat32 called ImageFrame::CopyToBuffer(float*) and
  // aborted with ABSL_CHECK_EQ(4, ChannelSize()) (4 vs. 1).
  const std::vector<uint8_t> srgb_pixels(10 * 4 * 3, 42);
  MpImagePtr srgb_ptr = nullptr;
  ASSERT_EQ(MpImageCreateFromUint8Data(kMpImageFormatSrgb, 10, 4,
                                       srgb_pixels.data(), srgb_pixels.size(),
                                       &srgb_ptr, /*error_msg=*/nullptr),
            kMpOk);
  auto srgb_image = ScopedMpImage{srgb_ptr};
  ASSERT_FALSE(MpImageIsContiguous(srgb_image.get()));

  const float* float_ptr = nullptr;
  char* error_msg = nullptr;
  EXPECT_EQ(MpImageDataFloat32(srgb_image.get(), &float_ptr, &error_msg),
            kMpInvalidArgument);
  EXPECT_EQ(float_ptr, nullptr);
  ASSERT_NE(error_msg, nullptr);
  std::free(error_msg);

  const uint16_t* uint16_ptr = nullptr;
  EXPECT_EQ(MpImageDataUint16(srgb_image.get(), &uint16_ptr, nullptr),
            kMpInvalidArgument);
  EXPECT_EQ(uint16_ptr, nullptr);

  // Subsequent valid uint8 access still works and returns exact pixels.
  const uint8_t* uint8_ptr = nullptr;
  ASSERT_EQ(MpImageDataUint8(srgb_image.get(), &uint8_ptr, nullptr), kMpOk);
  ASSERT_NE(uint8_ptr, nullptr);
  EXPECT_EQ(uint8_ptr[0], 42);

  // Contiguous SRGBA image (4 bytes/pixel, channel size 1) must also reject
  // MpImageDataFloat32 instead of reinterpreting uint8 bytes as floats.
  const std::vector<uint8_t> srgba_pixels(4 * 2 * 4, 200);
  MpImagePtr srgba_ptr = nullptr;
  ASSERT_EQ(MpImageCreateFromUint8Data(kMpImageFormatSrgba, 4, 2,
                                       srgba_pixels.data(), srgba_pixels.size(),
                                       &srgba_ptr, /*error_msg=*/nullptr),
            kMpOk);
  auto srgba_image = ScopedMpImage{srgba_ptr};
  EXPECT_EQ(MpImageDataFloat32(srgba_image.get(), &float_ptr, nullptr),
            kMpInvalidArgument);

  // Non-contiguous VEC32F1 image (width=3, 12 bytes/row padded to 16 bytes/row)
  // must reject uint8/uint16 access and succeed for float32 access.
  const std::vector<float> float_pixels = {0.0f,  0.25f, 0.5f,
                                           0.75f, 0.9f,  1.0f};
  MpImagePtr float_img_ptr = nullptr;
  ASSERT_EQ(MpImageCreateFromFloatData(kMpImageFormatVec32F1, 3, 2,
                                       float_pixels.data(), float_pixels.size(),
                                       &float_img_ptr, /*error_msg=*/nullptr),
            kMpOk);
  auto float_image = ScopedMpImage{float_img_ptr};
  ASSERT_FALSE(MpImageIsContiguous(float_image.get()));

  EXPECT_EQ(MpImageDataUint8(float_image.get(), &uint8_ptr, nullptr),
            kMpInvalidArgument);
  EXPECT_EQ(MpImageDataUint16(float_image.get(), &uint16_ptr, nullptr),
            kMpInvalidArgument);

  ASSERT_EQ(MpImageDataFloat32(float_image.get(), &float_ptr, nullptr), kMpOk);
  ASSERT_NE(float_ptr, nullptr);
  EXPECT_EQ(std::vector<float>(float_ptr, float_ptr + float_pixels.size()),
            float_pixels);

  // MpImageGetValue* also rejects mismatched channel sizes via GetValue<T>.
  int pos[] = {0, 0, 0};
  uint16_t uint16_val = 0;
  float float_val = 0.0f;
  uint8_t uint8_val = 0;
  EXPECT_EQ(MpImageGetValueUint16(srgb_image.get(), pos, 3, &uint16_val,
                                  /*error_msg=*/nullptr),
            kMpInvalidArgument);
  EXPECT_EQ(MpImageGetValueFloat32(srgb_image.get(), pos, 3, &float_val,
                                   /*error_msg=*/nullptr),
            kMpInvalidArgument);
  int pos_2d[] = {0, 0};
  EXPECT_EQ(MpImageGetValueUint8(float_image.get(), pos_2d, 2, &uint8_val,
                                 /*error_msg=*/nullptr),
            kMpInvalidArgument);
}

TEST(ImageTest, NullAndEmptyImagesHandledSafely) {
  ScopedMpImage empty_gpu_image = CreateEmptyGpuMpImage();
  ScopedMpImage empty_cpu_image(
      new MpImageInternal{.image = Image(std::make_shared<ImageFrame>()),
                          .cached_contiguous_data = {}});

  const MpImagePtr cases[] = {nullptr, empty_gpu_image.get(),
                              empty_cpu_image.get()};
  for (MpImagePtr image : cases) {
    EXPECT_TRUE(MpImageIsEmpty(image));
    EXPECT_FALSE(MpImageIsContiguous(image));
    EXPECT_FALSE(MpImageIsAligned(image, 16));
    EXPECT_EQ(MpImageGetWidth(image), 0);
    EXPECT_EQ(MpImageGetHeight(image), 0);
    EXPECT_EQ(MpImageGetWidthStep(image), 0);
    EXPECT_EQ(MpImageGetChannels(image), 0);
    EXPECT_EQ(MpImageGetByteDepth(image), 0);
    EXPECT_EQ(MpImageGetFormat(image), kMpImageFormatUnknown);

    const uint8_t* uint8_ptr = nullptr;
    const uint16_t* uint16_ptr = nullptr;
    const float* float_ptr = nullptr;
    EXPECT_EQ(MpImageDataUint8(image, &uint8_ptr, /*error_msg=*/nullptr),
              kMpInvalidArgument);
    EXPECT_EQ(uint8_ptr, nullptr);
    EXPECT_EQ(MpImageDataUint16(image, &uint16_ptr, /*error_msg=*/nullptr),
              kMpInvalidArgument);
    EXPECT_EQ(uint16_ptr, nullptr);
    EXPECT_EQ(MpImageDataFloat32(image, &float_ptr, /*error_msg=*/nullptr),
              kMpInvalidArgument);
    EXPECT_EQ(float_ptr, nullptr);

    int pos[] = {0, 0, 0};
    uint8_t uint8_val = 0;
    uint16_t uint16_val = 0;
    float float_val = 0.0f;
    EXPECT_EQ(
        MpImageGetValueUint8(image, pos, 3, &uint8_val, /*error_msg=*/nullptr),
        kMpInvalidArgument);
    EXPECT_EQ(MpImageGetValueUint16(image, pos, 3, &uint16_val,
                                    /*error_msg=*/nullptr),
              kMpInvalidArgument);
    EXPECT_EQ(MpImageGetValueFloat32(image, pos, 3, &float_val,
                                     /*error_msg=*/nullptr),
              kMpInvalidArgument);
    EXPECT_FALSE(GetValue<uint8_t>(image, {0, 0, 0}).ok());
  }
}

TEST(ImageTest, CreateFromFileRejectsUnsupportedPicFormat) {
  std::vector<uint8_t> pic_bytes = {0x53, 0x80, 0xF6, 0x34};
  pic_bytes.resize(88, 0);
  pic_bytes.insert(pic_bytes.end(), {'P', 'I', 'C', 'T'});
  pic_bytes.insert(pic_bytes.end(),
                   {0x00, 0x01, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0});
  pic_bytes.insert(pic_bytes.end(), {0x00, 0x08, 0x63, 0xE0});

  const std::string pic_path =
      mediapipe::file::JoinPath(testing::TempDir(), "malformed_pic_poc.pic");
  std::ofstream out(pic_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(pic_bytes.data()), pic_bytes.size());
  out.close();

  MpImagePtr image_ptr = nullptr;
  char* error_msg = nullptr;
  MpStatus status =
      MpImageCreateFromFile(pic_path.c_str(), &image_ptr, &error_msg);
  EXPECT_EQ(status, kMpInvalidArgument);
  EXPECT_EQ(image_ptr, nullptr);
  std::free(error_msg);
}

TEST(ImageTest, RetainCVPixelBufferReturnsNullForNullAndCpuImage) {
  EXPECT_EQ(MpImageRetainCVPixelBuffer(nullptr), nullptr);

  const std::vector<uint8_t> pixels(4 * 4 * 4, 255);
  MpImagePtr cpu_ptr = nullptr;
  ASSERT_EQ(MpImageCreateFromUint8Data(kMpImageFormatSrgba, 4, 4, pixels.data(),
                                       pixels.size(), &cpu_ptr,
                                       /*error_msg=*/nullptr),
            kMpOk);
  auto cpu_image = ScopedMpImage{cpu_ptr};
  EXPECT_EQ(MpImageRetainCVPixelBuffer(cpu_image.get()), nullptr);

  MpImagePtr out = nullptr;
  char* err = nullptr;
  EXPECT_EQ(MpImageCreateFromCVPixelBuffer(nullptr, nullptr, &err),
            kMpInvalidArgument);
  std::free(err);
  err = nullptr;
  EXPECT_EQ(MpImageCreateFromCVPixelBuffer(nullptr, &out, &err),
            kMpInvalidArgument);
  EXPECT_EQ(out, nullptr);
  std::free(err);
#if MEDIAPIPE_DISABLE_GPU || !MEDIAPIPE_GPU_BUFFER_USE_CV_PIXEL_BUFFER
  int dummy = 0;
  err = nullptr;
  EXPECT_EQ(MpImageCreateFromCVPixelBuffer(&dummy, &out, &err),
            kMpUnimplemented);
  EXPECT_EQ(out, nullptr);
  std::free(err);
#endif
}

}  // namespace
