// Copyright 2021 The MediaPipe Authors.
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

#include "mediapipe/framework/formats/image.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"     // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_header_util.h"
#include "mediapipe/python/pybind/image_frame_util.h"
#include "mediapipe/python/pybind/util.h"
#include "pybind11/stl.h"  // from @pybind11
#include "stb_image.h"     // from @stblib

namespace mediapipe {
namespace python {

namespace py = pybind11;

void ImageSubmodule(pybind11::module* module) {
  py::module m = module->def_submodule("image", "MediaPipe image module");

  py::options options;
  options.disable_function_signatures();

  // Image
  py::class_<Image> image(
      m, "Image",
      R"doc(A container for storing an image or a video frame, in one of several formats.

  Formats supported by Image are listed in the ImageFormat enum.
  Pixels are encoded row-major in an interleaved fashion. Image supports
  uint8, uint16, and float as its data types.

  Image can be created by copying the data from a numpy ndarray that stores
  the pixel data continuously. An Image may realign the input data on its
  default alignment boundary during creation. The data in an Image will
  become immutable after creation.

  Creation examples:

  ```python
  import cv2
  cv_mat = cv2.imread(input_file)
  rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv_mat)
  gray_frame = mp.Image(
      image_format=mp.ImageFormat.GRAY8,
      data=cv2.cvtColor(cv_mat, cv2.COLOR_RGB2GRAY))

  from PIL import Image
  pil_img = Image.new('RGB', (60, 30), color = 'red')
  image = mp.Image(
      image_format=mp.ImageFormat.SRGB, data=np.asarray(pil_img))
  ```

  The pixel data in an Image can be retrieved as a numpy ndarray by calling
  `Image.numpy_view()`. The returned numpy ndarray is a reference to the
  internal data and itself is unwritable. If the callers want to modify the
  numpy ndarray, it's required to obtain a copy of it.

  Pixel data retrieval examples:

  ```python
  for channel in range(num_channel):
    for col in range(width):
      for row in range(height):
        print(image[row, col, channel])

  output_ndarray = image.numpy_view()
  print(output_ndarray[0, 0, 0])
  copied_ndarray = np.copy(output_ndarray)
  copied_ndarray[0,0,0] = 0
  ```
  )doc",
      py::dynamic_attr());

  image
      .def(
          py::init([](mediapipe::ImageFormat::Format format,
                      const py::array_t<uint8_t, py::array::c_style>& data) {
            if (format != mediapipe::ImageFormat::GRAY8 &&
                format != mediapipe::ImageFormat::SRGB &&
                format != mediapipe::ImageFormat::SRGBA) {
              throw RaisePyError(PyExc_RuntimeError,
                                 "uint8 image data should be one of the GRAY8, "
                                 "SRGB, and SRGBA MediaPipe image formats.");
            }
            return Image(std::shared_ptr<ImageFrame>(
                CreateImageFrame<uint8_t>(format, data)));
          }),
          R"doc(For uint8 data type, valid ImageFormat are GRAY8, SRGB, and SRGBA.)doc",
          py::arg("image_format"), py::arg("data").noconvert())
      .def(
          py::init([](mediapipe::ImageFormat::Format format,
                      const py::array_t<uint16_t, py::array::c_style>& data) {
            if (format != mediapipe::ImageFormat::GRAY16 &&
                format != mediapipe::ImageFormat::SRGB48 &&
                format != mediapipe::ImageFormat::SRGBA64) {
              throw RaisePyError(
                  PyExc_RuntimeError,
                  "uint16 image data should be one of the GRAY16, "
                  "SRGB48, and SRGBA64 MediaPipe image formats.");
            }
            return Image(std::shared_ptr<ImageFrame>(
                CreateImageFrame<uint16_t>(format, data)));
          }),
          R"doc(For uint16 data type, valid ImageFormat are GRAY16, SRGB48, and SRGBA64.)doc",
          py::arg("image_format"), py::arg("data").noconvert())
      .def(
          py::init([](mediapipe::ImageFormat::Format format,
                      const py::array_t<float, py::array::c_style>& data) {
            if (format != mediapipe::ImageFormat::VEC32F1 &&
                format != mediapipe::ImageFormat::VEC32F2 &&
                format != mediapipe::ImageFormat::VEC32F4) {
              throw RaisePyError(
                  PyExc_RuntimeError,
                  "float image data should be either VEC32F1, VEC32F2, or "
                  "VEC32F4 MediaPipe image formats.");
            }
            return Image(std::shared_ptr<ImageFrame>(
                CreateImageFrame<float>(format, data)));
          }),
          R"doc(For float data type, valid ImageFormat are VEC32F1, VEC32F2, and VEC32F4.)doc",
          py::arg("image_format"), py::arg("data").noconvert());

  image.def(
      "numpy_view",
      [](Image& self) {
        py::object py_object =
            py::cast(self, py::return_value_policy::reference);
        // If the image data is contiguous, generates the data pyarray object
        // on demand because 1) making a pyarray by referring to the existing
        // image pixel data is relatively cheap and 2) caching the pyarray
        // object in an attribute of the image is problematic: the image object
        // and the data pyarray object refer to each other, which causes gc
        // fails to free the pyarray after use.
        // For the non-contiguous cases, gets a cached data pyarray object from
        // the image pyobject attribute. This optimization is to avoid the
        // expensive data realignment and copy operations happening more than
        // once.
        return self.GetImageFrameSharedPtr()->IsContiguous()
                   ? GenerateDataPyArrayOnDemand(*self.GetImageFrameSharedPtr(),
                                                 py_object)
                   : GetCachedContiguousDataAttr(*self.GetImageFrameSharedPtr(),
                                                 py_object);
      },
      R"doc(Return the image pixel data as an unwritable numpy ndarray.

  Realign the pixel data to be stored contiguously and return a reference to the
  unwritable numpy ndarray. If the callers want to modify the numpy array data,
  it's required to obtain a copy of the ndarray.

  Returns:
    An unwritable numpy ndarray.

  Examples:
    ```
    output_ndarray = image.numpy_view()
    copied_ndarray = np.copy(output_ndarray)
    copied_ndarray[0,0,0] = 0
    ```
)doc");

  image.def(
      "__getitem__",
      [](Image& self, const std::vector<int>& pos) {
        if (pos.size() != 3 && !(pos.size() == 2 && self.channels() == 1)) {
          throw RaisePyError(
              PyExc_IndexError,
              absl::StrCat("Invalid index dimension: ", pos.size()).c_str());
        }
        py::object py_object =
            py::cast(self, py::return_value_policy::reference);
        switch (self.GetImageFrameSharedPtr()->ByteDepth()) {
          case 1:
            return GetValue<uint8_t>(*self.GetImageFrameSharedPtr(), pos,
                                     py_object);
          case 2:
            return GetValue<uint16_t>(*self.GetImageFrameSharedPtr(), pos,
                                      py_object);
          case 4:
            return GetValue<float>(*self.GetImageFrameSharedPtr(), pos,
                                   py_object);
          default:
            return py::object();
        }
      },
      R"doc(Use the indexer operators to access pixel data.

  Raises:
    IndexError: If the index is invalid or out of bounds.

  Examples:
    ```
    for channel in range(num_channel):
      for col in range(width):
        for row in range(height):
          print(image[row, col, channel])
    ```
)doc");

  image
      .def("uses_gpu", &Image::UsesGpu,
           R"doc(Return True if data is currently on the GPU.)doc")
      .def(
          "is_contiguous",
          [](Image& self) {
            return self.GetImageFrameSharedPtr()->IsContiguous();
          },
          R"doc(Return True if the pixel data is stored contiguously (without any alignment padding areas).)doc")
      .def(
          "is_empty",
          [](Image& self) { return self.GetImageFrameSharedPtr()->IsEmpty(); },
          R"doc(Return True if the pixel data is unallocated.)doc")
      .def(
          "is_aligned",
          [](Image& self, uint32_t alignment_boundary) {
            return self.GetImageFrameSharedPtr()->IsAligned(alignment_boundary);
          },
          R"doc(Return True if each row of the data is aligned to alignment boundary, which must be 1 or a power of 2.

  Args:
    alignment_boundary: An integer.

  Returns:
    A boolean.

  Examples:
    ```
    image.is_aligned(16)
    ```
)doc");

  image.def_static(
      "create_from_file",
      [](const std::string& file_name) {
        unsigned char* image_data = nullptr;
        int width;
        int height;
        int channels;

        std::FILE* file = std::fopen(file_name.c_str(), "rb");
        if (file == nullptr) {
          throw RaisePyError(
              PyExc_RuntimeError,
              absl::StrFormat("Image decoding failed (can't fopen): %s",
                              file_name)
                  .c_str());
        }
        std::vector<uint8_t> file_bytes;
        std::vector<uint8_t> buffer(65536);
        bool header_checked = false;
        while (true) {
          const size_t bytes_read =
              std::fread(buffer.data(), 1, buffer.size(), file);
          if (bytes_read > 0) {
            if (bytes_read >
                static_cast<size_t>(std::numeric_limits<int>::max()) -
                    file_bytes.size()) {
              std::fclose(file);
              throw RaisePyError(
                  PyExc_RuntimeError,
                  absl::StrFormat("Image file too large: %s", file_name)
                      .c_str());
            }
            file_bytes.insert(file_bytes.end(), buffer.begin(),
                              buffer.begin() + bytes_read);
            if (!header_checked && file_bytes.size() >= 18) {
              if (!IsSupportedImageHeader(file_bytes.data(),
                                          file_bytes.size())) {
                std::fclose(file);
                throw RaisePyError(
                    PyExc_RuntimeError,
                    absl::StrFormat(
                        "Image decoding failed (unsupported image format): %s",
                        file_name)
                        .c_str());
              }
              header_checked = true;
            }
          }
          if (bytes_read < buffer.size()) {
            if (std::ferror(file)) {
              std::fclose(file);
              throw RaisePyError(
                  PyExc_RuntimeError,
                  absl::StrFormat("Image decoding failed (fread): %s",
                                  file_name)
                      .c_str());
            }
            break;
          }
        }
        std::fclose(file);
        if (!header_checked &&
            !IsSupportedImageHeader(file_bytes.data(), file_bytes.size())) {
          throw RaisePyError(
              PyExc_RuntimeError,
              absl::StrFormat(
                  "Image decoding failed (unsupported image format): %s",
                  file_name)
                  .c_str());
        }

#if TARGET_OS_OSX && !MEDIAPIPE_DISABLE_GPU
        // Our ObjC layer does not support 3-channel images, so we read the
        // number of channels first and request RGBA if needed.
        if (stbi_info_from_memory(file_bytes.data(),
                                  static_cast<int>(file_bytes.size()), &width,
                                  &height, &channels)) {
          if (channels == 3) {
            channels = 4;
          }
          int unused;
          image_data = stbi_load_from_memory(
              file_bytes.data(), static_cast<int>(file_bytes.size()), &width,
              &height, &unused, channels);
        }
#else
        image_data = stbi_load_from_memory(
            file_bytes.data(), static_cast<int>(file_bytes.size()), &width,
            &height, &channels, /*desired_channels=*/0);
#endif  // TARGET_OS_OSX && !MEDIAPIPE_DISABLE_GPU
        if (image_data == nullptr) {
          throw RaisePyError(PyExc_RuntimeError,
                             absl::StrFormat("Image decoding failed (%s): %s",
                                             stbi_failure_reason(), file_name)
                                 .c_str());
        }
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> image_guard(
            image_data, stbi_image_free);
        ImageFrameSharedPtr image_frame;
        switch (channels) {
          case 1:
            image_frame = std::make_shared<ImageFrame>(
                ImageFormat::GRAY8, width, height, width, image_data,
                stbi_image_free);
            image_guard.release();
            break;
#if !TARGET_OS_OSX || MEDIAPIPE_DISABLE_GPU
          case 3:
            image_frame = std::make_shared<ImageFrame>(
                ImageFormat::SRGB, width, height, 3 * width, image_data,
                stbi_image_free);
            image_guard.release();
            break;
#endif  // !TARGET_OS_OSX || MEDIAPIPE_DISABLE_GPU
          case 4:
            image_frame = std::make_shared<ImageFrame>(
                ImageFormat::SRGBA, width, height, 4 * width, image_data,
                stbi_image_free);
            image_guard.release();
            break;
          default:
            throw RaisePyError(
                PyExc_RuntimeError,
                absl::StrFormat(
                    "Expected image with 1 (grayscale), 3 (RGB) or 4 "
                    "(RGBA) channels, found %d channels.",
                    channels)
                    .c_str());
        }
        return Image(std::move(image_frame));
      },
      R"doc(Creates `Image` object from the image file.

Args:
  file_name: Image file name.

Returns:
  `Image` object.

Raises:
  RuntimeError if the image file can't be decoded.
  )doc",
      py::arg("file_name"));

  image.def_property_readonly("width", &Image::width)
      .def_property_readonly("height", &Image::height)
      .def_property_readonly("channels", &Image::channels)
      .def_property_readonly("step", &Image::step)
      .def_property_readonly("image_format", &Image::image_format);
}

}  // namespace python
}  // namespace mediapipe
