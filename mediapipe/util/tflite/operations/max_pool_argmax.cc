// Copyright 2018 The TensorFlow Authors.
// Copyright 2019 The MediaPipe Authors.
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
//
// This version has been modified by MediaPipe authors to support argmax
// indices. Details of the modification is marked below in the code.
#include "mediapipe/util/tflite/operations/max_pool_argmax.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>

#include "tflite/builtin_ops.h"                     // from @litert
#include "tflite/c/builtin_op_data.h"               // from @litert
#include "tflite/c/c_api_opaque.h"                  // from @litert
#include "tflite/c/c_api_types.h"                   // from @litert
#include "tflite/c/common.h"                        // from @litert
#include "tflite/kernels/internal/common.h"         // from @litert
#include "tflite/kernels/internal/compatibility.h"  // from @litert
#include "tflite/kernels/internal/runtime_shape.h"  // from @litert
#include "tflite/kernels/internal/types.h"          // from @litert
#include "tflite/kernels/padding.h"                 // from @litert

namespace mediapipe {
namespace tflite_operations {
namespace {

constexpr int kDataInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kIndicesTensor = 1;

::tflite::RuntimeShape GetOpaqueTensorShape(const TfLiteOpaqueTensor* tensor) {
  const int num_dims = TfLiteOpaqueTensorNumDims(tensor);
  if (num_dims < 0) {
    return ::tflite::RuntimeShape();
  }
  ::tflite::RuntimeShape shape(num_dims);
  for (int i = 0; i < num_dims; ++i) {
    shape.SetDim(i, TfLiteOpaqueTensorDim(tensor, i));
  }
  return shape;
}

bool CheckedIntFlatSize(const ::tflite::RuntimeShape& shape, int* flat_size) {
  size_t size = 0;
  if (!shape.CheckedFlatSize(size) ||
      size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }
  *flat_size = static_cast<int>(size);
  return true;
}

void CalculateActivationRangeFloat(TfLiteFusedActivation activation,
                                   float* activation_min,
                                   float* activation_max) {
  if (activation == kTfLiteActRelu) {
    *activation_min = 0.0f;
    *activation_max = std::numeric_limits<float>::max();
  } else if (activation == kTfLiteActRelu6) {
    *activation_min = 0.0f;
    *activation_max = 6.0f;
  } else if (activation == kTfLiteActReluN1To1) {
    *activation_min = -1.0f;
    *activation_max = 1.0f;
  } else {
    *activation_min = std::numeric_limits<float>::lowest();
    *activation_max = std::numeric_limits<float>::max();
  }
}

// These functions were copied from the following places:
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/internal/reference/reference_ops.h
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/pooling.cc

inline void MaxPoolArgmax(const ::tflite::PoolParams& params,
                          const ::tflite::RuntimeShape& input_shape,
                          const float* input_data,
                          const ::tflite::RuntimeShape& output_shape,
                          float* output_data, float* indices_data) {
  // Start of copy from
  // https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/internal/reference/reference_ops.h
  // Start of MediaPipe modificiation.
  TFLITE_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 4);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int stride_height = params.stride_height;
  const int stride_width = params.stride_width;
  for (int batch = 0; batch < batches; ++batch) {
    for (int out_y = 0; out_y < output_height; ++out_y) {
      for (int out_x = 0; out_x < output_width; ++out_x) {
        for (int channel = 0; channel < depth; ++channel) {
          const int in_x_origin =
              (out_x * stride_width) - params.padding_values.width;
          const int in_y_origin =
              (out_y * stride_height) - params.padding_values.height;
          // Compute the boundaries of the filter region clamped so as to
          // ensure that the filter window fits in the input array.
          const int filter_x_start = std::max(0, -in_x_origin);
          const int filter_x_end =
              std::min(params.filter_width, input_width - in_x_origin);
          const int filter_y_start = std::max(0, -in_y_origin);
          const int filter_y_end =
              std::min(params.filter_height, input_height - in_y_origin);
          float max = std::numeric_limits<float>::lowest();
          int max_x = 0;
          int max_y = 0;
          for (int filter_y = filter_y_start; filter_y < filter_y_end;
               ++filter_y) {
            for (int filter_x = filter_x_start; filter_x < filter_x_end;
                 ++filter_x) {
              const int in_x = in_x_origin + filter_x;
              const int in_y = in_y_origin + filter_y;
              float cur =
                  input_data[Offset(input_shape, batch, in_y, in_x, channel)];
              if (cur > max) {
                max = cur;
                max_x = filter_x;
                max_y = filter_y;
              }
            }
          }
          output_data[Offset(output_shape, batch, out_y, out_x, channel)] =
              ::tflite::ActivationFunctionWithMinMax(
                  max, params.float_activation_min,
                  params.float_activation_max);
          if (indices_data) {
            indices_data[Offset(output_shape, batch, out_y, out_x, channel)] =
                max_y * params.filter_width + max_x + 0.1f;
          }
        }
      }
    }
  }
  // End of MediaPipe modification.
  // End of copy.
}

// Start of copy from
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/pooling.cc
// Start of MediaPipe modificiation.
bool ReadPoolParams(const TfLiteOpaqueNode* node, TfLitePoolParams* params) {
  constexpr int kMinPoolParamsSize =
      offsetof(TfLitePoolParams, activation) + sizeof(TfLiteFusedActivation);
  const void* init_data = nullptr;
  int init_data_size = 0;
  if (TfLiteOpaqueNodeGetCustomInitialData(node, &init_data, &init_data_size) !=
          kTfLiteOk ||
      init_data == nullptr || init_data_size < kMinPoolParamsSize) {
    return false;
  }
  *params = TfLitePoolParams{};
  std::memcpy(params, init_data,
              std::min<size_t>(static_cast<size_t>(init_data_size),
                               sizeof(TfLitePoolParams)));
  return true;
}

void* Init(void* /*user_data*/, TfLiteOpaqueContext*, const char*, size_t) {
  return new TfLitePaddingValues();
}

void Free(void* /*user_data*/, TfLiteOpaqueContext*, void* buffer) {
  delete reinterpret_cast<TfLitePaddingValues*>(buffer);
}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  TfLitePoolParams params_storage;
  if (!ReadPoolParams(node, &params_storage)) {
    return kTfLiteError;
  }
  const TfLitePoolParams* params = &params_storage;
  TfLitePaddingValues* data_padding =
      reinterpret_cast<TfLitePaddingValues*>(TfLiteOpaqueNodeGetUserData(node));
  if (data_padding == nullptr || params->stride_width <= 0 ||
      params->stride_height <= 0 || params->filter_width <= 0 ||
      params->filter_height <= 0 ||
      (params->padding != kTfLitePaddingSame &&
       params->padding != kTfLitePaddingValid)) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueNodeNumberOfInputs(node) != 1 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 2) {
    return kTfLiteError;
  }
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  TfLiteOpaqueTensor* indices =
      TfLiteOpaqueNodeGetOutput(context, node, kIndicesTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  if (output == nullptr || indices == nullptr || input == nullptr) {
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(indices) != kTfLiteFloat32) {
    return kTfLiteError;
  }

  int batches = TfLiteOpaqueTensorDim(input, 0);
  int height = TfLiteOpaqueTensorDim(input, 1);
  int width = TfLiteOpaqueTensorDim(input, 2);
  int channels_out = TfLiteOpaqueTensorDim(input, 3);
  if (batches < 0 || height < 0 || width < 0 || channels_out < 0) {
    return kTfLiteError;
  }

  // Matching GetWindowedOutputSize in TensorFlow.
  auto padding = params->padding;
  auto compute_out_size = [padding](int image_size, int filter_size,
                                    int stride) -> int {
    return padding == kTfLitePaddingSame ? (image_size + stride - 1) / stride
           : padding == kTfLitePaddingValid
               ? (image_size - filter_size + stride) / stride
               : 0;
  };

  int out_width =
      compute_out_size(width, params->filter_width, params->stride_width);
  int out_height =
      compute_out_size(height, params->filter_height, params->stride_height);
  if (out_width < 0 || out_height < 0) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size) ||
      !CheckedIntFlatSize(::tflite::RuntimeShape(
                              {batches, out_height, out_width, channels_out}),
                          &output_flat_size)) {
    return kTfLiteError;
  }

  data_padding->height = ::tflite::ComputePadding(
      params->stride_height, 1, height, params->filter_height, out_height);
  data_padding->width = ::tflite::ComputePadding(
      params->stride_width, 1, width, params->filter_width, out_width);

  TfLiteIntArray* output_size = TfLiteIntArrayCreate(4);
  output_size->data[0] = batches;
  output_size->data[1] = out_height;
  output_size->data[2] = out_width;
  output_size->data[3] = channels_out;
  TfLiteIntArray* indices_size = TfLiteIntArrayCopy(output_size);
  if (TfLiteOpaqueContextResizeTensor(context, output, output_size) !=
      kTfLiteOk) {
    TfLiteIntArrayFree(indices_size);
    return kTfLiteError;
  }
  if (TfLiteOpaqueContextResizeTensor(context, indices, indices_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  TfLitePoolParams params_storage;
  if (!ReadPoolParams(node, &params_storage)) {
    return kTfLiteError;
  }
  const TfLitePoolParams* params = &params_storage;
  TfLitePaddingValues* data_padding =
      reinterpret_cast<TfLitePaddingValues*>(TfLiteOpaqueNodeGetUserData(node));
  if (data_padding == nullptr || params->stride_width <= 0 ||
      params->stride_height <= 0 || params->filter_width <= 0 ||
      params->filter_height <= 0) {
    return kTfLiteError;
  }

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  TfLiteOpaqueTensor* indices =
      TfLiteOpaqueNodeGetOutput(context, node, kIndicesTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  if (output == nullptr || indices == nullptr || input == nullptr) {
    return kTfLiteError;
  }
  const ::tflite::RuntimeShape input_shape = GetOpaqueTensorShape(input);
  const ::tflite::RuntimeShape output_shape = GetOpaqueTensorShape(output);
  const ::tflite::RuntimeShape indices_shape = GetOpaqueTensorShape(indices);
  if (input_shape.DimensionsCount() != 4 ||
      output_shape.DimensionsCount() != 4 || indices_shape != output_shape) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(input_shape, &input_flat_size) ||
      !CheckedIntFlatSize(output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input) / sizeof(float) <
          static_cast<size_t>(input_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size) ||
      TfLiteOpaqueTensorByteSize(indices) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if ((input_flat_size > 0 && TfLiteOpaqueTensorData(input) == nullptr) ||
      (output_flat_size > 0 && (TfLiteOpaqueTensorData(output) == nullptr ||
                                TfLiteOpaqueTensorData(indices) == nullptr))) {
    return kTfLiteError;
  }

  float activation_min, activation_max;
  CalculateActivationRangeFloat(params->activation, &activation_min,
                                &activation_max);
  ::tflite::PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = data_padding->height;
  op_params.padding_values.width = data_padding->width;
  op_params.float_activation_min = activation_min;
  op_params.float_activation_max = activation_max;
  MaxPoolArgmax(op_params, input_shape,
                static_cast<const float*>(TfLiteOpaqueTensorData(input)),
                output_shape,
                static_cast<float*>(TfLiteOpaqueTensorData(output)),
                static_cast<float*>(TfLiteOpaqueTensorData(indices)));
  return kTfLiteOk;
}
// End of MediaPipe modification.
// End of copy.

}  // namespace

TfLiteRegistration* RegisterMaxPoolingWithArgmax2D() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op = TfLiteOperatorCreate(
        kTfLiteBuiltinCustom, "MaxPoolingWithArgmax2D", /*version=*/1,
        /*user_data=*/nullptr);
    TfLiteOperatorSetInitWithData(op, Init);
    TfLiteOperatorSetFreeWithData(op, Free);
    TfLiteOperatorSetPrepareWithData(op, Prepare);
    TfLiteOperatorSetInvokeWithData(op, Eval);
    r.registration_external = op;
    return r;
  }();
  return &reg;
}

}  // namespace tflite_operations
}  // namespace mediapipe
