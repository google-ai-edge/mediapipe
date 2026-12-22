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

#include "mediapipe/util/tflite/operations/max_unpooling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "tflite/builtin_ops.h"                     // from @litert
#include "tflite/c/builtin_op_data.h"               // from @litert
#include "tflite/c/c_api_opaque.h"                  // from @litert
#include "tflite/c/c_api_types.h"                   // from @litert
#include "tflite/c/common.h"                        // from @litert
#include "tflite/kernels/internal/compatibility.h"  // from @litert
#include "tflite/kernels/internal/runtime_shape.h"  // from @litert
#include "tflite/kernels/internal/types.h"          // from @litert
#include "tflite/kernels/padding.h"                 // from @litert

namespace mediapipe {
namespace tflite_operations {
namespace {

constexpr int kDataInputTensor = 0;
constexpr int kIndicesTensor = 1;
constexpr int kOutputTensor = 0;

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

inline void MaxUnpooling(const ::tflite::PoolParams& params,
                         const ::tflite::RuntimeShape& input_shape,
                         const float* input_data, const float* indices_data,
                         const ::tflite::RuntimeShape& output_shape,
                         float* output_data) {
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
  size_t output_flat_size = 0;
  if (!output_shape.CheckedFlatSize(output_flat_size) ||
      output_flat_size == 0) {
    return;
  }
  std::memset(output_data, 0, output_flat_size * sizeof(float));
  const float max_filter_idx = static_cast<float>(params.filter_width) *
                               static_cast<float>(params.filter_height);
  for (int batch = 0; batch < batches; ++batch) {
    for (int in_y = 0; in_y < input_height; ++in_y) {
      for (int in_x = 0; in_x < input_width; ++in_x) {
        for (int channel = 0; channel < depth; ++channel) {
          const auto input_offset =
              Offset(input_shape, batch, in_y, in_x, channel);
          const float raw_idx = indices_data[input_offset];
          if (!(raw_idx >= 0.0f) || raw_idx >= max_filter_idx) {
            continue;
          }
          const int idx = static_cast<int>(raw_idx);
          const int max_x = idx % params.filter_width;
          const int max_y = idx / params.filter_width;
          const int64_t out_x = static_cast<int64_t>(in_x) * stride_width -
                                params.padding_values.width + max_x;
          const int64_t out_y = static_cast<int64_t>(in_y) * stride_height -
                                params.padding_values.height + max_y;
          if (out_x >= 0 && out_x < output_width && out_y >= 0 &&
              out_y < output_height) {
            output_data[Offset(output_shape, batch, static_cast<int>(out_y),
                               static_cast<int>(out_x), channel)] =
                input_data[input_offset];
          }
        }
      }
    }
  }
}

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
  if (data_padding == nullptr || params->filter_width <= 0 ||
      params->filter_height <= 0 || params->stride_width <= 0 ||
      params->stride_height <= 0) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueNodeNumberOfInputs(node) != 2 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 1) {
    return kTfLiteError;
  }
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  const TfLiteOpaqueTensor* indices =
      TfLiteOpaqueNodeGetInput(context, node, kIndicesTensor);
  if (output == nullptr || input == nullptr || indices == nullptr) {
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorNumDims(indices) != 4 ||
      TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(indices) != kTfLiteFloat32) {
    return kTfLiteError;
  }
  for (int i = 0; i < 4; ++i) {
    if (TfLiteOpaqueTensorDim(indices, i) != TfLiteOpaqueTensorDim(input, i)) {
      return kTfLiteError;
    }
  }

  int batches = TfLiteOpaqueTensorDim(input, 0);
  int height = TfLiteOpaqueTensorDim(input, 1);
  int width = TfLiteOpaqueTensorDim(input, 2);
  int channels_out = TfLiteOpaqueTensorDim(input, 3);
  if (batches < 0 || height < 0 || width < 0 || channels_out < 0) {
    return kTfLiteError;
  }

  const int64_t out_width_64 =
      static_cast<int64_t>(width) * params->filter_width;
  const int64_t out_height_64 =
      static_cast<int64_t>(height) * params->filter_height;
  if (out_width_64 > std::numeric_limits<int>::max() ||
      out_height_64 > std::numeric_limits<int>::max()) {
    return kTfLiteError;
  }
  int out_width = static_cast<int>(out_width_64);
  int out_height = static_cast<int>(out_height_64);
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size) ||
      !CheckedIntFlatSize(::tflite::RuntimeShape(
                              {batches, out_height, out_width, channels_out}),
                          &output_flat_size)) {
    return kTfLiteError;
  }
  data_padding->height = ::tflite::ComputePadding(
      params->stride_height, 1, out_height, params->filter_height, height);
  data_padding->width = ::tflite::ComputePadding(
      params->stride_width, 1, out_width, params->filter_width, width);

  TfLiteIntArray* output_size = TfLiteIntArrayCreate(4);
  output_size->data[0] = batches;
  output_size->data[1] = out_height;
  output_size->data[2] = out_width;
  output_size->data[3] = channels_out;
  return TfLiteOpaqueContextResizeTensor(context, output, output_size);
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
  if (data_padding == nullptr || params->filter_width <= 0 ||
      params->filter_height <= 0 || params->stride_width <= 0 ||
      params->stride_height <= 0) {
    return kTfLiteError;
  }

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  const TfLiteOpaqueTensor* indices =
      TfLiteOpaqueNodeGetInput(context, node, kIndicesTensor);
  if (output == nullptr || input == nullptr || indices == nullptr) {
    return kTfLiteError;
  }
  const ::tflite::RuntimeShape input_shape = GetOpaqueTensorShape(input);
  const ::tflite::RuntimeShape indices_shape = GetOpaqueTensorShape(indices);
  const ::tflite::RuntimeShape output_shape = GetOpaqueTensorShape(output);
  if (input_shape.DimensionsCount() != 4 ||
      output_shape.DimensionsCount() != 4 || input_shape != indices_shape) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(input_shape, &input_flat_size) ||
      !CheckedIntFlatSize(output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input) / sizeof(float) <
          static_cast<size_t>(input_flat_size) ||
      TfLiteOpaqueTensorByteSize(indices) / sizeof(float) <
          static_cast<size_t>(input_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if ((input_flat_size > 0 && (TfLiteOpaqueTensorData(input) == nullptr ||
                               TfLiteOpaqueTensorData(indices) == nullptr)) ||
      (output_flat_size > 0 && TfLiteOpaqueTensorData(output) == nullptr)) {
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
  MaxUnpooling(op_params, input_shape,
               static_cast<const float*>(TfLiteOpaqueTensorData(input)),
               static_cast<const float*>(TfLiteOpaqueTensorData(indices)),
               output_shape,
               static_cast<float*>(TfLiteOpaqueTensorData(output)));
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* RegisterMaxUnpooling2D() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "MaxUnpooling2D",
                             /*version=*/1, /*user_data=*/nullptr);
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
