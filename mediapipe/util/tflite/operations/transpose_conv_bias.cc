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
// This version has been modified by MediaPipe authors to support bias. Details
// of the modification is marked below in the code.

#include "mediapipe/util/tflite/operations/transpose_conv_bias.h"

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

namespace mediapipe {
namespace tflite_operations {
namespace {

constexpr int kWeightsTensor = 1;
constexpr int kBiasTensor = 2;
constexpr int kDataInputTensor = 0;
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

// These functions were copied from the following places:
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/internal/reference/reference_ops.h
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/transpose_conv.cc

inline void TransposeConvBias(
    const ::tflite::ConvParams& params,
    const ::tflite::RuntimeShape& input_shape, const float* input_data,
    const ::tflite::RuntimeShape& filter_shape, const float* filter_data,
    const ::tflite::RuntimeShape& bias_shape, const float* bias_data,
    const ::tflite::RuntimeShape& output_shape, float* output_data,
    const ::tflite::RuntimeShape& im2col_shape, float* im2col_data) {
  // Start of copy from
  // https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/internal/reference/reference_ops.h
  const int stride_width = params.stride_width;
  const int stride_height = params.stride_height;
  const int pad_width = params.padding_values.width;
  const int pad_height = params.padding_values.height;

  TFLITE_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  TFLITE_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
  TFLITE_DCHECK_EQ(bias_shape.DimensionsCount(), 1);
  TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 4);
  (void)im2col_data;   // only used in optimized code.
  (void)im2col_shape;  // only used in optimized code.

  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  // Start of MediaPipe modificiation.

  for (int batch = 0; batch < batches; ++batch) {
    for (int out_y = 0; out_y < output_height; out_y++) {
      for (int out_x = 0; out_x < output_width; out_x++) {
        for (int out_channel = 0; out_channel < output_depth; out_channel++) {
          output_data[Offset(output_shape, batch, out_y, out_x, out_channel)] =
              bias_data[out_channel];
        }
      }
    }

    for (int in_y = 0; in_y < input_height; ++in_y) {
      for (int in_x = 0; in_x < input_width; ++in_x) {
        for (int in_channel = 0; in_channel < input_depth; ++in_channel) {
          // Loop through the output elements it will influence
          const int out_x_origin = (in_x * stride_width) - pad_width;
          const int out_y_origin = (in_y * stride_height) - pad_height;
          for (int filter_y = 0; filter_y < filter_height; ++filter_y) {
            for (int filter_x = 0; filter_x < filter_width; ++filter_x) {
              for (int out_channel = 0; out_channel < output_depth;
                   ++out_channel) {
                // Compute output element location
                const int out_x = out_x_origin + filter_x;
                const int out_y = out_y_origin + filter_y;
                // We cannot accumulate out of bounds
                if ((out_x >= 0) && (out_x < output_width) && (out_y >= 0) &&
                    (out_y < output_height)) {
                  float input_value = input_data[Offset(
                      input_shape, batch, in_y, in_x, in_channel)];
                  float filter_value =
                      filter_data[Offset(filter_shape, out_channel, filter_y,
                                         filter_x, in_channel)];
                  output_data[Offset(output_shape, batch, out_y, out_x,
                                     out_channel)] +=
                      input_value * filter_value;
                }
              }
            }
          }
        }
      }
    }
  }
  // End of MediaPipe modification.
  // End of copy.
}

// Start of copy from
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/transpose_conv.cc
bool ReadTransposeConvParams(const TfLiteOpaqueNode* node,
                             TfLiteTransposeConvParams* params) {
  constexpr int kMinTransposeConvParamsSize =
      offsetof(TfLiteTransposeConvParams, stride_height) + sizeof(int);
  const void* init_data = nullptr;
  int init_data_size = 0;
  if (TfLiteOpaqueNodeGetCustomInitialData(node, &init_data, &init_data_size) !=
          kTfLiteOk ||
      init_data == nullptr || init_data_size < kMinTransposeConvParamsSize) {
    return false;
  }
  *params = TfLiteTransposeConvParams{};
  std::memcpy(params, init_data,
              std::min<size_t>(static_cast<size_t>(init_data_size),
                               sizeof(TfLiteTransposeConvParams)));
  return true;
}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  if (TfLiteOpaqueNodeNumberOfInputs(node) != 3 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 1) {
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* weights =
      TfLiteOpaqueNodeGetInput(context, node, kWeightsTensor);
  const TfLiteOpaqueTensor* bias =
      TfLiteOpaqueNodeGetInput(context, node, kBiasTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (weights == nullptr || bias == nullptr || input == nullptr ||
      output == nullptr) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorNumDims(weights) != 4 ||
      TfLiteOpaqueTensorNumDims(bias) != 1) {
    return kTfLiteError;
  }

  // Start of MediaPipe modificiation.
  if (TfLiteOpaqueTensorDim(weights, 0) != TfLiteOpaqueTensorDim(bias, 0)) {
    return kTfLiteError;
  }

  // Currently only supports float32.
  const TfLiteType data_type = TfLiteOpaqueTensorType(input);
  if (data_type != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != data_type ||
      TfLiteOpaqueTensorType(weights) != data_type ||
      TfLiteOpaqueTensorType(bias) != data_type) {
    return kTfLiteError;
  }

  // Ensure that weights and inputs have the same channel dimension.
  // Note: TOCO will reorder weights in the following format: OHWI.
  if (TfLiteOpaqueTensorDim(input, 3) != TfLiteOpaqueTensorDim(weights, 3)) {
    return kTfLiteError;
  }

  // Ensure that weights and bias have the same output channel dimension.
  if (TfLiteOpaqueTensorDim(weights, 0) != TfLiteOpaqueTensorDim(bias, 0)) {
    return kTfLiteError;
  }

  TfLiteTransposeConvParams params_storage;
  if (!ReadTransposeConvParams(node, &params_storage)) {
    return kTfLiteError;
  }
  const TfLiteTransposeConvParams* params = &params_storage;
  const int filter_width = TfLiteOpaqueTensorDim(weights, 2);
  const int filter_height = TfLiteOpaqueTensorDim(weights, 1);
  const int stride_width = params->stride_width;
  const int stride_height = params->stride_height;
  const int in_width = TfLiteOpaqueTensorDim(input, 2);
  const int in_height = TfLiteOpaqueTensorDim(input, 1);
  if (stride_width <= 0 || stride_height <= 0 || filter_width <= 0 ||
      filter_height <= 0 || in_width <= 0 || in_height <= 0 ||
      TfLiteOpaqueTensorDim(input, 0) < 0 ||
      TfLiteOpaqueTensorDim(weights, 0) < 0) {
    return kTfLiteError;
  }

  TfLitePaddingValues padding_size{0, 0};
  if (params->padding == kTfLitePaddingSame) {
    padding_size.height =
        std::max(0, filter_height - (in_height - 1) % stride_height - 1);
    padding_size.width =
        std::max(0, filter_width - (in_width - 1) % stride_width - 1);
  }
  const int64_t out_height =
      static_cast<int64_t>(stride_height) * (in_height - 1) + filter_height -
      padding_size.height;
  const int64_t out_width =
      static_cast<int64_t>(stride_width) * (in_width - 1) + filter_width -
      padding_size.width;
  if (out_height <= 0 || out_width <= 0 ||
      out_height > std::numeric_limits<int>::max() ||
      out_width > std::numeric_limits<int>::max()) {
    return kTfLiteError;
  }
  int flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &flat_size) ||
      !CheckedIntFlatSize(GetOpaqueTensorShape(weights), &flat_size) ||
      !CheckedIntFlatSize(GetOpaqueTensorShape(bias), &flat_size) ||
      !CheckedIntFlatSize(
          ::tflite::RuntimeShape(
              {TfLiteOpaqueTensorDim(input, 0), static_cast<int>(out_height),
               static_cast<int>(out_width), TfLiteOpaqueTensorDim(weights, 0)}),
          &flat_size)) {
    return kTfLiteError;
  }

  // Get height and width of the output image.
  TfLiteIntArray* output_shape_array = TfLiteIntArrayCreate(4);
  output_shape_array->data[0] = TfLiteOpaqueTensorDim(input, 0);
  output_shape_array->data[1] = static_cast<int>(out_height);
  output_shape_array->data[2] = static_cast<int>(out_width);
  output_shape_array->data[3] = TfLiteOpaqueTensorDim(weights, 0);
  if (TfLiteOpaqueContextResizeTensor(context, output, output_shape_array) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  return kTfLiteOk;
  // End of MediaPipe modification.
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const TfLiteOpaqueTensor* weights =
      TfLiteOpaqueNodeGetInput(context, node, kWeightsTensor);
  const TfLiteOpaqueTensor* bias =
      TfLiteOpaqueNodeGetInput(context, node, kBiasTensor);
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInputTensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (weights == nullptr || bias == nullptr || input == nullptr ||
      output == nullptr) {
    return kTfLiteError;
  }

  TfLiteTransposeConvParams params_storage;
  if (!ReadTransposeConvParams(node, &params_storage)) {
    return kTfLiteError;
  }
  const TfLiteTransposeConvParams* params = &params_storage;

  const int filter_width = TfLiteOpaqueTensorDim(weights, 2);
  const int filter_height = TfLiteOpaqueTensorDim(weights, 1);
  const int stride_width = params->stride_width;
  const int stride_height = params->stride_height;
  const int in_width = TfLiteOpaqueTensorDim(input, 2);
  const int in_height = TfLiteOpaqueTensorDim(input, 1);
  if (stride_width <= 0 || stride_height <= 0 || filter_width <= 0 ||
      filter_height <= 0 || in_width <= 0 || in_height <= 0) {
    return kTfLiteError;
  }

  TfLitePaddingValues padding_size{0, 0};
  if (params->padding == kTfLitePaddingSame) {
    padding_size.height =
        std::max(0, filter_height - (in_height - 1) % stride_height - 1);
    padding_size.width =
        std::max(0, filter_width - (in_width - 1) % stride_width - 1);
  }

  // Start of MediaPipe modificiation.

  // Currently only support float32.
  switch (TfLiteOpaqueTensorType(input)) {
    case kTfLiteFloat32: {
      ::tflite::ConvParams op_params;
      op_params.padding_type = ::tflite::PaddingType::kSame;
      op_params.padding_values.width = padding_size.width / 2;
      op_params.padding_values.height = padding_size.height / 2;
      op_params.stride_width = stride_width;
      op_params.stride_height = stride_height;

      const ::tflite::RuntimeShape input_shape = GetOpaqueTensorShape(input);
      const ::tflite::RuntimeShape weights_shape =
          GetOpaqueTensorShape(weights);
      const ::tflite::RuntimeShape bias_shape = GetOpaqueTensorShape(bias);
      const ::tflite::RuntimeShape output_shape = GetOpaqueTensorShape(output);
      int input_flat_size = 0;
      int weights_flat_size = 0;
      int bias_flat_size = 0;
      int output_flat_size = 0;
      if (input_shape.DimensionsCount() != 4 ||
          weights_shape.DimensionsCount() != 4 ||
          bias_shape.DimensionsCount() != 1 ||
          output_shape.DimensionsCount() != 4 ||
          !CheckedIntFlatSize(input_shape, &input_flat_size) ||
          !CheckedIntFlatSize(weights_shape, &weights_flat_size) ||
          !CheckedIntFlatSize(bias_shape, &bias_flat_size) ||
          !CheckedIntFlatSize(output_shape, &output_flat_size) ||
          TfLiteOpaqueTensorByteSize(input) / sizeof(float) <
              static_cast<size_t>(input_flat_size) ||
          TfLiteOpaqueTensorByteSize(weights) / sizeof(float) <
              static_cast<size_t>(weights_flat_size) ||
          TfLiteOpaqueTensorByteSize(bias) / sizeof(float) <
              static_cast<size_t>(bias_flat_size) ||
          TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
              static_cast<size_t>(output_flat_size)) {
        return kTfLiteError;
      }
      float* output_data = static_cast<float*>(TfLiteOpaqueTensorData(output));
      const float* input_data =
          static_cast<const float*>(TfLiteOpaqueTensorData(input));
      const float* weights_data =
          static_cast<const float*>(TfLiteOpaqueTensorData(weights));
      const float* bias_data =
          static_cast<const float*>(TfLiteOpaqueTensorData(bias));
      if (output_flat_size > 0 &&
          (output_data == nullptr || input_data == nullptr ||
           weights_data == nullptr || bias_data == nullptr)) {
        return kTfLiteError;
      }
      TransposeConvBias(
          op_params, input_shape, input_data, weights_shape, weights_data,
          bias_shape, bias_data, output_shape, output_data,
          // Last two args specify im2col which reference_ops ignores.
          // (Note this does not lead to a performance regression, as the
          // previous optimized version was just a copy of the reference code.)
          // TODO: Allocate im2col tensors and switch to
          // optimized_ops.
          output_shape, output_data);
      break;
    }
    default:
      TfLiteOpaqueContextReportError(context,
                                     "Type %d, not currently supported.",
                                     TfLiteOpaqueTensorType(input));
      return kTfLiteError;
  }

  // End of MediaPipe modification.

  return kTfLiteOk;
}
// End of copy.

}  // namespace

TfLiteRegistration* RegisterConvolution2DTransposeBias() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op = TfLiteOperatorCreate(
        kTfLiteBuiltinCustom, "Convolution2DTransposeBias", /*version=*/1,
        /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, Prepare);
    TfLiteOperatorSetInvokeWithData(op, Eval);
    r.registration_external = op;
    return r;
  }();
  return &reg;
}

}  // namespace tflite_operations
}  // namespace mediapipe
