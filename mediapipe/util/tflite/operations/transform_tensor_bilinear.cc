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

#include "mediapipe/util/tflite/operations/transform_tensor_bilinear.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tflite/builtin_ops.h"       // from @litert
#include "tflite/c/c_api_opaque.h"    // from @litert
#include "tflite/c/c_api_types.h"     // from @litert
#include "tflite/c/common.h"          // from @litert
#include "tflite/delegates/gpu/common/mediapipe/transform_tensor_bilinear.h"  // from @litert
#include "tflite/delegates/gpu/common/types.h"      // from @litert
#include "tflite/kernels/internal/common.h"         // from @litert
#include "tflite/kernels/internal/compatibility.h"  // from @litert
#include "tflite/kernels/internal/runtime_shape.h"  // from @litert

namespace mediapipe {
namespace tflite_operations {
namespace {

constexpr int kDataInput0Tensor = 0;
constexpr int kDataInput1Tensor = 1;
constexpr int kOutputTensor = 0;

tflite::RuntimeShape GetOpaqueTensorShape(const TfLiteOpaqueTensor* tensor) {
  const int num_dims = TfLiteOpaqueTensorNumDims(tensor);
  if (num_dims < 0) {
    return tflite::RuntimeShape();
  }
  tflite::RuntimeShape shape(num_dims);
  for (int i = 0; i < num_dims; ++i) {
    shape.SetDim(i, TfLiteOpaqueTensorDim(tensor, i));
  }
  return shape;
}

bool CheckedIntFlatSize(const tflite::RuntimeShape& shape, int* flat_size) {
  size_t size = 0;
  if (!shape.CheckedFlatSize(size) ||
      size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }
  *flat_size = static_cast<int>(size);
  return true;
}

bool HasValidTransformMatrix(const TfLiteOpaqueTensor* tensor) {
  if (tensor == nullptr || TfLiteOpaqueTensorType(tensor) != kTfLiteFloat32) {
    return false;
  }
  const int num_dims = TfLiteOpaqueTensorNumDims(tensor);
  if (num_dims <= 0) {
    return false;
  }
  int64_t flat_size = 1;
  for (int i = 0; i < num_dims; ++i) {
    const int dim = TfLiteOpaqueTensorDim(tensor, i);
    if (dim <= 0) {
      return false;
    }
    if (flat_size < 8) {
      flat_size *= dim;
    }
  }
  return flat_size >= 8;
}

float DotProduct(const tflite::gpu::float4& l, const tflite::gpu::float4& r) {
  return l.x * r.x + l.y * r.y + l.z * r.z + l.w * r.w;
}
namespace v1 {

inline void TransformTensor(
    const tflite::gpu::TransformTensorBilinearAttributes& params,
    const tflite::RuntimeShape& input0_shape,
    const float* input_data_0,  // data
    const tflite::RuntimeShape& input1_shape,
    const float* input_data_1,  // transformation matrix
    const tflite::RuntimeShape& output_shape, float* output_data) {
  TFLITE_CHECK_EQ(input0_shape.DimensionsCount(), 4);
  TFLITE_CHECK_EQ(output_shape.DimensionsCount(), 4);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_channels = output_shape.Dims(3);

  const int input_height = input0_shape.Dims(1);
  const int input_width = input0_shape.Dims(2);
  const int input_channels = input0_shape.Dims(3);

  tflite::RuntimeShape input_shape_with_batch{/*batch=*/1, input_height,
                                              input_width, input_channels};
  tflite::RuntimeShape output_shape_with_batch{/*batch=*/1, output_height,
                                               output_width, output_channels};

  // Read first two rows of transformation matrix
  tflite::gpu::float4 x_transform(input_data_1[0], input_data_1[1],
                                  input_data_1[2], input_data_1[3]);
  tflite::gpu::float4 y_transform(input_data_1[4], input_data_1[5],
                                  input_data_1[6], input_data_1[7]);

  for (int out_y = 0; out_y < output_height; ++out_y) {
    for (int out_x = 0; out_x < output_width; ++out_x) {
      tflite::gpu::float4 coord(
          static_cast<float>(out_x), static_cast<float>(out_y),
          static_cast<float>(0.0), static_cast<float>(1.0));

      // Transformed coordinates.
      tflite::gpu::float2 tc(DotProduct(x_transform, coord),
                             DotProduct(y_transform, coord));

      bool out_of_bound = tc.x < 0.0 || tc.x > input_width - 1 || tc.y < 0.0 ||
                          tc.y > input_height - 1;

      for (int out_z = 0; out_z < output_channels; ++out_z) {
        float result = 0;
        if (!out_of_bound) {
          // Corners position:
          // q_11 --- q_21
          // ----     ----
          // q_12 --- q_22

          auto ReadValue = [&](int h, int w) -> float {
            return h < 0 || w < 0 || h >= input_height || w >= input_width
                       ? 0
                       : input_data_0[Offset(input_shape_with_batch, 0, h, w,
                                             out_z)];
          };

          float q_11 = ReadValue(floor(tc.y), floor(tc.x));
          float q_21 = ReadValue(floor(tc.y), floor(tc.x) + 1);
          float q_12 = ReadValue(floor(tc.y) + 1, floor(tc.x));
          float q_22 = ReadValue(floor(tc.y) + 1, floor(tc.x) + 1);

          float right_contrib = tc.x - floor(tc.x);
          float lower_contrib = tc.y - floor(tc.y);

          float upper = (1.0 - right_contrib) * q_11 + right_contrib * q_21;
          float lower = (1.0 - right_contrib) * q_12 + right_contrib * q_22;

          result = lower_contrib * lower + (1.0 - lower_contrib) * upper;
        }

        const int out_offset =
            Offset(output_shape_with_batch, 0, out_y, out_x, out_z);

        output_data[out_offset] = result;
      }
    }
  }
}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  if (TfLiteOpaqueNodeNumberOfInputs(node) != 2 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 1) {
    return kTfLiteError;
  }
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput0Tensor);
  const TfLiteOpaqueTensor* input1 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput1Tensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (input == nullptr || output == nullptr ||
      !HasValidTransformMatrix(input1)) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorNumDims(output) != 4 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorDim(input, 0) != 1 ||
      TfLiteOpaqueTensorDim(output, 0) != 1 ||
      TfLiteOpaqueTensorDim(input, 3) != TfLiteOpaqueTensorDim(output, 3) ||
      TfLiteOpaqueTensorDim(input, 1) < 0 ||
      TfLiteOpaqueTensorDim(input, 2) < 0 ||
      TfLiteOpaqueTensorDim(input, 3) < 0 ||
      TfLiteOpaqueTensorDim(output, 1) < 0 ||
      TfLiteOpaqueTensorDim(output, 2) < 0) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size) ||
      !CheckedIntFlatSize(GetOpaqueTensorShape(output), &output_flat_size)) {
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const void* init_data = nullptr;
  int init_data_size = 0;
  if (TfLiteOpaqueNodeGetCustomInitialData(node, &init_data, &init_data_size) !=
          kTfLiteOk ||
      init_data == nullptr || init_data_size <= 0 ||
      !flexbuffers::VerifyBuffer(static_cast<const uint8_t*>(init_data),
                                 static_cast<size_t>(init_data_size))) {
    TfLiteOpaqueContextReportError(
        context, "Invalid or missing custom_options FlexBuffer.");
    return kTfLiteError;
  }
  tflite::gpu::TransformTensorBilinearAttributes op_params;
  tflite::gpu::BHWC output_shape;
  auto status = tflite::gpu::ParseTransformTensorBilinearV1Attributes(
      init_data, init_data_size, &op_params, &output_shape);
  if (!status.ok()) {
    TfLiteOpaqueContextReportError(context, "%.*s",
                                   static_cast<int>(status.message().size()),
                                   status.message().data());
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* input0 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput0Tensor);
  const TfLiteOpaqueTensor* input1 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput1Tensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (input0 == nullptr || output == nullptr ||
      !HasValidTransformMatrix(input1) ||
      TfLiteOpaqueTensorByteSize(input1) < 8 * sizeof(float) ||
      TfLiteOpaqueTensorData(input1) == nullptr) {
    return kTfLiteError;
  }
  const tflite::RuntimeShape input0_shape = GetOpaqueTensorShape(input0);
  const tflite::RuntimeShape runtime_output_shape =
      GetOpaqueTensorShape(output);
  if (input0_shape.DimensionsCount() != 4 ||
      runtime_output_shape.DimensionsCount() != 4 ||
      input0_shape.Dims(3) != runtime_output_shape.Dims(3)) {
    return kTfLiteError;
  }
  int input0_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(input0_shape, &input0_flat_size) ||
      !CheckedIntFlatSize(runtime_output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input0) / sizeof(float) <
          static_cast<size_t>(input0_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if ((input0_flat_size > 0 && TfLiteOpaqueTensorData(input0) == nullptr) ||
      (output_flat_size > 0 && TfLiteOpaqueTensorData(output) == nullptr)) {
    return kTfLiteError;
  }

  TransformTensor(op_params, input0_shape,
                  static_cast<const float*>(TfLiteOpaqueTensorData(input0)),
                  GetOpaqueTensorShape(input1),
                  static_cast<const float*>(TfLiteOpaqueTensorData(input1)),
                  runtime_output_shape,
                  static_cast<float*>(TfLiteOpaqueTensorData(output)));
  return kTfLiteOk;
}
}  // namespace v1

namespace v2 {

inline void TransformTensorBilinearV2(
    const tflite::gpu::TransformTensorBilinearAttributes& params,
    const tflite::RuntimeShape& input0_shape,
    const float* input_data_0,  // data
    const tflite::RuntimeShape& input1_shape,
    const float* input_data_1,  // transformation matrix
    const tflite::RuntimeShape& output_shape, float* output_data) {
  TFLITE_CHECK_EQ(input0_shape.DimensionsCount(), 4);
  TFLITE_CHECK_EQ(output_shape.DimensionsCount(), 4);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_channels = output_shape.Dims(3);

  const int input_height = input0_shape.Dims(1);
  const int input_width = input0_shape.Dims(2);
  const int input_channels = input0_shape.Dims(3);

  tflite::RuntimeShape input_shape_with_batch{/*batch=*/1, input_height,
                                              input_width, input_channels};
  tflite::RuntimeShape output_shape_with_batch{/*batch=*/1, output_height,
                                               output_width, output_channels};

  // Read first two rows of transformation matrix
  tflite::gpu::float4 x_transform(input_data_1[0], input_data_1[1],
                                  input_data_1[2], input_data_1[3]);
  tflite::gpu::float4 y_transform(input_data_1[4], input_data_1[5],
                                  input_data_1[6], input_data_1[7]);

  // Align corners correction: T -> S * ( T * A ), where T is a
  // transformation matrix, and subtruction and addition matrices are:
  // S            A
  // 1 0 0 -0.5   1 0 0 0.5
  // 0 1 0 -0.5   0 1 0 0.5
  // 0 0 1 0      0 0 1 0
  // 0 0 0 1      0 0 0 1
  // Transformation matrix column 3 and rows 3, 4 are identity, which makes
  // the final formula pretty simple and easy to get if doing a manual
  // multiuplication.
  x_transform[3] += x_transform[0] * 0.5 + x_transform[1] * 0.5 - 0.5;
  y_transform[3] += y_transform[0] * 0.5 + y_transform[1] * 0.5 - 0.5;

  for (int out_y = 0; out_y < output_height; ++out_y) {
    for (int out_x = 0; out_x < output_width; ++out_x) {
      tflite::gpu::float4 coord(
          static_cast<float>(out_x), static_cast<float>(out_y),
          static_cast<float>(0.0), static_cast<float>(1.0));

      // Transformed coordinates.
      tflite::gpu::float2 tc(DotProduct(x_transform, coord),
                             DotProduct(y_transform, coord));

      bool out_of_bound = tc.x < 0.0 || tc.x > input_width - 1 || tc.y < 0.0 ||
                          tc.y > input_height - 1;

      for (int out_z = 0; out_z < output_channels; ++out_z) {
        float result = 0;
        if (!out_of_bound) {
          // Corners position:
          // q_11 --- q_21
          // ----     ----
          // q_12 --- q_22

          auto ReadValue = [&](int h, int w) -> float {
            return h < 0 || w < 0 || h >= input_height || w >= input_width
                       ? 0
                       : input_data_0[Offset(input_shape_with_batch, 0, h, w,
                                             out_z)];
          };

          float q_11 = ReadValue(floor(tc.y), floor(tc.x));
          float q_21 = ReadValue(floor(tc.y), floor(tc.x) + 1);
          float q_12 = ReadValue(floor(tc.y) + 1, floor(tc.x));
          float q_22 = ReadValue(floor(tc.y) + 1, floor(tc.x) + 1);

          float right_contrib = tc.x - floor(tc.x);
          float lower_contrib = tc.y - floor(tc.y);

          float upper = (1.0 - right_contrib) * q_11 + right_contrib * q_21;
          float lower = (1.0 - right_contrib) * q_12 + right_contrib * q_22;

          result = lower_contrib * lower + (1.0 - lower_contrib) * upper;
        }

        const int out_offset =
            Offset(output_shape_with_batch, 0, out_y, out_x, out_z);

        output_data[out_offset] = result;
      }
    }
  }
}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  if (TfLiteOpaqueNodeNumberOfInputs(node) != 2 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 1) {
    return kTfLiteError;
  }
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput0Tensor);
  const TfLiteOpaqueTensor* input1 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput1Tensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (input == nullptr || output == nullptr ||
      !HasValidTransformMatrix(input1)) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorNumDims(output) != 4 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorDim(input, 0) != 1 ||
      TfLiteOpaqueTensorDim(output, 0) != 1 ||
      TfLiteOpaqueTensorDim(input, 3) != TfLiteOpaqueTensorDim(output, 3) ||
      TfLiteOpaqueTensorDim(input, 1) < 0 ||
      TfLiteOpaqueTensorDim(input, 2) < 0 ||
      TfLiteOpaqueTensorDim(input, 3) < 0 ||
      TfLiteOpaqueTensorDim(output, 1) < 0 ||
      TfLiteOpaqueTensorDim(output, 2) < 0) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size) ||
      !CheckedIntFlatSize(GetOpaqueTensorShape(output), &output_flat_size)) {
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const void* init_data = nullptr;
  int init_data_size = 0;
  if (TfLiteOpaqueNodeGetCustomInitialData(node, &init_data, &init_data_size) !=
          kTfLiteOk ||
      init_data == nullptr || init_data_size <= 0 ||
      !flexbuffers::VerifyBuffer(static_cast<const uint8_t*>(init_data),
                                 static_cast<size_t>(init_data_size))) {
    TfLiteOpaqueContextReportError(
        context, "Invalid or missing custom_options FlexBuffer.");
    return kTfLiteError;
  }
  tflite::gpu::TransformTensorBilinearAttributes op_params;
  tflite::gpu::BHWC output_shape;
  auto status = tflite::gpu::ParseTransformTensorBilinearV2Attributes(
      init_data, init_data_size, &op_params, &output_shape);
  if (!status.ok()) {
    TfLiteOpaqueContextReportError(context, "%.*s",
                                   static_cast<int>(status.message().size()),
                                   status.message().data());
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* input0 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput0Tensor);
  const TfLiteOpaqueTensor* input1 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput1Tensor);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (input0 == nullptr || output == nullptr ||
      !HasValidTransformMatrix(input1) ||
      TfLiteOpaqueTensorByteSize(input1) < 8 * sizeof(float) ||
      TfLiteOpaqueTensorData(input1) == nullptr) {
    return kTfLiteError;
  }
  const tflite::RuntimeShape input0_shape = GetOpaqueTensorShape(input0);
  const tflite::RuntimeShape runtime_output_shape =
      GetOpaqueTensorShape(output);
  if (input0_shape.DimensionsCount() != 4 ||
      runtime_output_shape.DimensionsCount() != 4 ||
      input0_shape.Dims(3) != runtime_output_shape.Dims(3)) {
    return kTfLiteError;
  }
  int input0_flat_size = 0;
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(input0_shape, &input0_flat_size) ||
      !CheckedIntFlatSize(runtime_output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input0) / sizeof(float) <
          static_cast<size_t>(input0_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if ((input0_flat_size > 0 && TfLiteOpaqueTensorData(input0) == nullptr) ||
      (output_flat_size > 0 && TfLiteOpaqueTensorData(output) == nullptr)) {
    return kTfLiteError;
  }

  TransformTensorBilinearV2(
      op_params, input0_shape,
      static_cast<const float*>(TfLiteOpaqueTensorData(input0)),
      GetOpaqueTensorShape(input1),
      static_cast<const float*>(TfLiteOpaqueTensorData(input1)),
      runtime_output_shape,
      static_cast<float*>(TfLiteOpaqueTensorData(output)));
  return kTfLiteOk;
}
}  // namespace v2

}  // namespace

TfLiteRegistration* RegisterTransformTensorBilinearV1() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "TransformTensor",
                             /*version=*/1, /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, v1::Prepare);
    TfLiteOperatorSetInvokeWithData(op, v1::Eval);
    r.registration_external = op;
    return r;
  }();
  return &reg;
}

TfLiteRegistration* RegisterTransformTensorBilinearV2() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "TransformTensorBilinear",
                             /*version=*/2, /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, v2::Prepare);
    TfLiteOperatorSetInvokeWithData(op, v2::Eval);
    r.registration_external = op;
    return r;
  }();
  return &reg;
}

}  // namespace tflite_operations
}  // namespace mediapipe
