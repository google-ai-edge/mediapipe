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

#include "mediapipe/util/tflite/operations/transform_landmarks.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tflite/builtin_ops.h"       // from @litert
#include "tflite/c/c_api_opaque.h"    // from @litert
#include "tflite/c/c_api_types.h"     // from @litert
#include "tflite/c/common.h"          // from @litert
#include "tflite/delegates/gpu/common/mediapipe/transform_landmarks.h"  // from @litert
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

inline void TransformLandmarks(
    const tflite::gpu::TransformLandmarksAttributes& params,
    const tflite::RuntimeShape& input0_shape, const float* landmarks,
    const tflite::RuntimeShape& input1_shape, const float* transform_matrix,
    const tflite::RuntimeShape& output_shape, float* output_data) {
  TFLITE_CHECK_EQ(input0_shape.DimensionsCount(), 4);
  TFLITE_CHECK_EQ(output_shape.DimensionsCount(), 4);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_channels = output_shape.Dims(3);
  TFLITE_CHECK_EQ(input0_shape.Dims(3) % params.dimensions, 0);
  TFLITE_CHECK_NE(params.scale, 0);

  tflite::RuntimeShape input_shape_with_batch{/*batch=*/1, input0_shape.Dims(1),
                                              input0_shape.Dims(2),
                                              input0_shape.Dims(3)};
  tflite::RuntimeShape output_shape_with_batch{
      /*batch=*/1, output_shape.Dims(1), output_shape.Dims(2),
      output_shape.Dims(3)};

  // Read first two rows of transformation matrix
  tflite::gpu::float4 x_transform(transform_matrix[0], transform_matrix[1],
                                  transform_matrix[2],
                                  transform_matrix[3] * params.scale);
  tflite::gpu::float4 y_transform(transform_matrix[4], transform_matrix[5],
                                  transform_matrix[6],
                                  transform_matrix[7] * params.scale);

  for (int out_y = 0; out_y < output_height; ++out_y) {
    for (int out_x = 0; out_x < output_width; ++out_x) {
      for (int landmark = 0; landmark < output_channels / params.dimensions;
           ++landmark) {
        const int offset = Offset(output_shape_with_batch, 0, out_y, out_x,
                                  landmark * params.dimensions);

        if (params.dimensions == 2) {
          tflite::gpu::float4 lv(landmarks[offset], landmarks[offset + 1],
                                 static_cast<float>(0.0),
                                 static_cast<float>(1.0));
          tflite::gpu::float2 transformed(DotProduct(x_transform, lv),
                                          DotProduct(y_transform, lv));
          output_data[offset] = transformed.x;
          output_data[offset + 1] = transformed.y;
        }
        if (params.dimensions == 3) {
          tflite::gpu::float4 lv(landmarks[offset], landmarks[offset + 1],
                                 static_cast<float>(0.0),
                                 static_cast<float>(1.0));
          tflite::gpu::float3 transformed(DotProduct(x_transform, lv),
                                          DotProduct(y_transform, lv), lv.z);
          output_data[offset] = transformed.x;
          output_data[offset + 1] = transformed.y;
          output_data[offset + 2] = landmarks[offset + 2];
        }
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
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorDim(input, 0) != 1 ||
      TfLiteOpaqueTensorDim(input, 1) < 0 ||
      TfLiteOpaqueTensorDim(input, 2) < 0 ||
      TfLiteOpaqueTensorDim(input, 3) < 0) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size)) {
    return kTfLiteError;
  }

  TfLiteIntArray* output_size = TfLiteIntArrayCreate(4);
  output_size->data[0] = TfLiteOpaqueTensorDim(input, 0);
  output_size->data[1] = TfLiteOpaqueTensorDim(input, 1);
  output_size->data[2] = TfLiteOpaqueTensorDim(input, 2);
  output_size->data[3] = TfLiteOpaqueTensorDim(input, 3);

  return TfLiteOpaqueContextResizeTensor(context, output, output_size);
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
  tflite::gpu::TransformLandmarksAttributes op_params;
  tflite::gpu::BHWC output_shape;
  auto status = tflite::gpu::ParseTransformLandmarksV1Attributes(
      init_data, init_data_size, &op_params, &output_shape);
  if (!status.ok()) {
    TfLiteOpaqueContextReportError(context, "%.*s",
                                   static_cast<int>(status.message().size()),
                                   status.message().data());
    return kTfLiteError;
  }
  if (op_params.dimensions != 3 && op_params.dimensions != 2) {
    TfLiteOpaqueContextReportError(context, "Incorrect dimensions size: %d",
                                   op_params.dimensions);
    return kTfLiteError;
  }
  if (op_params.scale == 0) {
    TfLiteOpaqueContextReportError(context, "Incorrect scale value: %f",
                                   op_params.scale);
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
      input0_shape != runtime_output_shape ||
      input0_shape.Dims(3) % op_params.dimensions != 0) {
    return kTfLiteError;
  }
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(runtime_output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input0) / sizeof(float) <
          static_cast<size_t>(output_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if (output_flat_size > 0 && (TfLiteOpaqueTensorData(input0) == nullptr ||
                               TfLiteOpaqueTensorData(output) == nullptr)) {
    return kTfLiteError;
  }

  TransformLandmarks(op_params, input0_shape,
                     static_cast<const float*>(TfLiteOpaqueTensorData(input0)),
                     GetOpaqueTensorShape(input1),
                     static_cast<const float*>(TfLiteOpaqueTensorData(input1)),
                     runtime_output_shape,
                     static_cast<float*>(TfLiteOpaqueTensorData(output)));
  return kTfLiteOk;
}

}  // namespace v1

namespace v2 {

inline void TransformLandmarksV2(
    const tflite::gpu::TransformLandmarksAttributes& params,
    const tflite::RuntimeShape& input0_shape, const float* landmarks,
    const float* transform_matrix,  // transformation matrix
    const tflite::RuntimeShape& output_shape, float* output_data) {
  TFLITE_CHECK_EQ(input0_shape.DimensionsCount(), 3);
  TFLITE_CHECK_EQ(output_shape.DimensionsCount(), 3);
  const int output_width = output_shape.Dims(1);
  TFLITE_CHECK_EQ(input0_shape.Dims(2) % params.dimensions, 0);

  tflite::RuntimeShape input_shape_with_batch{/*batch=*/1, input0_shape.Dims(0),
                                              input0_shape.Dims(1),
                                              input0_shape.Dims(2)};
  tflite::RuntimeShape output_shape_with_batch{
      /*batch=*/1, output_shape.Dims(0), output_shape.Dims(1),
      output_shape.Dims(2)};

  // Read first two rows of transformation matrix
  tflite::gpu::float4 x_transform(transform_matrix[0], transform_matrix[1],
                                  transform_matrix[2], transform_matrix[3]);
  tflite::gpu::float4 y_transform(transform_matrix[4], transform_matrix[5],
                                  transform_matrix[6], transform_matrix[7]);

  for (int landmark = 0; landmark < output_width; ++landmark) {
    const int offset = Offset(input_shape_with_batch, 0, 0, landmark, 0);

    if (params.dimensions == 2) {
      tflite::gpu::float4 lv(landmarks[offset], landmarks[offset + 1],
                             static_cast<float>(0.0), static_cast<float>(1.0));
      tflite::gpu::float2 transformed(DotProduct(x_transform, lv),
                                      DotProduct(y_transform, lv));
      output_data[offset] = transformed.x;
      output_data[offset + 1] = transformed.y;
    }
    if (params.dimensions == 3) {
      tflite::gpu::float4 lv(landmarks[offset], landmarks[offset + 1],
                             static_cast<float>(0.0), static_cast<float>(1.0));
      tflite::gpu::float3 transformed(DotProduct(x_transform, lv),
                                      DotProduct(y_transform, lv), lv.z);
      output_data[offset] = transformed.x;
      output_data[offset + 1] = transformed.y;
      output_data[offset + 2] = landmarks[offset + 2];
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

  if (TfLiteOpaqueTensorNumDims(input) != 3 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorDim(input, 0) != 1 ||
      TfLiteOpaqueTensorDim(input, 1) < 0 ||
      TfLiteOpaqueTensorDim(input, 2) < 0) {
    return kTfLiteError;
  }
  int input_flat_size = 0;
  if (!CheckedIntFlatSize(GetOpaqueTensorShape(input), &input_flat_size)) {
    return kTfLiteError;
  }

  TfLiteIntArray* output_size = TfLiteIntArrayCreate(3);
  output_size->data[0] = TfLiteOpaqueTensorDim(input, 0);
  output_size->data[1] = TfLiteOpaqueTensorDim(input, 1);
  output_size->data[2] = TfLiteOpaqueTensorDim(input, 2);

  return TfLiteOpaqueContextResizeTensor(context, output, output_size);
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  tflite::gpu::TransformLandmarksAttributes op_params;

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  if (output == nullptr || TfLiteOpaqueTensorNumDims(output) != 3) {
    return kTfLiteError;
  }
  tflite::RuntimeShape runtime_output_shape = GetOpaqueTensorShape(output);
  tflite::gpu::BHWC output_shape(1, runtime_output_shape.Dims(0),
                                 runtime_output_shape.Dims(1),
                                 runtime_output_shape.Dims(2));
  auto status = tflite::gpu::ParseTransformLandmarksV2Attributes(
      /*data=*/nullptr, /*data_size=*/0, &op_params, &output_shape);
  if (!status.ok()) {
    TfLiteOpaqueContextReportError(context, "%.*s",
                                   static_cast<int>(status.message().size()),
                                   status.message().data());
    return kTfLiteError;
  }
  if (op_params.dimensions != 3 && op_params.dimensions != 2) {
    TfLiteOpaqueContextReportError(context, "Incorrect dimensions size: %d",
                                   op_params.dimensions);
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* input0 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput0Tensor);
  const TfLiteOpaqueTensor* input1 =
      TfLiteOpaqueNodeGetInput(context, node, kDataInput1Tensor);
  if (input0 == nullptr || !HasValidTransformMatrix(input1) ||
      TfLiteOpaqueTensorByteSize(input1) < 8 * sizeof(float) ||
      TfLiteOpaqueTensorData(input1) == nullptr) {
    return kTfLiteError;
  }
  const tflite::RuntimeShape input0_shape = GetOpaqueTensorShape(input0);
  if (input0_shape.DimensionsCount() != 3 ||
      input0_shape != runtime_output_shape ||
      input0_shape.Dims(2) % op_params.dimensions != 0) {
    return kTfLiteError;
  }
  int output_flat_size = 0;
  if (!CheckedIntFlatSize(runtime_output_shape, &output_flat_size) ||
      TfLiteOpaqueTensorByteSize(input0) / sizeof(float) <
          static_cast<size_t>(output_flat_size) ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_flat_size)) {
    return kTfLiteError;
  }
  if (output_flat_size > 0 && (TfLiteOpaqueTensorData(input0) == nullptr ||
                               TfLiteOpaqueTensorData(output) == nullptr)) {
    return kTfLiteError;
  }

  TransformLandmarksV2(
      op_params, input0_shape,
      static_cast<const float*>(TfLiteOpaqueTensorData(input0)),
      static_cast<const float*>(TfLiteOpaqueTensorData(input1)),
      runtime_output_shape,
      static_cast<float*>(TfLiteOpaqueTensorData(output)));
  return kTfLiteOk;
}

}  // namespace v2

}  // namespace

TfLiteRegistration* RegisterTransformLandmarksV1() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "TransformLandmarks",
                             /*version=*/1, /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, v1::Prepare);
    TfLiteOperatorSetInvokeWithData(op, v1::Eval);
    r.registration_external = op;
    return r;
  }();
  return &reg;
}

TfLiteRegistration* RegisterTransformLandmarksV2() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "TransformLandmarks",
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
