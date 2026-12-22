/* Copyright 2023 The MediaPipe Authors.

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

#include "mediapipe/tasks/cc/vision/custom_ops/fused_batch_norm.h"

#include <stddef.h>

#include <cstdint>
#include <limits>

#include "Eigen/Core"                      // from @eigen
#include "tflite/builtin_ops.h"            // from @litert
#include "tflite/c/c_api_opaque.h"         // from @litert
#include "tflite/c/c_api_types.h"          // from @litert
#include "tflite/c/common.h"               // from @litert
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen

namespace mediapipe::tflite_operations {
namespace vision::batch_norm {
namespace {

constexpr int kInputIndex = 0;
constexpr int kInputScaleIndex = 1;
constexpr int kInputOffsetIndex = 2;
constexpr int kInputEstimatedMeanIndex = 3;
constexpr int kInputEstimatedVarIndex = 4;

constexpr int kOutputIndex = 0;
constexpr int kOutputBatchMeanIndex = 1;
constexpr int kOutputBatchVarIndex = 2;
constexpr int kOutputSavedMeanIndex = 3;
constexpr int kOutputSavedVarIndex = 4;

template <typename T, int NDIMS = 1, typename IndexType = Eigen::DenseIndex>
struct TTypes {
  // Rank-<NDIMS> tensor of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, NDIMS, Eigen::RowMajor, IndexType>>
      Tensor;
  typedef Eigen::TensorMap<
      Eigen::Tensor<const T, NDIMS, Eigen::RowMajor, IndexType>>
      ConstTensor;

  // Rank-1 tensor (vector) of scalar type T.
  typedef Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, IndexType>> Vec;
  typedef Eigen::TensorMap<
      Eigen::Tensor<const T, 1, Eigen::RowMajor, IndexType>>
      ConstVec;
};

template <typename T, typename U>
void FusedBarchNorm(const TfLiteOpaqueTensor* x_input,
                    const TfLiteOpaqueTensor* scale_input,
                    const TfLiteOpaqueTensor* offset_input,
                    const TfLiteOpaqueTensor* running_mean_input,
                    const TfLiteOpaqueTensor* running_variance_input,
                    TfLiteOpaqueTensor* y_output,
                    TfLiteOpaqueTensor* running_mean_output,
                    TfLiteOpaqueTensor* running_var_output,
                    TfLiteOpaqueTensor* saved_batch_mean_output,
                    TfLiteOpaqueTensor* saved_batch_var_output,
                    U exponential_avg_factor, U epsilon) {
  const int batches = TfLiteOpaqueTensorDim(x_input, 0);
  const int height = TfLiteOpaqueTensorDim(x_input, 1);
  const int width = TfLiteOpaqueTensorDim(x_input, 2);
  const int depth = TfLiteOpaqueTensorDim(x_input, 3);

  Eigen::array<Eigen::DenseIndex, 4> x_dims = {batches, height, width, depth};
  Eigen::array<Eigen::DenseIndex, 1> depth_dims = {depth};

  const int rest_size = batches * height * width;

  typename TTypes<T, 4>::ConstTensor x(
      static_cast<const T*>(TfLiteOpaqueTensorData(x_input)), x_dims);
  typename TTypes<U>::ConstVec scale(
      static_cast<const U*>(TfLiteOpaqueTensorData(scale_input)), depth_dims);
  typename TTypes<U>::ConstVec offset(
      static_cast<const U*>(TfLiteOpaqueTensorData(offset_input)), depth_dims);
  typename TTypes<U>::ConstVec old_mean(
      static_cast<const U*>(TfLiteOpaqueTensorData(running_mean_input)),
      depth_dims);
  typename TTypes<U>::ConstVec old_variance(
      static_cast<const U*>(TfLiteOpaqueTensorData(running_variance_input)),
      depth_dims);
  typename TTypes<T, 4>::Tensor y(
      static_cast<T*>(TfLiteOpaqueTensorData(y_output)), x_dims);
  typename TTypes<U>::Vec new_mean(
      static_cast<U*>(TfLiteOpaqueTensorData(running_mean_output)), depth_dims);
  typename TTypes<U>::Vec new_variance(
      static_cast<U*>(TfLiteOpaqueTensorData(running_var_output)), depth_dims);
  typename TTypes<U>::Vec saved_batch_mean(
      static_cast<U*>(TfLiteOpaqueTensorData(saved_batch_mean_output)),
      depth_dims);
  typename TTypes<U>::Vec saved_batch_var(
      static_cast<U*>(TfLiteOpaqueTensorData(saved_batch_var_output)),
      depth_dims);

  Eigen::DSizes<Eigen::Index, 2> rest_by_depth(rest_size, depth);
  Eigen::DSizes<Eigen::Index, 4> tensor_shape(batches, height, width, depth);

  Eigen::IndexList<Eigen::type2index<1>, Eigen::Index> one_by_depth;
  one_by_depth.set(1, depth);
  Eigen::IndexList<Eigen::type2index<0>> reduce_dims;
  Eigen::IndexList<Eigen::Index, Eigen::type2index<1>> bcast_spec;
  bcast_spec.set(0, rest_size);

  auto x_rest_by_depth = x.reshape(rest_by_depth).template cast<U>();
  const int rest_size_minus_one = (rest_size > 1) ? (rest_size - 1) : 1;
  U rest_size_inv = static_cast<U>(1.0f / static_cast<U>(rest_size));
  // This adjustment is for Bessel's correction
  U rest_size_adjust =
      static_cast<U>(rest_size) / static_cast<U>(rest_size_minus_one);

  Eigen::Tensor<U, 1, Eigen::RowMajor> batch_mean(depth);
  Eigen::Tensor<U, 1, Eigen::RowMajor> batch_variance(depth);

  batch_mean = (x_rest_by_depth.sum(reduce_dims) * rest_size_inv);
  auto x_centered =
      x_rest_by_depth - batch_mean.reshape(one_by_depth).broadcast(bcast_spec);

  batch_variance = x_centered.square().sum(reduce_dims) * rest_size_inv;
  auto scaling_factor = ((batch_variance + epsilon).rsqrt() * scale)
                            .eval()
                            .reshape(one_by_depth)
                            .broadcast(bcast_spec);
  auto x_scaled = x_centered * scaling_factor;
  auto x_shifted =
      (x_scaled + offset.reshape(one_by_depth).broadcast(bcast_spec))
          .template cast<T>();

  y.reshape(rest_by_depth) = x_shifted;
  if (exponential_avg_factor == U(1.0)) {
    saved_batch_var = batch_variance;
    saved_batch_mean = batch_mean;
    new_variance = batch_variance * rest_size_adjust;
    new_mean = batch_mean;
  } else {
    U one_minus_factor = U(1) - exponential_avg_factor;
    saved_batch_var = batch_variance;
    saved_batch_mean = batch_mean;
    new_variance = one_minus_factor * old_variance +
                   (exponential_avg_factor * rest_size_adjust) * batch_variance;
    new_mean =
        one_minus_factor * old_mean + exponential_avg_factor * batch_mean;
  }
}

}  // namespace

// Initializes FusedBatchNorm object from serialized parameters.
void* Initialize(void* /*user_data*/, TfLiteOpaqueContext* /*context*/,
                 const char* /*buffer*/, size_t /*length*/) {
  return nullptr;
}

void Free(void* /*user_data*/, TfLiteOpaqueContext* /*context*/,
          void* /*buffer*/) {}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  if (TfLiteOpaqueNodeNumberOfInputs(node) != 5 ||
      TfLiteOpaqueNodeNumberOfOutputs(node) != 6) {
    return kTfLiteError;
  }

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputIndex);
  TfLiteOpaqueTensor* batch_mean =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputBatchMeanIndex);
  TfLiteOpaqueTensor* batch_var =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputBatchVarIndex);
  TfLiteOpaqueTensor* saved_mean =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSavedMeanIndex);
  TfLiteOpaqueTensor* saved_var =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSavedVarIndex);
  TfLiteOpaqueTensor* dummy_reserve_space =
      TfLiteOpaqueNodeGetOutput(context, node, 5);
  if (output == nullptr || batch_mean == nullptr || batch_var == nullptr ||
      saved_mean == nullptr || saved_var == nullptr ||
      dummy_reserve_space == nullptr) {
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kInputIndex);
  const TfLiteOpaqueTensor* scale =
      TfLiteOpaqueNodeGetInput(context, node, kInputScaleIndex);
  const TfLiteOpaqueTensor* offset =
      TfLiteOpaqueNodeGetInput(context, node, kInputOffsetIndex);
  const TfLiteOpaqueTensor* estimated_mean =
      TfLiteOpaqueNodeGetInput(context, node, kInputEstimatedMeanIndex);
  const TfLiteOpaqueTensor* estimated_var =
      TfLiteOpaqueNodeGetInput(context, node, kInputEstimatedVarIndex);
  if (input == nullptr || scale == nullptr || offset == nullptr ||
      estimated_mean == nullptr || estimated_var == nullptr) {
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorNumDims(scale) != 1 ||
      TfLiteOpaqueTensorNumDims(offset) != 1 ||
      TfLiteOpaqueTensorNumDims(estimated_mean) != 1 ||
      TfLiteOpaqueTensorNumDims(estimated_var) != 1 ||
      TfLiteOpaqueTensorType(input) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(output) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(scale) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(offset) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(estimated_mean) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(estimated_var) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(batch_mean) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(batch_var) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(saved_mean) != kTfLiteFloat32 ||
      TfLiteOpaqueTensorType(saved_var) != kTfLiteFloat32) {
    return kTfLiteError;
  }

  int batches = TfLiteOpaqueTensorDim(input, 0);
  int height = TfLiteOpaqueTensorDim(input, 1);
  int width = TfLiteOpaqueTensorDim(input, 2);
  int depth = TfLiteOpaqueTensorDim(input, 3);
  if (batches <= 0 || height <= 0 || width <= 0 || depth <= 0 ||
      TfLiteOpaqueTensorDim(scale, 0) != depth ||
      TfLiteOpaqueTensorDim(offset, 0) != depth ||
      TfLiteOpaqueTensorDim(estimated_mean, 0) != depth ||
      TfLiteOpaqueTensorDim(estimated_var, 0) != depth ||
      static_cast<int64_t>(batches) * height >
          std::numeric_limits<int>::max() / width ||
      static_cast<int64_t>(batches) * height * width >
          std::numeric_limits<int>::max() / depth) {
    return kTfLiteError;
  }
  TfLiteIntArray* output_size = TfLiteIntArrayCreate(4);
  output_size->data[0] = batches;
  output_size->data[1] = height;
  output_size->data[2] = width;
  output_size->data[3] = depth;
  if (TfLiteOpaqueContextResizeTensor(context, output, output_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  TfLiteIntArray* batch_mean_size = TfLiteIntArrayCreate(1);
  batch_mean_size->data[0] = depth;
  if (TfLiteOpaqueContextResizeTensor(context, batch_mean, batch_mean_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  TfLiteIntArray* batch_var_size = TfLiteIntArrayCreate(1);
  batch_var_size->data[0] = depth;
  if (TfLiteOpaqueContextResizeTensor(context, batch_var, batch_var_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  TfLiteIntArray* saved_mean_size = TfLiteIntArrayCreate(1);
  saved_mean_size->data[0] = depth;
  if (TfLiteOpaqueContextResizeTensor(context, saved_mean, saved_mean_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  TfLiteIntArray* saved_var_size = TfLiteIntArrayCreate(1);
  saved_var_size->data[0] = depth;
  if (TfLiteOpaqueContextResizeTensor(context, saved_var, saved_var_size) !=
      kTfLiteOk) {
    return kTfLiteError;
  }
  TfLiteIntArray* dummy_reserve_size = TfLiteIntArrayCreate(1);
  dummy_reserve_size->data[0] = 1;
  if (TfLiteOpaqueContextResizeTensor(context, dummy_reserve_space,
                                      dummy_reserve_size) != kTfLiteOk) {
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kInputIndex);
  const TfLiteOpaqueTensor* scale =
      TfLiteOpaqueNodeGetInput(context, node, kInputScaleIndex);
  const TfLiteOpaqueTensor* offset =
      TfLiteOpaqueNodeGetInput(context, node, kInputOffsetIndex);
  const TfLiteOpaqueTensor* estimated_mean =
      TfLiteOpaqueNodeGetInput(context, node, kInputEstimatedMeanIndex);
  const TfLiteOpaqueTensor* estimated_var =
      TfLiteOpaqueNodeGetInput(context, node, kInputEstimatedVarIndex);
  if (input == nullptr || scale == nullptr || offset == nullptr ||
      estimated_mean == nullptr || estimated_var == nullptr) {
    return kTfLiteError;
  }

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputIndex);
  TfLiteOpaqueTensor* batch_mean =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputBatchMeanIndex);
  TfLiteOpaqueTensor* batch_var =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputBatchVarIndex);
  TfLiteOpaqueTensor* saved_mean =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSavedMeanIndex);
  TfLiteOpaqueTensor* saved_var =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSavedVarIndex);
  if (output == nullptr || batch_mean == nullptr || batch_var == nullptr ||
      saved_mean == nullptr || saved_var == nullptr ||
      TfLiteOpaqueTensorNumDims(input) != 4 ||
      TfLiteOpaqueTensorNumDims(output) != 4 ||
      TfLiteOpaqueTensorNumDims(scale) != 1 ||
      TfLiteOpaqueTensorNumDims(offset) != 1 ||
      TfLiteOpaqueTensorNumDims(estimated_mean) != 1 ||
      TfLiteOpaqueTensorNumDims(estimated_var) != 1 ||
      TfLiteOpaqueTensorNumDims(batch_mean) != 1 ||
      TfLiteOpaqueTensorNumDims(batch_var) != 1 ||
      TfLiteOpaqueTensorNumDims(saved_mean) != 1 ||
      TfLiteOpaqueTensorNumDims(saved_var) != 1) {
    return kTfLiteError;
  }

  const int batches = TfLiteOpaqueTensorDim(input, 0);
  const int height = TfLiteOpaqueTensorDim(input, 1);
  const int width = TfLiteOpaqueTensorDim(input, 2);
  const int depth = TfLiteOpaqueTensorDim(input, 3);
  if (batches <= 0 || height <= 0 || width <= 0 || depth <= 0 ||
      TfLiteOpaqueTensorDim(output, 0) != batches ||
      TfLiteOpaqueTensorDim(output, 1) != height ||
      TfLiteOpaqueTensorDim(output, 2) != width ||
      TfLiteOpaqueTensorDim(output, 3) != depth ||
      TfLiteOpaqueTensorDim(scale, 0) != depth ||
      TfLiteOpaqueTensorDim(offset, 0) != depth ||
      TfLiteOpaqueTensorDim(estimated_mean, 0) != depth ||
      TfLiteOpaqueTensorDim(estimated_var, 0) != depth ||
      TfLiteOpaqueTensorDim(batch_mean, 0) != depth ||
      TfLiteOpaqueTensorDim(batch_var, 0) != depth ||
      TfLiteOpaqueTensorDim(saved_mean, 0) != depth ||
      TfLiteOpaqueTensorDim(saved_var, 0) != depth ||
      static_cast<int64_t>(batches) * height >
          std::numeric_limits<int>::max() / width ||
      static_cast<int64_t>(batches) * height * width >
          std::numeric_limits<int>::max() / depth) {
    return kTfLiteError;
  }

  const size_t x_elements =
      static_cast<size_t>(batches) * height * width * depth;
  const size_t depth_elements = static_cast<size_t>(depth);
  if (TfLiteOpaqueTensorData(input) == nullptr ||
      TfLiteOpaqueTensorData(scale) == nullptr ||
      TfLiteOpaqueTensorData(offset) == nullptr ||
      TfLiteOpaqueTensorData(estimated_mean) == nullptr ||
      TfLiteOpaqueTensorData(estimated_var) == nullptr ||
      TfLiteOpaqueTensorData(output) == nullptr ||
      TfLiteOpaqueTensorData(batch_mean) == nullptr ||
      TfLiteOpaqueTensorData(batch_var) == nullptr ||
      TfLiteOpaqueTensorData(saved_mean) == nullptr ||
      TfLiteOpaqueTensorData(saved_var) == nullptr ||
      TfLiteOpaqueTensorByteSize(input) / sizeof(float) < x_elements ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) < x_elements ||
      TfLiteOpaqueTensorByteSize(scale) / sizeof(float) < depth_elements ||
      TfLiteOpaqueTensorByteSize(offset) / sizeof(float) < depth_elements ||
      TfLiteOpaqueTensorByteSize(estimated_mean) / sizeof(float) <
          depth_elements ||
      TfLiteOpaqueTensorByteSize(estimated_var) / sizeof(float) <
          depth_elements ||
      TfLiteOpaqueTensorByteSize(batch_mean) / sizeof(float) < depth_elements ||
      TfLiteOpaqueTensorByteSize(batch_var) / sizeof(float) < depth_elements ||
      TfLiteOpaqueTensorByteSize(saved_mean) / sizeof(float) < depth_elements ||
      TfLiteOpaqueTensorByteSize(saved_var) / sizeof(float) < depth_elements) {
    return kTfLiteError;
  }

  FusedBarchNorm<float, float>(
      input, scale, offset, estimated_mean, estimated_var, output, batch_mean,
      batch_var, saved_mean, saved_var, /*exponential_avg_factor=*/0.001f,
      /*epsilon=*/0.001f);

  return kTfLiteOk;
}
}  // namespace vision::batch_norm

TfLiteRegistration* Register_FusedBatchNorm() {
  static TfLiteRegistration r = []() {
    TfLiteRegistration reg = {};
    TfLiteOperator* op = TfLiteOperatorCreate(kTfLiteBuiltinCustom,
                                              "FusedBatchNormV3", /*version=*/1,
                                              /*user_data=*/nullptr);
    TfLiteOperatorSetInitWithData(op, vision::batch_norm::Initialize);
    TfLiteOperatorSetFreeWithData(op, vision::batch_norm::Free);
    TfLiteOperatorSetPrepareWithData(op, vision::batch_norm::Prepare);
    TfLiteOperatorSetInvokeWithData(op, vision::batch_norm::Eval);
    reg.registration_external = op;
    return reg;
  }();
  return &r;
}

}  // namespace mediapipe::tflite_operations
