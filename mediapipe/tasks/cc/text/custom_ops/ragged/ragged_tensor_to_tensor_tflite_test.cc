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

#include "mediapipe/tasks/cc/text/custom_ops/ragged/ragged_tensor_to_tensor_tflite.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "mediapipe/framework/port/gmock.h"
#include "mediapipe/framework/port/gtest.h"
#include "tflite/c/common.h"                 // from @litert
#include "tflite/interpreter.h"              // from @litert
#include "tflite/kernels/test_util.h"        // from @litert
#include "tflite/schema/schema_generated.h"  // from @litert

namespace mediapipe::tflite_operations {
namespace {

using ::tflite::TensorType;
using ::tflite::TensorType_FLOAT32;
using ::tflite::TensorType_INT32;
using ::tflite::TensorType_INT64;

class RaggedTensorToTensorOpModel : public tflite::SingleOpModel {
 public:
  RaggedTensorToTensorOpModel(int output_shape_dims,
                              std::initializer_list<int> values_shape,
                              std::initializer_list<std::initializer_list<int>>
                                  partition_tensors_shapes,
                              std::vector<std::string> partition_types,
                              TensorType value_type = TensorType_FLOAT32,
                              TensorType index_type = TensorType_INT32,
                              TensorType partition_type = TensorType_INT32) {
    // A structure to collect shapes for the input.
    std::vector<std::vector<int>> shapes;
    input_shape_ = AddInput(index_type);
    shapes.push_back({output_shape_dims});
    input_values_ = AddInput(value_type);
    shapes.emplace_back(values_shape);
    input_default_values_ = AddInput(value_type);
    shapes.push_back({1});
    for (const auto& p : partition_tensors_shapes) {
      partition_tensors_.push_back(AddInput(partition_type));
      shapes.emplace_back(p);
    }
    output_ = AddOutput(value_type);

    flexbuffers::Builder fbb;
    size_t start = fbb.StartMap();
    {
      size_t start = fbb.StartVector("row_partition_types");
      for (const auto& s : partition_types) {
        fbb.String(s);
      }
      fbb.EndVector(start, /*typed=*/true, /*fixed=*/false);
    }
    fbb.Int("num_row_partition_tensors", partition_types.size());
    fbb.EndMap(start);
    fbb.Finish();
    SetCustomOp("RaggedTensorToTensor", fbb.GetBuffer(),
                tflite_operations::Register_RAGGED_TENSOR_TO_TENSOR);
    BuildInterpreter(shapes);
  }

  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

  std::vector<float> GetOutputFloat() { return ExtractVector<float>(output_); }
  std::vector<int32_t> GetOutputInt() {
    return ExtractVector<int32_t>(output_);
  }

  template <typename PartitionT = int>
  TfLiteStatus InvokeFloatWithStatus(
      const std::vector<int>& shape, const std::vector<float>& values,
      float default_value,
      const std::vector<std::vector<PartitionT>>& partition_values) {
    if (!shape.empty()) {
      PopulateTensor(input_shape_, shape);
    }
    if (!values.empty()) {
      PopulateTensor(input_values_, values);
    }
    PopulateTensor(input_default_values_, {default_value});
    for (int i = 0; i < partition_values.size(); ++i) {
      PopulateTensor(partition_tensors_[i], partition_values[i]);
    }
    return SingleOpModel::Invoke();
  }

  void InvokeFloat(const std::vector<int>& shape,
                   const std::vector<float>& values, float default_value,
                   const std::vector<std::vector<int>>& partition_values) {
    EXPECT_EQ(
        InvokeFloatWithStatus(shape, values, default_value, partition_values),
        kTfLiteOk);
  }
  void InvokeInt(const std::vector<int>& shape,
                 const std::vector<int32_t>& values, int32_t default_value,
                 const std::vector<std::vector<int>>& partition_values) {
    PopulateTensor(input_shape_, shape);
    PopulateTensor(input_values_, values);
    PopulateTensor(input_default_values_, {default_value});
    for (int i = 0; i < partition_values.size(); ++i) {
      PopulateTensor(partition_tensors_[i], partition_values[i]);
    }
    SingleOpModel::Invoke();
  }

 private:
  int input_shape_;
  int input_values_;
  int input_default_values_;
  std::vector<int> partition_tensors_;
  int output_;
};

TEST(RaggedTensorToTensorTest, RaggedTensorToTensor) {
  // indices = [2, 1, 0, 3]
  // params = [[.1, .2, .3], [], [.4, .5, .6, .7], [.8, .9]]
  // params.shape = [4, None]
  RaggedTensorToTensorOpModel model(
      2,           // output_shape_dims
      {9},         // values_shape
      {{1}, {9}},  // partition_tensors_shapes
      std::vector<std::string>({"FIRST_DIM_SIZE", "VALUE_ROWIDS"}));
  model.InvokeFloat({4, 4},                                // shape
                    {.1, .2, .3, .4, .5, .6, .7, .8, .9},  // values
                    1.5,                                   // default_value
                    std::vector<std::vector<int>>(
                        {std::vector<int>({4}),
                         std::vector<int>({0, 0, 0, 2, 2, 2, 2, 3, 3})}));
  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({4, 4}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({.1, .2, .3, 1.5, 1.5, 1.5, 1.5, 1.5,
                                         .4, .5, .6, .7, .8, .9, 1.5, 1.5}));
}

TEST(RaggedTensorToTensorTest, RaggedTensorToTensorRowSplits) {
  // indices = [2, 1, 0, 3]
  // params = [[.1, .2, .3], [], [.4, .5, .6, .7], [.8, .9]]
  RaggedTensorToTensorOpModel model(2,      // output_shape_dims
                                    {9},    // values_shape
                                    {{5}},  // partition_tensors_shapes
                                    std::vector<std::string>({"ROW_SPLITS"}));
  model.InvokeFloat(
      {4, 4},                                // shape
      {.1, .2, .3, .4, .5, .6, .7, .8, .9},  // values
      1.5,                                   // default_value
      std::vector<std::vector<int>>({std::vector<int>({0, 3, 3, 7, 9})}));
  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({4, 4}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({.1, .2, .3, 1.5, 1.5, 1.5, 1.5, 1.5,
                                         .4, .5, .6, .7, .8, .9, 1.5, 1.5}));
}

TEST(RaggedTensorToTensorTest, RaggedTensorToTensor_3DParams) {
  // params = [
  //           [[]],
  //           [[.1, .2], [.3]],
  //           [],
  //           [[.4, .5], [.6, .7, .8]],
  //           [[.9]]
  //          ]
  RaggedTensorToTensorOpModel model(
      3,                // output_shape_dims
      {9},              // values_shape
      {{1}, {6}, {9}},  // partition_tensors_shapes
      std::vector<std::string>(
          {"FIRST_DIM_SIZE", "VALUE_ROWIDS", "VALUE_ROWIDS"}));
  model.InvokeFloat(
      {5, 2, 3},                             // shape
      {.1, .2, .3, .4, .5, .6, .7, .8, .9},  // values
      1.5,                                   // default_value
      std::vector<std::vector<int>>(
          {std::vector<int>({5}), std::vector<int>({0, 1, 1, 3, 3, 4}),
           std::vector<int>({1, 1, 2, 3, 3, 4, 4, 4, 5})}));

  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({5, 2, 3}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({1.5, 1.5, 1.5, 1.5, 1.5, 1.5, .1,  .2,
                                         1.5, .3,  1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
                                         1.5, 1.5, .4,  .5,  1.5, .6,  .7,  .8,
                                         .9,  1.5, 1.5, 1.5, 1.5, 1.5}));
}

TEST(RaggedTensorToTensorOpTest, RaggedTensorToTensor_3DParamsRowSplits) {
  // params = [
  //           [[]],
  //           [[.1, .2], [.3]],
  //           [],
  //           [[.4, .5], [.6, .7, .8]],
  //           [[.9]]
  //          ]
  RaggedTensorToTensorOpModel model(
      3,           // output_shape_dims
      {9},         // values_shape
      {{6}, {7}},  // partition_tensors_shapes
      std::vector<std::string>({"ROW_SPLITS", "ROW_SPLITS"}));
  model.InvokeFloat(
      {5, 2, 3},                             // shape
      {.1, .2, .3, .4, .5, .6, .7, .8, .9},  // values
      1.5,                                   // default_value
      std::vector<std::vector<int>>({std::vector<int>({0, 1, 3, 3, 5, 6}),
                                     std::vector<int>({0, 0, 2, 3, 5, 8, 9})}));
  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({5, 2, 3}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({1.5, 1.5, 1.5, 1.5, 1.5, 1.5, .1,  .2,
                                         1.5, .3,  1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
                                         1.5, 1.5, .4,  .5,  1.5, .6,  .7,  .8,
                                         .9,  1.5, 1.5, 1.5, 1.5, 1.5}));
}

TEST(RaggedTensorToTensorTest, RaggedTensorToTensor_3DParamsRowSplits2) {
  // params = [
  //           [[0, 1, 2], []],
  //           [],
  //           [[3]]
  //          ]

  RaggedTensorToTensorOpModel model(
      3,           // output_shape_dims
      {4},         // values_shape
      {{4}, {4}},  // partition_tensors_shapes
      std::vector<std::string>({"ROW_SPLITS", "ROW_SPLITS"}), TensorType_INT32);
  model.InvokeInt(
      {3, 2, 3},     // shape
      {0, 1, 2, 3},  // values
      5,             // default_value
      std::vector<std::vector<int>>(
          {std::vector<int>({0, 2, 2, 3}), std::vector<int>({0, 3, 3, 4})}));

  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({3, 2, 3}));

  EXPECT_THAT(model.GetOutputInt(),
              testing::ElementsAreArray(
                  {0, 1, 2, 5, 5, 5, 5, 5, 5, 5, 5, 5, 3, 5, 5, 5, 5, 5}));
}

TEST(RaggedTensorToTensorTest, RaggedTensorToTensorContractExpanded) {
  // params = [[.1, .2, .3], [], [.4, .5, .6, .7], [.8, .9]]
  RaggedTensorToTensorOpModel model(
      2,           // output_shape_dims
      {9},         // values_shape
      {{1}, {9}},  // partition_tensors_shapes
      std::vector<std::string>({"FIRST_DIM_SIZE", "VALUE_ROWIDS"}));
  model.InvokeFloat({3, 5},                                // shape
                    {.1, .2, .3, .4, .5, .6, .7, .8, .9},  // values
                    1.5,                                   // default_value
                    std::vector<std::vector<int>>(
                        {std::vector<int>({4}),
                         std::vector<int>({0, 0, 0, 2, 2, 2, 2, 3, 3})}));
  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({3, 5}));

  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({.1, .2, .3, 1.5, 1.5,     //
                                         1.5, 1.5, 1.5, 1.5, 1.5,  //
                                         .4, .5, .6, .7, 1.5}));
}

// Adds a dense dimension.
TEST(RaggedTensorToTensorTest, RaggedTensorToTensorContractExpandedDense) {
  // params = [[.1, .2, .3], [], [.4, .5, .6, .7], [.8, .9]]
  RaggedTensorToTensorOpModel model(
      3,           // output_shape_dims
      {9, 2},      // values_shape
      {{1}, {9}},  // partition_tensors_shapes
      std::vector<std::string>({"FIRST_DIM_SIZE", "VALUE_ROWIDS"}));

  model.InvokeFloat({3, 5, 2},  // shape
                    {.1, 1.1, .2, 1.2, .3, 1.3, .4, 1.4, .5, 1.5, .6, 1.6, .7,
                     1.7, .8, 1.8, .9, 1.9},  // values
                    1.5,                      // default_value
                    std::vector<std::vector<int>>(
                        {std::vector<int>({4}),
                         std::vector<int>({0, 0, 0, 2, 2, 2, 2, 3, 3})}));

  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({3, 5, 2}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray(
                  {.1,  1.1, .2,  1.2, .3,  1.3, 1.5, 1.5, 1.5, 1.5,  //
                   1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,  //
                   .4,  1.4, .5,  1.5, .6,  1.6, .7,  1.7, 1.5, 1.5}));
}

TEST(RaggedTensorToTensorTest, RejectsOutOfBoundsValueRowIds) {
  // Out-of-bounds positive value_rowid (>= first_dim_size = 2).
  {
    RaggedTensorToTensorOpModel model(2, {3}, {{1}, {3}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f, 3.0f}, 0.0f,
                                          {{2}, {0, 4, 1}}),
              kTfLiteError);
  }
  // Exact upper boundary value_rowid == parent_size (2 == 2).
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{2}, {0, 2}}),
        kTfLiteError);
  }
  // Valid boundary value_rowid == parent_size - 1 (1 < 2) succeeds.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 9.0f, {{2}, {0, 1}}),
        kTfLiteOk);
    EXPECT_THAT(model.GetOutputFloat(),
                testing::ElementsAreArray({1.0f, 9.0f, 2.0f, 9.0f}));
  }
  // Negative value_rowid (< 0).
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{2}, {-1, 0}}),
        kTfLiteError);
  }
  // Non-monotonic value_rowids (would corrupt dst_end and write OOB).
  {
    RaggedTensorToTensorOpModel model(2, {3}, {{1}, {3}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f, 3.0f}, 0.0f,
                                          {{2}, {1, 0, 0}}),
              kTfLiteError);
  }
  // int64 value_rowid > INT_MAX (would truncate to 0 if cast to int32).
  {
    RaggedTensorToTensorOpModel model(
        2, {1}, {{1}, {1}}, {"FIRST_DIM_SIZE", "VALUE_ROWIDS"},
        TensorType_FLOAT32, TensorType_INT32, TensorType_INT64);
    EXPECT_EQ(model.InvokeFloatWithStatus<int64_t>({2, 2}, {1.0f}, 0.0f,
                                                   {{2}, {1LL << 32}}),
              kTfLiteError);
  }
  // value_rowids length exceeds values length.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {3}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f,
                                          {{2}, {0, 0, 1}}),
              kTfLiteError);
  }
}

TEST(RaggedTensorToTensorTest, RejectsInvalidRowSplits) {
  // Nested row_splits size - 1 exceeds parent_output_index size.
  {
    RaggedTensorToTensorOpModel model(3, {2}, {{3}, {5}},
                                      {"ROW_SPLITS", "ROW_SPLITS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2, 2}, {1.0f, 2.0f}, 0.0f,
                                          {{0, 1, 2}, {0, 1, 1, 2, 2}}),
              kTfLiteError);
  }
  // Non-monotonic row_splits.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{0, 2, 1}}),
        kTfLiteError);
  }
  // row_splits not starting at 0.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{1, 1, 2}}),
        kTfLiteError);
  }
  // row_splits referencing more values than values tensor contains.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{0, 1, 3}}),
        kTfLiteError);
  }
  // Negative row_splits[0] with dynamic shape[1] = -1 (GetMaxWidthRowSplit).
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{2}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({-1, -1}, {1.0f, 2.0f}, 0.0f, {{-5, 1}}),
        kTfLiteError);
  }
  // Oversized row_splits end offset (INT_MAX) with 1-element values and static
  // shape.
  {
    RaggedTensorToTensorOpModel model(2, {1}, {{2}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({1, 1}, {1.0f}, 0.0f,
                                    {{0, std::numeric_limits<int32_t>::max()}}),
        kTfLiteError);
  }
  // Oversized int64 row_splits end offset (1LL << 32) with 1-element values.
  {
    RaggedTensorToTensorOpModel model(2, {1}, {{2}}, {"ROW_SPLITS"},
                                      TensorType_FLOAT32, TensorType_INT32,
                                      TensorType_INT64);
    EXPECT_EQ(model.InvokeFloatWithStatus<int64_t>({1, 1}, {1.0f}, 0.0f,
                                                   {{0, 1LL << 32}}),
              kTfLiteError);
  }
  // Malformed row_splits rejected even when output shape has zero elements.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({0, 2}, {1.0f, 2.0f}, 0.0f, {{0, 2, 1}}),
        kTfLiteError);
  }
}

TEST(RaggedTensorToTensorTest, DynamicShapeAndInputValidation) {
  // Dynamic shape[0] = -1 and shape[1] = -1 resolves via first_dim and
  // max_width.
  {
    RaggedTensorToTensorOpModel model(2, {3}, {{1}, {3}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({-1, -1}, {1.0f, 2.0f, 3.0f}, 9.0f,
                                          {{3}, {0, 0, 2}}),
              kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({3, 2}));
    EXPECT_THAT(
        model.GetOutputFloat(),
        testing::ElementsAreArray({1.0f, 2.0f, 9.0f, 9.0f, 3.0f, 9.0f}));
  }
  // Invalid negative FIRST_DIM_SIZE.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{-1}, {0, 1}}),
        kTfLiteError);
  }
  // Invalid non-scalar FIRST_DIM_SIZE.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{2}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f,
                                          {{2, 2}, {0, 1}}),
              kTfLiteError);
  }
  // Invalid shape tensor rank (mismatched output_shape_dims = 3 for 2D output).
  {
    RaggedTensorToTensorOpModel model(3, {2}, {{1}, {2}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2, 2}, {1.0f, 2.0f}, 0.0f,
                                          {{2}, {0, 1}}),
              kTfLiteError);
  }
  // Non-1D value_rowids tensor.
  {
    RaggedTensorToTensorOpModel model(2, {2}, {{1}, {2, 1}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({2, 2}, {1.0f, 2.0f}, 0.0f, {{2}, {0, 1}}),
        kTfLiteError);
  }
  // Scalar (0D) values tensor.
  {
    RaggedTensorToTensorOpModel model(2, {}, {{1}, {1}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2}, {1.0f}, 0.0f, {{2}, {0}}),
              kTfLiteError);
  }
  // Empty (0-element) output_shape tensor with 2D values tensor.
  {
    RaggedTensorToTensorOpModel model(0, {2, 2}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({}, {1.0f, 2.0f, 3.0f, 4.0f}, 0.0f,
                                          {{0, 1, 2}}),
              kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({2, 1, 2}));
    EXPECT_THAT(model.GetOutputFloat(),
                testing::ElementsAreArray({1.0f, 2.0f, 3.0f, 4.0f}));
  }
  // Mixed ROW_SPLITS -> VALUE_ROWIDS with nrows != nvals succeeds.
  {
    RaggedTensorToTensorOpModel model(3, {3}, {{3}, {3}},
                                      {"ROW_SPLITS", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 1, 2}, {1.0f, 2.0f, 3.0f}, 0.0f,
                                          {{0, 1, 2}, {0, 0, 1}}),
              kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({2, 1, 2}));
    EXPECT_THAT(model.GetOutputFloat(),
                testing::ElementsAreArray({1.0f, 2.0f, 3.0f, 0.0f}));
  }
  {
    RaggedTensorToTensorOpModel model(3, {1}, {{2}, {1}},
                                      {"ROW_SPLITS", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus({1, 3, 1}, {5.0f}, 0.0f, {{0, 3}, {1}}),
        kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({1, 3, 1}));
    EXPECT_THAT(model.GetOutputFloat(),
                testing::ElementsAreArray({0.0f, 5.0f, 0.0f}));
  }
  // Huge row_splits total followed by VALUE_ROWIDS does not OOM, and still
  // rejects out-of-range value_rowids.
  {
    RaggedTensorToTensorOpModel model(3, {1}, {{2}, {1}},
                                      {"ROW_SPLITS", "VALUE_ROWIDS"});
    EXPECT_EQ(model.InvokeFloatWithStatus(
                  {1, 1, 1}, {1.0f}, 0.0f,
                  {{0, std::numeric_limits<int32_t>::max()}, {0}}),
              kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({1, 1, 1}));
    EXPECT_THAT(model.GetOutputFloat(), testing::ElementsAreArray({1.0f}));
    EXPECT_EQ(
        model.InvokeFloatWithStatus({1, 1, 1}, {1.0f}, 0.0f,
                                    {{0, std::numeric_limits<int32_t>::max()},
                                     {std::numeric_limits<int32_t>::max()}}),
        kTfLiteError);
  }
  // Huge FIRST_DIM_SIZE with small static output_shape does not OOM.
  {
    RaggedTensorToTensorOpModel model(2, {1}, {{1}, {1}},
                                      {"FIRST_DIM_SIZE", "VALUE_ROWIDS"});
    EXPECT_EQ(
        model.InvokeFloatWithStatus(
            {1, 1}, {1.0f}, 0.0f, {{std::numeric_limits<int32_t>::max()}, {0}}),
        kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({1, 1}));
    EXPECT_THAT(model.GetOutputFloat(), testing::ElementsAreArray({1.0f}));
  }
  // Empty dense trailing dimension (output_shape {2, 2, 0}) succeeds.
  {
    RaggedTensorToTensorOpModel model(3, {0, 0}, {{3}}, {"ROW_SPLITS"});
    EXPECT_EQ(model.InvokeFloatWithStatus({2, 2, 0}, {}, 0.0f, {{0, 0, 0}}),
              kTfLiteOk);
    EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({2, 2, 0}));
  }
}
TEST(RaggedTensorToTensorTest, RejectsIncompatibleOutputShapeRank) {
  RaggedTensorToTensorOpModel model(
      1,      // output_shape_dims (mismatched with ragged_rank=1 + values=1)
      {4},    // values_shape
      {{3}},  // partition_tensors_shapes
      std::vector<std::string>({"ROW_SPLITS"}));
  EXPECT_EQ(model.InvokeFloatWithStatus(
                {2}, {.1, .2, .3, .4}, 0.0f,
                std::vector<std::vector<int>>({std::vector<int>({0, 2, 4})})),
            kTfLiteError);
}

TEST(RaggedTensorToTensorTest, RejectsRowSplitsExceedingValuesSize) {
  RaggedTensorToTensorOpModel model(2,      // output_shape_dims
                                    {2},    // values_shape (only 2 elements)
                                    {{3}},  // partition_tensors_shapes
                                    std::vector<std::string>({"ROW_SPLITS"}));
  EXPECT_EQ(model.InvokeFloatWithStatus(
                {2, 4}, {.1, .2}, 0.0f,
                std::vector<std::vector<int>>({std::vector<int>({0, 4, 8})})),
            kTfLiteError);
}

TEST(RaggedTensorToTensorTest, RejectsDecreasingRowSplits) {
  RaggedTensorToTensorOpModel model(2,      // output_shape_dims
                                    {4},    // values_shape
                                    {{3}},  // partition_tensors_shapes
                                    std::vector<std::string>({"ROW_SPLITS"}));
  EXPECT_EQ(model.InvokeFloatWithStatus(
                {2, 2}, {.1, .2, .3, .4}, 0.0f,
                std::vector<std::vector<int>>({std::vector<int>({0, 3, 1})})),
            kTfLiteError);
}

TEST(RaggedTensorToTensorTest, TruncatedFirstDimWithHugeFirstDimSize) {
  RaggedTensorToTensorOpModel model(
      2,           // output_shape_dims
      {2},         // values_shape
      {{1}, {2}},  // partition_tensors_shapes
      std::vector<std::string>({"FIRST_DIM_SIZE", "VALUE_ROWIDS"}));
  model.InvokeFloat(
      {2, 3}, {.1f, .2f}, 0.0f,
      std::vector<std::vector<int>>(
          {std::vector<int>({1000000000}), std::vector<int>({0, 100})}));
  EXPECT_THAT(model.GetOutputShape(), testing::ElementsAreArray({2, 3}));
  EXPECT_THAT(model.GetOutputFloat(),
              testing::ElementsAreArray({.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
}
}  // namespace
}  // namespace mediapipe::tflite_operations
