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

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/core/util/ragged_to_dense_util_common.h"  // from @org_tensorflow
#include "tflite/c/common.h"                                   // from @litert
#include "tflite/kernels/internal/runtime_shape.h"             // from @litert
#include "tflite/kernels/internal/tensor_ctypes.h"             // from @litert
#include "tflite/kernels/kernel_util.h"                        // from @litert

namespace mediapipe::tflite_operations {
namespace ragged::ragged_tensor_to_tensor {
namespace {

using ::tflite::GetTensorData;
using ::tflite::GetTensorShape;
using ::tflite::RuntimeShape;

constexpr int kShapeInput = 0;
constexpr int kValuesInput = 1;
constexpr int kDefaultValueInput = 2;
constexpr int kFirstPartitionInputIndex = 3;

constexpr int kOutputTensor = 0;

constexpr char kRowPartitionTypesAttr[] = "row_partition_types";

struct ConversionAttributes {
  std::vector<tensorflow::RowPartitionType> partition_types;
  int ragged_rank = 0;

  tensorflow::RowPartitionType GetRowPartitionTypeByDimension(
      int dimension) const {
    if (partition_types.front() ==
        tensorflow::RowPartitionType::FIRST_DIM_SIZE) {
      return partition_types[dimension + 1];
    } else {
      return partition_types[dimension];
    }
  }
};
template <typename INDEX_TYPE>
int GetFirstDimensionSizeT(TfLiteContext* context,
                           const TfLiteTensor& first_partition_input,
                           const ConversionAttributes* attributes) {
  const tensorflow::RowPartitionType first_partition_type =
      attributes->partition_types.front();
  switch (first_partition_type) {
    case tensorflow::RowPartitionType::FIRST_DIM_SIZE: {
      if (tflite::NumElements(&first_partition_input) != 1) {
        context->ReportError(
            context, "FIRST_DIM_SIZE tensor must contain exactly 1 element.");
        return -1;
      }
      const int64_t val = static_cast<int64_t>(
          *GetTensorData<INDEX_TYPE>(&first_partition_input));
      if (val < 0 || val > std::numeric_limits<int>::max()) {
        context->ReportError(context, "FIRST_DIM_SIZE out of range: %" PRId64,
                             val);
        return -1;
      }
      return static_cast<int>(val);
    }
    case tensorflow::RowPartitionType::VALUE_ROWIDS:
      context->ReportError(context,
                           "Cannot handle VALUE_ROWIDS in first dimension.");
      return -1;
    case tensorflow::RowPartitionType::ROW_SPLITS: {
      const auto shape = GetTensorShape(&first_partition_input);
      if (shape.DimensionsCount() != 1 || shape.Dims(0) < 1) {
        context->ReportError(context,
                             "ROW_SPLITS must be a non-empty 1D tensor.");
        return -1;
      }
      return shape.Dims(0) - 1;
    }

    default:
      context->ReportError(
          context, "Cannot handle type %s",
          RowPartitionTypeToString(first_partition_type).c_str());
      return -1;
  }
}

int GetFirstDimensionSize(TfLiteContext* context,
                          const TfLiteTensor& first_partition_input,
                          const ConversionAttributes* attributes) {
  switch (first_partition_input.type) {
    case kTfLiteInt32:
      return GetFirstDimensionSizeT<int32_t>(context, first_partition_input,
                                             attributes);
    case kTfLiteInt64:
      return GetFirstDimensionSizeT<int64_t>(context, first_partition_input,
                                             attributes);
    default:
      context->ReportError(context,
                           "Not supported row partitioning tensor type");
      return -1;
  }
}

bool ValidateDefaultValueShape(TfLiteContext* context,
                               const RuntimeShape& default_value_shape,
                               const RuntimeShape& /*value_shape*/) {
  // TF implementation also checks that shapes are not defined, not needed in
  // TFLite.
  // TODO: Only scalar default value sizes are supported.
  if (default_value_shape.FlatSize() != 1) {
    context->ReportError(context, "Only scalar default value is supported");
    return false;
  }
  return true;
}

bool TensorShapeFromTensor(TfLiteContext* context, const TfLiteTensor& tensor,
                           RuntimeShape* result) {
  // TODO: No checks, see
  // third_party/tensorflow/core/kernels/list_kernels.cc
  const RuntimeShape tensor_shape(tensor.dims->size, tensor.dims->data);
  if (0 == tensor.dims->size) {
    // If the input tensor is scalar then the shape is empty (also scalar).
    result->Resize(0);
    return true;
  }
  result->Resize(tensor_shape.FlatSize());
  switch (tensor.type) {
    case kTfLiteInt32: {
      for (int i = 0; i < tensor_shape.FlatSize(); ++i) {
        result->SetDim(i, GetTensorData<int32_t>(&tensor)[i]);
      }
    } break;
    case kTfLiteInt64: {
      for (int i = 0; i < tensor_shape.FlatSize(); ++i) {
        const int64_t dim = GetTensorData<int64_t>(&tensor)[i];
        if (dim < std::numeric_limits<int32_t>::min() ||
            dim > std::numeric_limits<int32_t>::max()) {
          context->ReportError(context, "Shape dimension out of int32 range");
          return false;
        }
        result->SetDim(i, static_cast<int32_t>(dim));
      }
    } break;
    default: {
      context->ReportError(context, "Unsupported shape tensor type");
      return false;
    }
  }
  return true;
}

const TfLiteTensor* GetRowPartitionTensor(
    const ConversionAttributes& conversion_attributes, TfLiteContext* context,
    TfLiteNode* node, int dimension) {
  const int input_index = conversion_attributes.partition_types.front() ==
                                  tensorflow::RowPartitionType::FIRST_DIM_SIZE
                              ? kFirstPartitionInputIndex + 1 + dimension
                              : kFirstPartitionInputIndex + dimension;
  const TfLiteTensor* tensor = nullptr;
  if (tflite::GetInputSafe(context, node, input_index, &tensor) != kTfLiteOk) {
    return nullptr;
  }
  return tensor;
}

int64_t GetInt64Value(const TfLiteTensor& tensor, int index) {
  switch (tensor.type) {
    case kTfLiteInt32:
      return static_cast<int64_t>(tensor.data.i32[index]);
    case kTfLiteInt64:
      return tensor.data.i64[index];
    default:
      return 0;
  }
}

int GetMaxWidthValueRowID(TfLiteContext* context, const TfLiteTensor* tensor) {
  if (tensor->type != kTfLiteInt32 && tensor->type != kTfLiteInt64) {
    context->ReportError(context, "Not supported value_rowids tensor type");
    return -1;
  }
  if (tensor->dims->size != 1 || tensor->dims->data[0] < 0) {
    context->ReportError(
        context, "value_rowids must be a 1D tensor with non-negative size");
    return -1;
  }
  const int index_length = tensor->dims->data[0];
  if (index_length == 0) {
    return 0;
  }
  int first_equal_index = 0;
  int64_t first_equal_index_value = GetInt64Value(*tensor, 0);
  int max_width = 0;
  for (int i = 0; i < index_length; ++i) {
    const int64_t value = GetInt64Value(*tensor, i);
    if (value != first_equal_index_value) {
      first_equal_index_value = value;
      max_width = std::max(i - first_equal_index, max_width);
      first_equal_index = i;
    }
  }
  return std::max(index_length - first_equal_index, max_width);
}

int GetMaxWidthRowSplit(TfLiteContext* context, const TfLiteTensor* tensor) {
  if (tensor->type != kTfLiteInt32 && tensor->type != kTfLiteInt64) {
    context->ReportError(context, "Not supported row_splits tensor type");
    return -1;
  }
  if (tensor->dims->size != 1 || tensor->dims->data[0] < 0) {
    context->ReportError(
        context, "row_splits must be a 1D tensor with non-negative size");
    return -1;
  }
  const int tensor_length = tensor->dims->data[0];
  if (tensor_length == 0) {
    return 0;
  }
  int64_t prev_split = GetInt64Value(*tensor, 0);
  if (prev_split != 0) {
    context->ReportError(context, "First value of row_splits must be 0");
    return -1;
  }
  if (tensor_length == 1) {
    return 0;
  }
  int64_t max_width = 1;
  for (int i = 1; i < tensor_length; ++i) {
    const int64_t split = GetInt64Value(*tensor, i);
    if (split < prev_split) {
      context->ReportError(context,
                           "row_splits must be monotonically non-decreasing");
      return -1;
    }
    max_width = std::max(max_width, split - prev_split);
    prev_split = split;
  }
  if (max_width > std::numeric_limits<int>::max()) {
    context->ReportError(context, "row_splits width overflow");
    return -1;
  }
  return static_cast<int>(max_width);
}

int GetMaxWidth(const ConversionAttributes& conversion_attributes,
                TfLiteContext* context, TfLiteNode* node, int dimension) {
  const TfLiteTensor* tensor = GetRowPartitionTensor(
      conversion_attributes, context, node, dimension - 1);
  if (tensor == nullptr) {
    return -1;
  }
  switch (conversion_attributes.GetRowPartitionTypeByDimension(dimension - 1)) {
    case tensorflow::RowPartitionType::VALUE_ROWIDS:
      return GetMaxWidthValueRowID(context, tensor);
    case tensorflow::RowPartitionType::ROW_SPLITS:
      return GetMaxWidthRowSplit(context, tensor);
    default:
      context->ReportError(context, "Cannot handle partition type");
      return -1;
  }
}

RuntimeShape CombineRaggedTensorToTensorShapes(
    int ragged_rank, const RuntimeShape& output_shape,
    const RuntimeShape& value_shape) {
  // TODO: No checks, see
  // third_party/tensorflow/core/ops/ragged_to_dense_util.cc
  RuntimeShape result(output_shape);
  if (output_shape.DimensionsCount() == 0) {
    const int output_shape_rank = ragged_rank + value_shape.DimensionsCount();
    result.Resize(output_shape_rank);
    for (int i = 0; i < output_shape_rank; ++i) {
      result.SetDim(i, -1);
    }
  }
  const int need_to_set =
      result.DimensionsCount() - value_shape.DimensionsCount();
  for (int i = 1; i < value_shape.DimensionsCount(); ++i) {
    const int dim_index = need_to_set + i;
    if (dim_index >= 0 && dim_index < result.DimensionsCount()) {
      result.SetDim(dim_index, value_shape.Dims(i));
    }
  }
  return result;
}

RuntimeShape CalculateOutputSize(
    const ConversionAttributes& conversion_attributes, TfLiteContext* context,
    TfLiteNode* node, int first_dimension, int ragged_rank,
    const TfLiteTensor& values, const TfLiteTensor& default_value,
    const TfLiteTensor& output_shape) {
  RuntimeShape values_shape(values.dims->size, values.dims->data);
  if (values_shape.DimensionsCount() < 1) {
    context->ReportError(context, "values must have rank at least 1");
    return {};
  }
  RuntimeShape default_value_shape(default_value.dims->size,
                                   default_value.dims->data);

  if (!ValidateDefaultValueShape(context, default_value_shape, values_shape)) {
    return {};
  }
  if (output_shape.dims->size > 1 ||
      (output_shape.dims->size == 1 && output_shape.dims->data[0] < 0)) {
    context->ReportError(context, "shape tensor must be 0D or 1D");
    return {};
  }
  RuntimeShape output_shape_shape;
  if (!TensorShapeFromTensor(context, output_shape, &output_shape_shape)) {
    return {};
  }
  if (output_shape_shape.DimensionsCount() != 0 &&
      output_shape_shape.DimensionsCount() !=
          ragged_rank + values_shape.DimensionsCount()) {
    context->ReportError(
        context,
        "output_shape rank (%d) does not match ragged_rank + values rank (%d)",
        output_shape_shape.DimensionsCount(),
        ragged_rank + values_shape.DimensionsCount());
    return {};
  }

  RuntimeShape result_shape = CombineRaggedTensorToTensorShapes(
      ragged_rank, output_shape_shape, values_shape);
  if (result_shape.Dims(0) < 0) {
    result_shape.SetDim(0, first_dimension);
  }
  for (int i = 1; i <= ragged_rank; ++i) {
    if (result_shape.Dims(i) < 0) {
      const int max_width =
          GetMaxWidth(conversion_attributes, context, node, i);
      if (max_width < 0) {
        return {};
      }
      result_shape.SetDim(i, max_width);
    }
  }
  for (int i = 0; i < result_shape.DimensionsCount(); ++i) {
    if (result_shape.Dims(i) < 0) {
      context->ReportError(context, "Output shape has negative dimension");
      return {};
    }
  }
  return result_shape;
}

TfLiteIntArray* IntArrayFromShape(const RuntimeShape& shape) {
  TfLiteIntArray* result = TfLiteIntArrayCreate(shape.DimensionsCount());
  for (int i = 0; i < shape.DimensionsCount(); ++i) {
    result->data[i] = shape.Dims(i);
  }
  return result;
}

/**
 * The output_index represents the index in the output tensor
 * where the first element of a particular dimension would be written.
 * If it is -1, it indicates that the index is out of scope.
 * Example, given first_dimension = 10, first_dimension_output = 6,
 * and output_index_multiplier = 100:
 * result = [0 100 200 300 400 500 -1 -1 -1 -1]
 * If first_dimension_output = 11 instead, then:
 * result = [0 100 200 300 400 500 600 700 800 900]
 */
void CalculateFirstParentOutputIndex(int first_dimension,
                                     int output_index_multiplier,
                                     int first_dimension_output,
                                     std::vector<int>* result) {
  const int min_dimension = std::min(first_dimension, first_dimension_output);
  result->reserve(min_dimension);
  int current_output_index = 0;
  for (int i = 0; i < min_dimension;
       ++i, current_output_index += output_index_multiplier) {
    result->push_back(current_output_index);
  }
}
// Calculate the output index of the first element of a list.
// The parent_output_index is the same computation for the previous list.
// -1 indicates an element or list that is out of range.
// The output_index_multiplier is the number of output indices one moves
// forward for each column.
// E.g., given:
// value_rowids:[0 1 2 2 2 3 5 5 6]
// parent_output_index:[1000 1100 2000 2100 -1 3000 4000]
// output_index_multiplier: 10
// output_size: 2
// You get:
// result = [1000 1100 2000 2010 -1 2100 -1 -1 3000]
// result[0] = parent_output_index[value_rowids[0]]
// result[1] = parent_output_index[value_rowids[1]]
// result[2] = parent_output_index[value_rowids[2]]
// result[3] = parent_output_index[value_rowids[2] + 10]
// result[4] = -1 because it is the third element the size is 2.
// result[5] = parent_output_index[value_rowids[3]]
// result[6] = -1 because parent_output_index[value_rowids[6]] == -1
// result[7] = -1 because parent_output_index[value_rowids[6]] == -1
// result[8] = parent_output_index[value_rowids[7]]
TfLiteStatus ValidateRowSplitTensor(TfLiteContext* context,
                                    const TfLiteTensor& row_split) {
  if (row_split.type != kTfLiteInt32 && row_split.type != kTfLiteInt64) {
    context->ReportError(
        context, "RaggedTensorToTensor: unsupported row_splits tensor type");
    return kTfLiteError;
  }
  if (row_split.dims->size != 1 || row_split.dims->data[0] <= 0) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: row_splits must be a non-empty 1D tensor");
    return kTfLiteError;
  }
  const int row_split_size = row_split.dims->data[0];
  if (GetInt64Value(row_split, 0) != 0) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: first row_split must be 0, got %" PRId64,
        GetInt64Value(row_split, 0));
    return kTfLiteError;
  }
  for (int i = 1; i < row_split_size; ++i) {
    if (GetInt64Value(row_split, i) < GetInt64Value(row_split, i - 1)) {
      context->ReportError(
          context,
          "RaggedTensorToTensor: row_splits must be monotonically "
          "non-decreasing, got %" PRId64 " after %" PRId64,
          GetInt64Value(row_split, i), GetInt64Value(row_split, i - 1));
      return kTfLiteError;
    }
  }
  if (GetInt64Value(row_split, row_split_size - 1) >
      std::numeric_limits<int>::max()) {
    context->ReportError(context,
                         "RaggedTensorToTensor: row_splits total overflow");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus ValidateValueRowIdsTensor(TfLiteContext* context,
                                       const TfLiteTensor& value_rowids) {
  if (value_rowids.type != kTfLiteInt32 && value_rowids.type != kTfLiteInt64) {
    context->ReportError(
        context, "RaggedTensorToTensor: unsupported value_rowids tensor type");
    return kTfLiteError;
  }
  if (value_rowids.dims->size != 1 || value_rowids.dims->data[0] < 0) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: value_rowids must be a 1D tensor with "
        "non-negative size");
    return kTfLiteError;
  }
  const int index_size = value_rowids.dims->data[0];
  if (index_size == 0) {
    return kTfLiteOk;
  }
  int64_t prev = GetInt64Value(value_rowids, 0);
  if (prev < 0) {
    context->ReportError(context,
                         "RaggedTensorToTensor: value_rowid %" PRId64
                         " must be non-negative",
                         prev);
    return kTfLiteError;
  }
  for (int i = 1; i < index_size; ++i) {
    const int64_t curr = GetInt64Value(value_rowids, i);
    if (curr < prev) {
      context->ReportError(
          context,
          "RaggedTensorToTensor: value_rowids must be monotonically "
          "non-decreasing, got %" PRId64 " after %" PRId64,
          curr, prev);
      return kTfLiteError;
    }
    prev = curr;
  }
  return kTfLiteOk;
}

template <typename GetParentOutputIndexFn>
TfLiteStatus CalculateOutputIndexValueRowIDImpl(
    TfLiteContext* context, const TfLiteTensor& value_rowids,
    int64_t logical_parent_size, int output_index_multiplier, int output_size,
    GetParentOutputIndexFn get_parent_output_index, std::vector<int>* result) {
  if (value_rowids.type != kTfLiteInt32 && value_rowids.type != kTfLiteInt64) {
    context->ReportError(
        context, "RaggedTensorToTensor: unsupported value_rowids tensor type");
    return kTfLiteError;
  }
  if (value_rowids.dims->size != 1 || value_rowids.dims->data[0] < 0) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: value_rowids must be a 1D tensor with "
        "non-negative size");
    return kTfLiteError;
  }
  const int64_t parent_size = logical_parent_size;
  const int index_size = value_rowids.dims->data[0];
  if (index_size <= 0) {
    return kTfLiteOk;
  }
  result->reserve(index_size);

  int current_output_column = 0;
  int64_t current_value_rowid = GetInt64Value(value_rowids, 0);
  if (current_value_rowid < 0 || current_value_rowid >= parent_size) {
    context->ReportError(context,
                         "RaggedTensorToTensor: value_rowid %" PRId64
                         " out of range [0, %" PRId64 ")",
                         current_value_rowid, parent_size);
    return kTfLiteError;
  }
  int current_output_index = get_parent_output_index(current_value_rowid);
  result->push_back(current_output_index);
  for (int i = 1; i < index_size; ++i) {
    int64_t next_value_rowid = GetInt64Value(value_rowids, i);
    if (next_value_rowid < current_value_rowid) {
      context->ReportError(
          context,
          "RaggedTensorToTensor: value_rowids must be monotonically "
          "non-decreasing, got %" PRId64 " after %" PRId64,
          next_value_rowid, current_value_rowid);
      return kTfLiteError;
    }
    if (next_value_rowid == current_value_rowid) {
      if (current_output_index >= 0) {
        ++current_output_column;
        if (current_output_column < output_size) {
          current_output_index += output_index_multiplier;
        } else {
          current_output_index = -1;
        }
      }
    } else {
      current_output_column = 0;
      current_value_rowid = next_value_rowid;
      if (next_value_rowid < 0 || next_value_rowid >= parent_size) {
        context->ReportError(context,
                             "RaggedTensorToTensor: value_rowid %" PRId64
                             " out of range [0, %" PRId64 ")",
                             next_value_rowid, parent_size);
        return kTfLiteError;
      }
      current_output_index = get_parent_output_index(next_value_rowid);
    }
    result->push_back(current_output_index);
  }
  if (static_cast<int>(result->size()) != index_size) {
    context->ReportError(context,
                         "RaggedTensorToTensor: invalid value_rowids size");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus CalculateOutputIndexValueRowID(
    TfLiteContext* context, const TfLiteTensor& value_rowids,
    const std::vector<int>& parent_output_index, int64_t logical_parent_size,
    int output_index_multiplier, int output_size, std::vector<int>* result) {
  auto get_parent_output_index = [&parent_output_index](int64_t rowid) -> int {
    return rowid < static_cast<int64_t>(parent_output_index.size())
               ? parent_output_index[rowid]
               : -1;
  };
  return CalculateOutputIndexValueRowIDImpl(
      context, value_rowids, logical_parent_size, output_index_multiplier,
      output_size, get_parent_output_index, result);
}

TfLiteStatus CalculateOutputIndexRowSplitToValueRowID(
    TfLiteContext* context, const TfLiteTensor& row_split,
    const TfLiteTensor& value_rowids,
    const std::vector<int>& parent_output_index, int64_t logical_parent_size,
    int row_split_output_index_multiplier, int row_split_output_size,
    int value_rowid_output_index_multiplier, int value_rowid_output_size,
    std::vector<int>* result) {
  TF_LITE_ENSURE_OK(context, ValidateRowSplitTensor(context, row_split));
  const int row_split_size = row_split.dims->data[0];
  if (static_cast<int64_t>(row_split_size - 1) > logical_parent_size) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: row_splits size (%d) exceeds parent size "
        "(%" PRId64 ")",
        row_split_size - 1, logical_parent_size);
    return kTfLiteError;
  }
  const int64_t total_elements = GetInt64Value(row_split, row_split_size - 1);
  int split_i = 0;
  auto get_parent_output_index = [&](int64_t rowid) -> int {
    while (split_i + 1 < row_split_size - 1 &&
           GetInt64Value(row_split, split_i + 1) <= rowid) {
      ++split_i;
    }
    const int64_t col = rowid - GetInt64Value(row_split, split_i);
    if (col >= row_split_output_size) {
      return -1;
    }
    const int parent_idx =
        split_i < static_cast<int>(parent_output_index.size())
            ? parent_output_index[split_i]
            : -1;
    if (parent_idx == -1) {
      return -1;
    }
    return parent_idx +
           static_cast<int>(col) * row_split_output_index_multiplier;
  };
  return CalculateOutputIndexValueRowIDImpl(
      context, value_rowids, total_elements,
      value_rowid_output_index_multiplier, value_rowid_output_size,
      get_parent_output_index, result);
}

TfLiteStatus CalculateOutputIndexRowSplit(
    TfLiteContext* context, const TfLiteTensor& row_split,
    const std::vector<int>& parent_output_index, int64_t logical_parent_size,
    int output_index_multiplier, int output_size, int64_t max_elements,
    std::vector<int>* result) {
  TF_LITE_ENSURE_OK(context, ValidateRowSplitTensor(context, row_split));
  const int row_split_size = row_split.dims->data[0];
  if (static_cast<int64_t>(row_split_size - 1) > logical_parent_size) {
    context->ReportError(
        context,
        "RaggedTensorToTensor: row_splits size (%d) exceeds parent size "
        "(%" PRId64 ")",
        row_split_size - 1, logical_parent_size);
    return kTfLiteError;
  }
  const int64_t total_elements = GetInt64Value(row_split, row_split_size - 1);
  if (total_elements > max_elements) {
    context->ReportError(context,
                         "RaggedTensorToTensor: row_splits total (%" PRId64
                         ") exceeds maximum allowed (%" PRId64 ")",
                         total_elements, max_elements);
    return kTfLiteError;
  }
  result->reserve(static_cast<size_t>(total_elements));
  for (int i = 0; i < row_split_size - 1; ++i) {
    const int64_t row_length =
        GetInt64Value(row_split, i + 1) - GetInt64Value(row_split, i);
    int64_t real_length = std::min<int64_t>(output_size, row_length);
    int parent_output_index_current =
        i < static_cast<int>(parent_output_index.size())
            ? parent_output_index[i]
            : -1;

    if (parent_output_index_current == -1) {
      real_length = 0;
    }
    for (int64_t j = 0; j < real_length; ++j) {
      result->push_back(parent_output_index_current);
      parent_output_index_current += output_index_multiplier;
    }
    for (int64_t j = 0; j < row_length - real_length; ++j) {
      result->push_back(-1);
    }
  }
  if (static_cast<int64_t>(result->size()) != total_elements) {
    context->ReportError(context,
                         "RaggedTensorToTensor: invalid row_splits size");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus CalculateOutputIndex(
    const ConversionAttributes& conversion_attributes, TfLiteContext* context,
    TfLiteNode* node, int dimension,
    const std::vector<int>& parent_output_index, int64_t logical_parent_size,
    int output_index_multiplier, int output_size, int nvals,
    std::vector<int>* result) {
  const TfLiteTensor* row_partition_tensor =
      GetRowPartitionTensor(conversion_attributes, context, node, dimension);
  if (row_partition_tensor == nullptr) {
    return kTfLiteError;
  }
  auto partition_type =
      conversion_attributes.GetRowPartitionTypeByDimension(dimension);
  switch (partition_type) {
    case tensorflow::RowPartitionType::VALUE_ROWIDS:
      return CalculateOutputIndexValueRowID(
          context, *row_partition_tensor, parent_output_index,
          logical_parent_size, output_index_multiplier, output_size, result);
    case tensorflow::RowPartitionType::ROW_SPLITS: {
      int64_t max_elements = std::numeric_limits<int>::max();
      if (dimension + 1 == conversion_attributes.ragged_rank) {
        max_elements = nvals;
      } else if (conversion_attributes.GetRowPartitionTypeByDimension(
                     dimension + 1) ==
                 tensorflow::RowPartitionType::ROW_SPLITS) {
        const TfLiteTensor* next_partition = GetRowPartitionTensor(
            conversion_attributes, context, node, dimension + 1);
        if (next_partition == nullptr) {
          return kTfLiteError;
        }
        if (next_partition->dims->size != 1 ||
            next_partition->dims->data[0] <= 0) {
          context->ReportError(
              context,
              "RaggedTensorToTensor: row_splits must be a non-empty 1D tensor");
          return kTfLiteError;
        }
        max_elements = next_partition->dims->data[0] - 1;
      }
      return CalculateOutputIndexRowSplit(
          context, *row_partition_tensor, parent_output_index,
          logical_parent_size, output_index_multiplier, output_size,
          max_elements, result);
    }
    default:
      context->ReportError(context, "Unsupported partition type");
      return kTfLiteError;
  }
}

template <typename VALUE_TYPE>
TfLiteStatus SetOutputT(TfLiteContext* context, int ragged_rank,
                        const std::vector<int>& output_index,
                        const TfLiteTensor& values_tensor,
                        const TfLiteTensor& default_value_tensor,
                        TfLiteTensor* output_tensor) {
  const VALUE_TYPE* values_base = GetTensorData<VALUE_TYPE>(&values_tensor);
  VALUE_TYPE* output_base = GetTensorData<VALUE_TYPE>(output_tensor);
  const VALUE_TYPE* default_value =
      GetTensorData<VALUE_TYPE>(&default_value_tensor);

  RuntimeShape output_shape = GetTensorShape(output_tensor);
  if (output_shape.DimensionsCount() < ragged_rank + 1) {
    context->ReportError(context,
                         "RaggedTensorToTensor: invalid output_shape rank");
    return kTfLiteError;
  }
  RuntimeShape element_shape =
      RuntimeShape(output_shape.DimensionsCount() - ragged_rank - 1,
                   output_shape.DimsData() + ragged_rank + 1);

  // element_shape.RemoveDimRange(0, ragged_rank + 1);
  const int64_t value_element_size = element_shape.FlatSize();
  const int64_t output_flat_size = output_shape.FlatSize();
  if (value_element_size <= 0 || output_flat_size < 0) {
    context->ReportError(
        context, "RaggedTensorToTensor: invalid output or element shape");
    return kTfLiteError;
  }
  const int64_t max_dst = output_flat_size / value_element_size;
  size_t values_flat_size_t = 0;
  if (!GetTensorShape(&values_tensor).CheckedFlatSize(values_flat_size_t) ||
      values_flat_size_t >
          static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    context->ReportError(context,
                         "RaggedTensorToTensor: values tensor size overflow");
    return kTfLiteError;
  }
  const int64_t values_flat_size = static_cast<int64_t>(values_flat_size_t);
  size_t output_index_size = output_index.size();

  // Loop through the output_index vector, finding contiguous regions that
  // should be copied.  Once we find the end of a contiguous region, copy it
  // and add any necessary padding (with default_value).
  int64_t src_start = 0;  // Start of contiguous region (in values)
  int64_t dst_start = 0;  // Destination for contiguous region (in output)
  int64_t dst_end = 0;    // Destination for contiguous region (in output)
  for (size_t src_i = 0; src_i <= output_index_size; ++src_i) {
    // dst_i is the destination where the value at src_i should be copied.
    int64_t dst_i = src_i < output_index_size
                        ? static_cast<int64_t>(output_index[src_i])
                        : -1;
    if (dst_i != -1 && (dst_i < 0 || dst_i >= max_dst)) {
      context->ReportError(context,
                           "RaggedTensorToTensor: destination index %" PRId64
                           " out of range [0, %" PRId64 ")",
                           dst_i, max_dst);
      return kTfLiteError;
    }
    if (dst_i >= 0 && dst_i < dst_end) {
      context->ReportError(
          context,
          "RaggedTensorToTensor: non-monotonic destination index %" PRId64
          " < %" PRId64,
          dst_i, dst_end);
      return kTfLiteError;
    }

    // If we're still in a contiguous region, then update dst_end go to the
    // next src_i.
    if (dst_i == dst_end) {
      ++dst_end;
      continue;
    }

    // We found the end of contiguous region.  This can be because we found
    // a gap (dst_i > dst_end), or a source value that shouldn't be copied
    // because it's out-of-bounds (dst_i == -1), or the end of the tensor
    // (dst_i = -1).
    if (dst_start < dst_end) {
      // Copy the contiguous region.
      const int64_t nvals = (dst_end - dst_start) * value_element_size;
      if (src_start * value_element_size + nvals > values_flat_size ||
          dst_end * value_element_size > output_flat_size) {
        context->ReportError(context,
                             "RaggedTensorToTensor: copy range out of bounds");
        return kTfLiteError;
      }
      const VALUE_TYPE* src = values_base + src_start * value_element_size;
      VALUE_TYPE* dst = output_base + dst_start * value_element_size;
      std::copy(src, src + nvals, dst);
    }

    // Add any necessary padding (w/ default_value).
    if (src_i >= output_index_size) {
      // We reached the end of values: pad to the end of output.
      dst_i = max_dst;
    }
    if (dst_i > dst_end) {
      if (dst_i * value_element_size > output_flat_size) {
        context->ReportError(context,
                             "RaggedTensorToTensor: fill range out of bounds");
        return kTfLiteError;
      }
      std::fill(output_base + dst_end * value_element_size,
                output_base + dst_i * value_element_size, *default_value);
      dst_end = dst_i;
    }

    // Update indices.
    if (dst_i < 0) {
      // src_i should be skipped -- leave it out of the contiguous region.
      src_start = src_i + 1;
      dst_start = dst_end;
    } else {
      // src_i should be copied -- include it in the contiguous region.
      src_start = src_i;
      dst_start = dst_end;
      dst_end = dst_start + 1;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus SetOutput(TfLiteContext* context, int ragged_rank,
                       const std::vector<int>& output_index,
                       const TfLiteTensor& values_tensor,
                       const TfLiteTensor& default_value_tensor,
                       TfLiteTensor* output_tensor) {
  if (values_tensor.type != output_tensor->type ||
      default_value_tensor.type != output_tensor->type) {
    context->ReportError(
        context, "RaggedTensorToTensor: mismatched input/output tensor types");
    return kTfLiteError;
  }
  switch (output_tensor->type) {
    case kTfLiteInt32:
      return SetOutputT<int32_t>(context, ragged_rank, output_index,
                                 values_tensor, default_value_tensor,
                                 output_tensor);
    case kTfLiteInt64:
      return SetOutputT<int64_t>(context, ragged_rank, output_index,
                                 values_tensor, default_value_tensor,
                                 output_tensor);
    case kTfLiteFloat32:
      return SetOutputT<float>(context, ragged_rank, output_index,
                               values_tensor, default_value_tensor,
                               output_tensor);
    default:
      context->ReportError(context, "Not supported values type");
      return kTfLiteError;
  }
}

}  // namespace

void* Initialize(TfLiteContext* context, const char* buffer, size_t length) {
  auto attributes = std::make_unique<ConversionAttributes>();

  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);

  const flexbuffers::Map& m = flexbuffers::GetRoot(buffer_t, length).AsMap();
  // TODO : Converting flat buffer to a vector of strings looks not very
  // effective but simple. A cleaner way is needed.
  const flexbuffers::TypedVector row_partition_types_attr =
      m[kRowPartitionTypesAttr].AsTypedVector();
  std::vector<std::string> row_partition_types_attr_strings;
  row_partition_types_attr_strings.reserve(row_partition_types_attr.size());
  for (int i = 0; i < row_partition_types_attr.size(); ++i) {
    row_partition_types_attr_strings.emplace_back(
        row_partition_types_attr[i].AsString().str());
  }
  attributes->partition_types =
      tensorflow::GetRowPartitionTypesHelper(row_partition_types_attr_strings);
  if (attributes->partition_types.size() !=
      row_partition_types_attr_strings.size()) {
    context->ReportError(context, "Can't parse partition type attribute");
    return nullptr;
  }
  attributes->ragged_rank =
      tensorflow::GetRaggedRank(attributes->partition_types);
  return attributes.release();
}
void Free(TfLiteContext* /*context*/, void* buffer) {
  ConversionAttributes* attributes =
      reinterpret_cast<ConversionAttributes*>(buffer);
  delete attributes;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  const ConversionAttributes* attributes =
      reinterpret_cast<ConversionAttributes*>(node->user_data);
  if (attributes == nullptr) {
    // Parsing attributes failed, can't prepare.
    context->ReportError(context, "Attributes are not initialized");
    return kTfLiteError;
  }
  if (attributes->ragged_rank < 1 || attributes->partition_types.empty()) {
    context->ReportError(context, "Invalid row_partition_types attribute");
    return kTfLiteError;
  }
  if (tflite::NumInputs(node) !=
          kFirstPartitionInputIndex +
              static_cast<int>(attributes->partition_types.size()) ||
      tflite::NumOutputs(node) < 1) {
    context->ReportError(context, "Invalid number of inputs or outputs");
    return kTfLiteError;
  }
  // The output tensor need to be set to dynamic because it can have different
  // size.
  TfLiteTensor* output_tensor = nullptr;
  TF_LITE_ENSURE_OK(context, tflite::GetOutputSafe(context, node, kOutputTensor,
                                                   &output_tensor));
  tflite::SetTensorToDynamic(output_tensor);

  // Check that input shape tensor is int32 or int64
  const TfLiteTensor* input_shape = nullptr;
  TF_LITE_ENSURE_OK(
      context, tflite::GetInputSafe(context, node, kShapeInput, &input_shape));
  if (input_shape->type != kTfLiteInt32 && input_shape->type != kTfLiteInt64) {
    context->ReportError(context,
                         "Input form tensor could be only int32 or int64");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const ConversionAttributes* attributes =
      reinterpret_cast<ConversionAttributes*>(node->user_data);
  const TfLiteTensor* input_shape = nullptr;
  TF_LITE_ENSURE_OK(
      context, tflite::GetInputSafe(context, node, kShapeInput, &input_shape));
  const TfLiteTensor* input_values = nullptr;
  TF_LITE_ENSURE_OK(context, tflite::GetInputSafe(context, node, kValuesInput,
                                                  &input_values));
  const TfLiteTensor* default_value = nullptr;
  TF_LITE_ENSURE_OK(
      context,
      tflite::GetInputSafe(context, node, kDefaultValueInput, &default_value));
  // TODO : Only scallar default value is supported.
  if (RuntimeShape(default_value->dims->size, default_value->dims->data)
          .FlatSize() != 1) {
    context->ReportError(context, "Only scallar default value is supported");
    return kTfLiteError;
  }
  if (input_values->dims->size < 1) {
    context->ReportError(context, "values must have rank at least 1");
    return kTfLiteError;
  }
  for (int i = 0; i < input_values->dims->size; ++i) {
    if (input_values->dims->data[i] < 0) {
      context->ReportError(context, "values must have non-negative dimensions");
      return kTfLiteError;
    }
  }
  const TfLiteTensor* first_partition_input = nullptr;
  TF_LITE_ENSURE_OK(
      context, tflite::GetInputSafe(context, node, kFirstPartitionInputIndex,
                                    &first_partition_input));

  // Calculate dimensions.
  const int first_dimension =
      GetFirstDimensionSize(context, *first_partition_input, attributes);
  if (first_dimension < 0) {
    return kTfLiteError;
  }

  const int nvals = input_values->dims->data[0];
  for (int d = 0; d < attributes->ragged_rank; ++d) {
    const TfLiteTensor* partition =
        GetRowPartitionTensor(*attributes, context, node, d);
    if (partition == nullptr) {
      return kTfLiteError;
    }
    const auto partition_type = attributes->GetRowPartitionTypeByDimension(d);
    if (partition_type == tensorflow::RowPartitionType::ROW_SPLITS) {
      TF_LITE_ENSURE_OK(context, ValidateRowSplitTensor(context, *partition));
      const int size = partition->dims->data[0];
      const int64_t row_partition_size = GetInt64Value(*partition, size - 1);
      if (d + 1 < attributes->ragged_rank &&
          attributes->GetRowPartitionTypeByDimension(d + 1) ==
              tensorflow::RowPartitionType::ROW_SPLITS) {
        const TfLiteTensor* next_partition =
            GetRowPartitionTensor(*attributes, context, node, d + 1);
        if (next_partition == nullptr) {
          return kTfLiteError;
        }
        if (next_partition->dims->size != 1 ||
            next_partition->dims->data[0] <= 0) {
          context->ReportError(
              context,
              "RaggedTensorToTensor: row_splits must be a non-empty 1D tensor");
          return kTfLiteError;
        }
        const int64_t next_partition_size =
            static_cast<int64_t>(next_partition->dims->data[0] - 1);
        if (row_partition_size != next_partition_size) {
          context->ReportError(
              context,
              "RaggedTensorToTensor: row partition size (%" PRId64
              ") does not match next row partition size (%" PRId64 ")",
              row_partition_size, next_partition_size);
          return kTfLiteError;
        }
      }
      if (d + 1 == attributes->ragged_rank && row_partition_size > nvals) {
        context->ReportError(
            context,
            "RaggedTensorToTensor: row partition size (%" PRId64
            ") exceeds number of values (%d)",
            row_partition_size, nvals);
        return kTfLiteError;
      }
    } else if (partition_type == tensorflow::RowPartitionType::VALUE_ROWIDS) {
      TF_LITE_ENSURE_OK(context,
                        ValidateValueRowIdsTensor(context, *partition));
      if (d + 1 == attributes->ragged_rank &&
          partition->dims->data[0] > nvals) {
        context->ReportError(
            context,
            "RaggedTensorToTensor: value_rowids size (%d) exceeds number of "
            "values (%d)",
            partition->dims->data[0], nvals);
        return kTfLiteError;
      }
    } else {
      context->ReportError(context, "Unsupported partition type");
      return kTfLiteError;
    }
  }

  RuntimeShape output_shape = CalculateOutputSize(
      *attributes, context, node, first_dimension, attributes->ragged_rank,
      *input_values, *default_value, *input_shape);
  if (output_shape.DimensionsCount() == 0) {
    return kTfLiteError;
  }

  int64_t total_output_elements = 1;
  for (int i = 0; i < output_shape.DimensionsCount(); ++i) {
    total_output_elements *= output_shape.Dims(i);
    if (total_output_elements > std::numeric_limits<int>::max()) {
      context->ReportError(context, "Output size overflow");
      return kTfLiteError;
    }
  }

  std::vector<int> multiplier;
  multiplier.resize(attributes->ragged_rank + 1);
  multiplier.back() = 1;
  for (int i = multiplier.size() - 2; i >= 0; --i) {
    const int64_t prod =
        static_cast<int64_t>(multiplier[i + 1]) * output_shape.Dims(i + 1);
    if (prod > std::numeric_limits<int>::max()) {
      context->ReportError(context, "Output size overflow");
      return kTfLiteError;
    }
    multiplier[i] = static_cast<int>(prod);
  }

  const int64_t full_size =
      static_cast<int64_t>(multiplier.front()) * output_shape.Dims(0);
  if (full_size > std::numeric_limits<int>::max()) {
    context->ReportError(context, "Output size overflow");
    return kTfLiteError;
  }

  // Allocate output tensor.
  TfLiteTensor* output_tensor = nullptr;
  TF_LITE_ENSURE_OK(context, tflite::GetOutputSafe(context, node, kOutputTensor,
                                                   &output_tensor));

  TF_LITE_ENSURE_OK(context,
                    context->ResizeTensor(context, output_tensor,
                                          IntArrayFromShape(output_shape)));

  // Copy data.
  if (total_output_elements > 0) {
    std::vector<int> output_index, new_output_index;
    output_index.reserve(nvals);
    new_output_index.reserve(nvals);

    CalculateFirstParentOutputIndex(first_dimension, multiplier[0],
                                    output_shape.Dims(0), &output_index);
    int64_t logical_parent_size = first_dimension;
    for (int i = 1; i <= attributes->ragged_rank; ++i) {
      if (i < attributes->ragged_rank &&
          attributes->GetRowPartitionTypeByDimension(i - 1) ==
              tensorflow::RowPartitionType::ROW_SPLITS &&
          attributes->GetRowPartitionTypeByDimension(i) ==
              tensorflow::RowPartitionType::VALUE_ROWIDS) {
        const TfLiteTensor* row_split =
            GetRowPartitionTensor(*attributes, context, node, i - 1);
        const TfLiteTensor* value_rowids =
            GetRowPartitionTensor(*attributes, context, node, i);
        if (row_split == nullptr || value_rowids == nullptr) {
          return kTfLiteError;
        }
        TF_LITE_ENSURE_OK(context,
                          CalculateOutputIndexRowSplitToValueRowID(
                              context, *row_split, *value_rowids, output_index,
                              logical_parent_size, multiplier[i],
                              output_shape.Dims(i), multiplier[i + 1],
                              output_shape.Dims(i + 1), &new_output_index));
        ++i;
      } else {
        TF_LITE_ENSURE_OK(
            context, CalculateOutputIndex(*attributes, context, node, i - 1,
                                          output_index, logical_parent_size,
                                          multiplier[i], output_shape.Dims(i),
                                          nvals, &new_output_index));
      }
      output_index.swap(new_output_index);
      new_output_index.clear();
      logical_parent_size = static_cast<int64_t>(output_index.size());
    }

    if (static_cast<int>(output_index.size()) > nvals) {
      context->ReportError(
          context,
          "RaggedTensorToTensor: row partition tensors indicate %zu values, "
          "but values tensor has only %d values",
          output_index.size(), nvals);
      return kTfLiteError;
    }

    TF_LITE_ENSURE_OK(context,
                      SetOutput(context, attributes->ragged_rank, output_index,
                                *input_values, *default_value, output_tensor));
  }
  return kTfLiteOk;
}

}  // namespace ragged::ragged_tensor_to_tensor

TfLiteRegistration* Register_RAGGED_TENSOR_TO_TENSOR() {
  static TfLiteRegistration r = {ragged::ragged_tensor_to_tensor::Initialize,
                                 ragged::ragged_tensor_to_tensor::Free,
                                 ragged::ragged_tensor_to_tensor::Prepare,
                                 ragged::ragged_tensor_to_tensor::Eval};
  return &r;
}

}  // namespace mediapipe::tflite_operations
