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

#include "mediapipe/tasks/cc/text/language_detector/custom_ops/kmeans_embedding_lookup.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "tflite/builtin_ops.h"     // from @litert
#include "tflite/c/c_api_opaque.h"  // from @litert
#include "tflite/c/c_api_types.h"   // from @litert
#include "tflite/c/common.h"        // from @litert

namespace mediapipe::tflite_operations {
namespace kmeans_embedding_lookup_op {

namespace {

constexpr int kInputMessage = 0;
constexpr int kEncodingTable = 1;
constexpr int kCodebook = 2;
constexpr int kOutputLabel = 0;

}  // namespace

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputLabel);
  if (output == nullptr) {
    TfLiteOpaqueContextReportError(context, "Output tensor is null.");
    return kTfLiteError;
  }

  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kInputMessage);
  const TfLiteOpaqueTensor* encoding_table =
      TfLiteOpaqueNodeGetInput(context, node, kEncodingTable);
  const TfLiteOpaqueTensor* codebook =
      TfLiteOpaqueNodeGetInput(context, node, kCodebook);
  if (input == nullptr || encoding_table == nullptr || codebook == nullptr) {
    TfLiteOpaqueContextReportError(context, "Input tensor is null.");
    return kTfLiteError;
  }

  // Check if the inputs and output are typed correctly.
  if (TfLiteOpaqueTensorType(input) != kTfLiteInt32) {
    TfLiteOpaqueContextReportError(context, "Input type must be Int32.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorType(encoding_table) != kTfLiteUInt8) {
    TfLiteOpaqueContextReportError(context,
                                   "Encoding Table type must be UInt8.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorType(codebook) != kTfLiteFloat32) {
    TfLiteOpaqueContextReportError(context, "Codebook type must be Float32.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorType(output) != kTfLiteFloat32) {
    TfLiteOpaqueContextReportError(context, "Output type must be Float32.");
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 2) {
    TfLiteOpaqueContextReportError(context, "Input tensor must be 2D.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorNumDims(encoding_table) != 2) {
    TfLiteOpaqueContextReportError(context,
                                   "Encoding Table tensor must be 2D.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorNumDims(codebook) != 2) {
    TfLiteOpaqueContextReportError(context, "Codebook tensor must be 2D.");
    return kTfLiteError;
  }

  const int encoding_size = TfLiteOpaqueTensorDim(encoding_table, 1);
  const int block_size = TfLiteOpaqueTensorDim(codebook, 1);
  if (encoding_size < 0 || block_size < 0 ||
      (encoding_size > 0 &&
       block_size > std::numeric_limits<int>::max() / encoding_size)) {
    TfLiteOpaqueContextReportError(
        context, "Invalid or overflowing output embedding size (%d * %d).",
        encoding_size, block_size);
    return kTfLiteError;
  }

  TfLiteIntArray* output_size = TfLiteIntArrayCreate(2);
  if (output_size == nullptr) {
    TfLiteOpaqueContextReportError(context,
                                   "Failed to allocate output size array.");
    return kTfLiteError;
  }
  output_size->data[0] = 1;
  output_size->data[1] = encoding_size * block_size;

  return TfLiteOpaqueContextResizeTensor(context, output, output_size);
}

// This is the core method that generates the aggregated embedding from the
// given input, encoding table and codebook tensors.
TfLiteStatus GetEmbedding(TfLiteOpaqueContext* context,
                          const TfLiteOpaqueTensor* input,
                          const TfLiteOpaqueTensor* encoding_table,
                          const TfLiteOpaqueTensor* codebook,
                          TfLiteOpaqueTensor* output) {
  if (TfLiteOpaqueTensorNumDims(input) != 2 ||
      TfLiteOpaqueTensorNumDims(encoding_table) != 2 ||
      TfLiteOpaqueTensorNumDims(codebook) != 2 ||
      TfLiteOpaqueTensorNumDims(output) != 2) {
    TfLiteOpaqueContextReportError(context, "All tensors must be 2D.");
    return kTfLiteError;
  }
  const int vocab_size = TfLiteOpaqueTensorDim(encoding_table, 0);
  const int input_encoding_size = TfLiteOpaqueTensorDim(encoding_table, 1);
  const int codebook_size = TfLiteOpaqueTensorDim(codebook, 0);
  const int block_size = TfLiteOpaqueTensorDim(codebook, 1);
  const int num_tokens = TfLiteOpaqueTensorDim(input, 1);
  if (vocab_size < 0 || input_encoding_size < 0 || codebook_size < 0 ||
      block_size < 0 || num_tokens < 0 ||
      (input_encoding_size > 0 &&
       block_size > std::numeric_limits<int>::max() / input_encoding_size)) {
    TfLiteOpaqueContextReportError(context,
                                   "Invalid tensor dimensions in Eval.");
    return kTfLiteError;
  }
  const int output_embedding_size = input_encoding_size * block_size;
  if (TfLiteOpaqueTensorDim(output, 0) != 1 ||
      TfLiteOpaqueTensorDim(output, 1) != output_embedding_size) {
    TfLiteOpaqueContextReportError(context,
                                   "Output tensor shape mismatch in Eval.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorByteSize(input) / sizeof(int32_t) <
          static_cast<size_t>(num_tokens) ||
      TfLiteOpaqueTensorByteSize(encoding_table) / sizeof(uint8_t) <
          static_cast<size_t>(vocab_size) * input_encoding_size ||
      TfLiteOpaqueTensorByteSize(codebook) / sizeof(float) <
          static_cast<size_t>(codebook_size) * block_size ||
      TfLiteOpaqueTensorByteSize(output) / sizeof(float) <
          static_cast<size_t>(output_embedding_size)) {
    TfLiteOpaqueContextReportError(
        context, "Tensor buffer size is smaller than tensor shape.");
    return kTfLiteError;
  }

  const auto* input_data =
      static_cast<const int32_t*>(TfLiteOpaqueTensorData(input));
  const auto* encoding_table_data =
      static_cast<const uint8_t*>(TfLiteOpaqueTensorData(encoding_table));
  const auto* codebook_data =
      static_cast<const float*>(TfLiteOpaqueTensorData(codebook));
  auto* data = static_cast<float*>(TfLiteOpaqueTensorData(output));
  if ((num_tokens > 0 && input_data == nullptr) ||
      (vocab_size > 0 && input_encoding_size > 0 &&
       encoding_table_data == nullptr) ||
      (codebook_size > 0 && block_size > 0 && codebook_data == nullptr) ||
      (output_embedding_size > 0 && data == nullptr)) {
    TfLiteOpaqueContextReportError(context, "Tensor data is null.");
    return kTfLiteError;
  }

  int num_embeddings = 0;
  std::vector<float> final_embedding(output_embedding_size, 0.0);
  for (int token_idx = 0; token_idx < num_tokens; token_idx++) {
    const int32_t token = input_data[token_idx];
    if (token == 0) {
      break;
    }
    if (token < 0 || token >= vocab_size) {
      TfLiteOpaqueContextReportError(
          context, "Token index %d out of bounds [0, %d).", token, vocab_size);
      return kTfLiteError;
    }
    ++num_embeddings;

    for (int encoding_dim_idx = 0; encoding_dim_idx < input_encoding_size;
         encoding_dim_idx++) {
      const int codebook_idx =
          encoding_table_data[static_cast<size_t>(token) * input_encoding_size +
                              encoding_dim_idx];
      if (codebook_idx < 0 || codebook_idx >= codebook_size) {
        TfLiteOpaqueContextReportError(
            context, "Codebook index %d out of bounds [0, %d).", codebook_idx,
            codebook_size);
        return kTfLiteError;
      }
      for (int block_offset = 0; block_offset < block_size; block_offset++) {
        final_embedding[static_cast<size_t>(encoding_dim_idx) * block_size +
                        block_offset] +=
            codebook_data[static_cast<size_t>(codebook_idx) * block_size +
                          block_offset];
      }
    }
  }

  // Compute the mean of the embeddings.
  for (int embed_dim_idx = 0; embed_dim_idx < output_embedding_size;
       embed_dim_idx++) {
    data[embed_dim_idx] =
        final_embedding[embed_dim_idx] / (std::max(num_embeddings, 1));
  }
  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kInputMessage);
  const TfLiteOpaqueTensor* encoding_table =
      TfLiteOpaqueNodeGetInput(context, node, kEncodingTable);
  const TfLiteOpaqueTensor* codebook =
      TfLiteOpaqueNodeGetInput(context, node, kCodebook);
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputLabel);
  if (input == nullptr || encoding_table == nullptr || codebook == nullptr ||
      output == nullptr) {
    TfLiteOpaqueContextReportError(context, "Tensor is null.");
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorNumDims(input) != 2) {
    TfLiteOpaqueContextReportError(context, "Input tensor must be 2D.");
    return kTfLiteError;
  }

  // Sanity checks on the input.
  const int batch_size = TfLiteOpaqueTensorDim(input, 0);
  if (batch_size != 1) {
    TfLiteOpaqueContextReportError(context, "`batch_size` must be == 1.");
    return kTfLiteError;
  }

  // Compute the output embedding.
  return GetEmbedding(context, input, encoding_table, codebook, output);
}

}  // namespace kmeans_embedding_lookup_op

TfLiteRegistration* Register_KmeansEmbeddingLookup() {
  static TfLiteRegistration r = []() {
    TfLiteRegistration reg = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "KmeansEmbeddingLookup",
                             /*version=*/1, /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, kmeans_embedding_lookup_op::Prepare);
    TfLiteOperatorSetInvokeWithData(op, kmeans_embedding_lookup_op::Eval);
    reg.registration_external = op;
    return reg;
  }();
  return &r;
}

}  // namespace mediapipe::tflite_operations
