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

#include "mediapipe/tasks/cc/text/custom_ops/sentencepiece/sentencepiece_tokenizer_tflite.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/strings/match.h"        // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"      // from @flatbuffers
#include "mediapipe/tasks/cc/text/custom_ops/sentencepiece/encoder_config_generated.h"
#include "mediapipe/tasks/cc/text/custom_ops/sentencepiece/optimized_encoder.h"
#include "tflite/builtin_ops.h"     // from @litert
#include "tflite/c/c_api_opaque.h"  // from @litert
#include "tflite/c/c_api_types.h"   // from @litert
#include "tflite/c/common.h"        // from @litert

namespace mediapipe::tflite_operations {
namespace sentencepiece::tokenizer {
namespace {

constexpr int kSPModelIndex = 0;
constexpr int kInputIndex = 1;
constexpr int kAddBOSInput = 4;
constexpr int kAddEOSInput = 5;
constexpr int kReverseInput = 6;

constexpr int kOutputValuesInd = 0;
constexpr int kOutputSplitsInd = 1;

TfLiteIntArray* CreateSizeArray(const std::initializer_list<int>& sizes) {
  TfLiteIntArray* array_size = TfLiteIntArrayCreate(sizes.size());
  if (array_size == nullptr) {
    return nullptr;
  }
  int index = 0;
  for (const int size : sizes) {
    array_size->data[index++] = size;
  }
  return array_size;
}

bool ValidateEncoderConfig(TfLiteOpaqueContext* context,
                           const EncoderConfig* config) {
  if (config == nullptr || config->pieces() == nullptr ||
      config->pieces()->nodes() == nullptr ||
      config->pieces_scores() == nullptr) {
    TfLiteOpaqueContextReportError(
        context, "Sentencepiece EncoderConfig is missing pieces or scores.");
    return false;
  }
  const auto* piece_nodes = config->pieces()->nodes();
  const size_t num_scores = config->pieces_scores()->size();
  for (uint32_t i = 0; i < piece_nodes->size(); ++i) {
    const uint32_t node = piece_nodes->Get(i);
    if ((node & 0x100) == 0) {
      continue;
    }
    const uint32_t offset = (node >> 10) << ((node & 0x200) >> 6);
    const uint32_t leaf_pos = i ^ offset;
    if (leaf_pos < piece_nodes->size()) {
      const uint32_t piece_id = piece_nodes->Get(leaf_pos) & 0x7fffffff;
      if (piece_id >= num_scores) {
        TfLiteOpaqueContextReportError(
            context, "Sentencepiece piece id %u out of bounds [0, %zu).",
            piece_id, num_scores);
        return false;
      }
    }
  }
  if (config->normalized_prefixes() != nullptr &&
      config->normalized_replacements() != nullptr) {
    const auto* norm_nodes = config->normalized_prefixes()->nodes();
    const auto* replacements = config->normalized_replacements();
    if (norm_nodes == nullptr) {
      TfLiteOpaqueContextReportError(
          context, "Sentencepiece normalized_prefixes trie has null nodes.");
      return false;
    }
    const size_t repl_size = replacements->size();
    const auto* repl_data = reinterpret_cast<const char*>(replacements->data());
    for (uint32_t i = 0; i < norm_nodes->size(); ++i) {
      const uint32_t node = norm_nodes->Get(i);
      if ((node & 0x100) == 0) {
        continue;
      }
      const uint32_t offset = (node >> 10) << ((node & 0x200) >> 6);
      const uint32_t leaf_pos = i ^ offset;
      if (leaf_pos < norm_nodes->size()) {
        const uint32_t repl_offset = norm_nodes->Get(leaf_pos) & 0x7fffffff;
        if (repl_offset >= repl_size || repl_data == nullptr ||
            !absl::StrContains(absl::string_view(repl_data + repl_offset,
                                                 repl_size - repl_offset),
                               '\0')) {
          TfLiteOpaqueContextReportError(
              context,
              "Sentencepiece replacement offset %u out of bounds or "
              "unterminated.",
              repl_offset);
          return false;
        }
      }
    }
  }
  return true;
}

std::optional<int> ValidateStringTensor(TfLiteOpaqueContext* context,
                                        const TfLiteOpaqueTensor* tensor) {
  if (TfLiteOpaqueTensorType(tensor) != kTfLiteString) {
    TfLiteOpaqueContextReportError(context,
                                   "Input text tensor must have type string.");
    return std::nullopt;
  }
  const auto* raw = static_cast<const uint8_t*>(TfLiteOpaqueTensorData(tensor));
  const size_t byte_size = TfLiteOpaqueTensorByteSize(tensor);
  if (raw == nullptr || byte_size < sizeof(int32_t)) {
    TfLiteOpaqueContextReportError(
        context, "Input text tensor buffer is null or undersized.");
    return std::nullopt;
  }
  const int num_strings = TfLiteOpaqueTensorGetStringCount(tensor);
  if (num_strings < 0) {
    TfLiteOpaqueContextReportError(
        context, "Failed to read string count from input text tensor.");
    return std::nullopt;
  }
  if (num_strings == 0) {
    return 0;
  }
  if (byte_size < 2 * sizeof(int32_t) ||
      static_cast<size_t>(num_strings) > (byte_size / sizeof(int32_t)) - 2) {
    TfLiteOpaqueContextReportError(
        context, "Input text tensor string count exceeds buffer size.");
    return std::nullopt;
  }
  const size_t header_bytes =
      (static_cast<size_t>(num_strings) + 2) * sizeof(int32_t);
  for (int i = 0; i < num_strings; ++i) {
    int32_t start = 0;
    int32_t end = 0;
    std::memcpy(&start, raw + (static_cast<size_t>(i) + 1) * sizeof(int32_t),
                sizeof(int32_t));
    std::memcpy(&end, raw + (static_cast<size_t>(i) + 2) * sizeof(int32_t),
                sizeof(int32_t));
    if (start < 0 || end < start || static_cast<size_t>(start) < header_bytes ||
        static_cast<size_t>(end) > byte_size) {
      TfLiteOpaqueContextReportError(
          context, "Input text tensor string %d has out-of-bounds offsets.", i);
      return std::nullopt;
    }
  }
  return num_strings;
}

std::optional<bool> ReadBoolScalar(TfLiteOpaqueContext* context,
                                   const TfLiteOpaqueTensor* tensor,
                                   const char* name) {
  if (TfLiteOpaqueTensorType(tensor) != kTfLiteBool) {
    TfLiteOpaqueContextReportError(context, "%s tensor must have type bool.",
                                   name);
    return std::nullopt;
  }
  const void* data = TfLiteOpaqueTensorData(tensor);
  if (data == nullptr || TfLiteOpaqueTensorByteSize(tensor) < sizeof(bool)) {
    TfLiteOpaqueContextReportError(context, "%s tensor data is missing.", name);
    return std::nullopt;
  }
  return static_cast<const bool*>(data)[0];
}
}  // namespace

// Initializes text encoder object from serialized parameters.
void* Initialize(void* /*user_data*/, TfLiteOpaqueContext* /*context*/,
                 const char* /*buffer*/, size_t /*length*/) {
  return nullptr;
}
void Free(void* /*user_data*/, TfLiteOpaqueContext* /*context*/,
          void* /*buffer*/) {}

TfLiteStatus Prepare(void* /*user_data*/, TfLiteOpaqueContext* context,
                     TfLiteOpaqueNode* node) {
  TfLiteOpaqueTensor* output_values =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputValuesInd);
  if (output_values == nullptr) {
    TfLiteOpaqueContextReportError(context, "Output values tensor is null.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorType(output_values) != kTfLiteInt32) {
    TfLiteOpaqueContextReportError(context,
                                   "Output values tensor must be int32.");
    return kTfLiteError;
  }
  TfLiteOpaqueTensorSetAllocationTypeToDynamic(output_values);

  TfLiteOpaqueTensor* output_splits =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSplitsInd);
  if (output_splits == nullptr) {
    TfLiteOpaqueContextReportError(context, "Output splits tensor is null.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorType(output_splits) != kTfLiteInt32) {
    TfLiteOpaqueContextReportError(context,
                                   "Output splits tensor must be int32.");
    return kTfLiteError;
  }
  TfLiteOpaqueTensorSetAllocationTypeToDynamic(output_splits);
  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  const TfLiteOpaqueTensor* model_tensor =
      TfLiteOpaqueNodeGetInput(context, node, kSPModelIndex);
  const TfLiteOpaqueTensor* input_text =
      TfLiteOpaqueNodeGetInput(context, node, kInputIndex);
  const TfLiteOpaqueTensor* add_bos_tensor =
      TfLiteOpaqueNodeGetInput(context, node, kAddBOSInput);
  const TfLiteOpaqueTensor* add_eos_tensor =
      TfLiteOpaqueNodeGetInput(context, node, kAddEOSInput);
  const TfLiteOpaqueTensor* reverse_tensor =
      TfLiteOpaqueNodeGetInput(context, node, kReverseInput);
  if (model_tensor == nullptr || input_text == nullptr ||
      add_bos_tensor == nullptr || add_eos_tensor == nullptr ||
      reverse_tensor == nullptr) {
    TfLiteOpaqueContextReportError(context, "Input tensor is null.");
    return kTfLiteError;
  }

  const void* model_buffer_data = TfLiteOpaqueTensorData(model_tensor);
  const size_t model_buffer_size = TfLiteOpaqueTensorByteSize(model_tensor);
  if (model_buffer_data == nullptr || model_buffer_size == 0) {
    TfLiteOpaqueContextReportError(context,
                                   "Sentencepiece model buffer is empty.");
    return kTfLiteError;
  }
  flatbuffers::Verifier verifier(static_cast<const uint8_t*>(model_buffer_data),
                                 model_buffer_size);
  if (!VerifyEncoderConfigBuffer(verifier) ||
      !ValidateEncoderConfig(context, GetEncoderConfig(model_buffer_data))) {
    TfLiteOpaqueContextReportError(
        context, "Sentencepiece model buffer is not a valid EncoderConfig.");
    return kTfLiteError;
  }

  const std::optional<bool> add_bos =
      ReadBoolScalar(context, add_bos_tensor, "add_bos");
  const std::optional<bool> add_eos =
      ReadBoolScalar(context, add_eos_tensor, "add_eos");
  const std::optional<bool> reverse =
      ReadBoolScalar(context, reverse_tensor, "reverse");
  if (!add_bos.has_value() || !add_eos.has_value() || !reverse.has_value()) {
    return kTfLiteError;
  }

  const std::optional<int> num_strings =
      ValidateStringTensor(context, input_text);
  if (!num_strings.has_value()) {
    return kTfLiteError;
  }

  std::vector<int32_t> encoded;
  std::vector<int32_t> splits;
  for (int i = 0; i < *num_strings; ++i) {
    const char* str = nullptr;
    int len = 0;
    if (TfLiteOpaqueTensorGetString(input_text, i, &str, &len) != kTfLiteOk ||
        len < 0 || (len > 0 && str == nullptr)) {
      TfLiteOpaqueContextReportError(context,
                                     "Failed to read input string tensor.");
      return kTfLiteError;
    }
    const std::string input_str =
        len == 0 ? std::string() : std::string(str, len);
    const auto res = EncodeString(input_str, model_buffer_data, *add_bos,
                                  *add_eos, *reverse);
    if (res.type != EncoderResultType::SUCCESS) {
      TfLiteOpaqueContextReportError(context,
                                     "Sentencepiece conversion failed");
      return kTfLiteError;
    }
    absl::c_copy(res.codes, std::back_inserter(encoded));
    if (encoded.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      TfLiteOpaqueContextReportError(context, "Encoded output size overflow.");
      return kTfLiteError;
    }
    splits.emplace_back(static_cast<int32_t>(encoded.size()));
  }

  TfLiteOpaqueTensor* output_values =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputValuesInd);
  if (output_values == nullptr ||
      TfLiteOpaqueTensorType(output_values) != kTfLiteInt32) {
    TfLiteOpaqueContextReportError(
        context, "Output values tensor is null or not int32.");
    return kTfLiteError;
  }
  TfLiteIntArray* output_values_size =
      CreateSizeArray({static_cast<int>(encoded.size())});
  if (output_values_size == nullptr) {
    TfLiteOpaqueContextReportError(context,
                                   "Failed to allocate output values shape.");
    return kTfLiteError;
  }
  TfLiteStatus status = TfLiteOpaqueContextResizeTensor(context, output_values,
                                                        output_values_size);
  if (status != kTfLiteOk) {
    return status;
  }
  int32_t* output_values_flat =
      static_cast<int32_t*>(TfLiteOpaqueTensorData(output_values));
  if (!encoded.empty()) {
    if (output_values_flat == nullptr ||
        TfLiteOpaqueTensorByteSize(output_values) / sizeof(int32_t) <
            encoded.size()) {
      TfLiteOpaqueContextReportError(context,
                                     "Output values buffer is invalid.");
      return kTfLiteError;
    }
    absl::c_copy(encoded, output_values_flat);
  }

  TfLiteOpaqueTensor* output_splits =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputSplitsInd);
  if (output_splits == nullptr ||
      TfLiteOpaqueTensorType(output_splits) != kTfLiteInt32) {
    TfLiteOpaqueContextReportError(
        context, "Output splits tensor is null or not int32.");
    return kTfLiteError;
  }
  if (splits.size() >= static_cast<size_t>(std::numeric_limits<int>::max())) {
    TfLiteOpaqueContextReportError(context, "Output splits size overflow.");
    return kTfLiteError;
  }
  TfLiteIntArray* output_splits_size =
      CreateSizeArray({static_cast<int>(splits.size() + 1)});
  if (output_splits_size == nullptr) {
    TfLiteOpaqueContextReportError(context,
                                   "Failed to allocate output splits shape.");
    return kTfLiteError;
  }
  status = TfLiteOpaqueContextResizeTensor(context, output_splits,
                                           output_splits_size);
  if (status != kTfLiteOk) {
    return status;
  }
  int32_t* output_splits_flat =
      static_cast<int32_t*>(TfLiteOpaqueTensorData(output_splits));
  if (output_splits_flat == nullptr ||
      TfLiteOpaqueTensorByteSize(output_splits) / sizeof(int32_t) <
          splits.size() + 1) {
    TfLiteOpaqueContextReportError(context, "Output splits buffer is invalid.");
    return kTfLiteError;
  }
  *output_splits_flat = 0;
  absl::c_copy(splits, output_splits_flat + 1);
  return kTfLiteOk;
}
}  // namespace sentencepiece::tokenizer

TfLiteRegistration* Register_SENTENCEPIECE_TOKENIZER() {
  static TfLiteRegistration r = []() {
    TfLiteRegistration reg = {};
    TfLiteOperator* op = TfLiteOperatorCreate(
        kTfLiteBuiltinCustom, "TFSentencepieceTokenizeOp", /*version=*/1,
        /*user_data=*/nullptr);
    TfLiteOperatorSetInitWithData(op, sentencepiece::tokenizer::Initialize);
    TfLiteOperatorSetFreeWithData(op, sentencepiece::tokenizer::Free);
    TfLiteOperatorSetPrepareWithData(op, sentencepiece::tokenizer::Prepare);
    TfLiteOperatorSetInvokeWithData(op, sentencepiece::tokenizer::Eval);
    reg.registration_external = op;
    return reg;
  }();
  return &r;
}

}  // namespace mediapipe::tflite_operations
