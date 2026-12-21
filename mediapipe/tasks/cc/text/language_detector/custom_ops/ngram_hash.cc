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

#include "mediapipe/tasks/cc/text/language_detector/custom_ops/ngram_hash.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "mediapipe/tasks/cc/text/language_detector/custom_ops/utils/hash/murmur.h"
#include "mediapipe/tasks/cc/text/language_detector/custom_ops/utils/ngram_hash_ops_utils.h"
#include "tflite/builtin_ops.h"     // from @litert
#include "tflite/c/c_api_opaque.h"  // from @litert
#include "tflite/c/c_api_types.h"   // from @litert
#include "tflite/c/common.h"        // from @litert

namespace mediapipe::tflite_operations {

namespace ngram_op {

namespace {

using ::flexbuffers::GetRoot;
using ::flexbuffers::Map;
using ::flexbuffers::TypedVector;
using ::mediapipe::tasks::text::language_detector::custom_ops::
    kMaxTokenizeInputLength;
using ::mediapipe::tasks::text::language_detector::custom_ops::
    LowercaseUnicodeStr;
using ::mediapipe::tasks::text::language_detector::custom_ops::Tokenize;
using ::mediapipe::tasks::text::language_detector::custom_ops::TokenizedOutput;
using ::mediapipe::tasks::text::language_detector::custom_ops::hash::
    MurmurHash64WithSeed;

constexpr int kInputMessage = 0;
constexpr int kOutputLabel = 0;
constexpr int kDefaultMaxSplits = 128;

// This op takes in a string, finds the character ngrams for it and then
// maps each of these ngrams to an index using the specified vocabulary sizes.

// Input(s):
// - input: Input string.
// - seeds: Seed for the random number generator.
// - ngram_lengths: Lengths of each of the ngrams. For example [1, 2, 3] would
//   be interpreted as generating unigrams, bigrams, and trigrams.
// - vocab_sizes: Size of the vocabulary for each of the ngram features
//   respectively. The op would generate vocab ids to be less than or equal to
//   the vocab size. The index 0 implies an invalid ngram.
// - max_splits: Maximum number of tokens in the output. If this is unset, the
//   limit is `kDefaultMaxSplits`.
// - lower_case_input: If this is set to true, the input string would be
//   lower-cased before any processing.

// Output(s):
// - output: A tensor of size [number of ngrams, number of tokens + 2],
//   where 2 tokens are reserved for the padding. If `max_splits` is set, this
//   length is <= max_splits, otherwise it is <= `kDefaultMaxSplits`.

// Helper class used for pre-processing the input.
class NGramHashParams {
 public:
  NGramHashParams(const uint64_t seed, const std::vector<int>& ngram_lengths,
                  const std::vector<int>& vocab_sizes, int max_splits,
                  bool lower_case_input)
      : seed_(seed),
        ngram_lengths_(ngram_lengths),
        vocab_sizes_(vocab_sizes),
        max_splits_(max_splits),
        lower_case_input_(lower_case_input) {}

  TfLiteStatus PreprocessInput(const TfLiteOpaqueTensor* input_t,
                               TfLiteOpaqueContext* context) {
    if (input_t == nullptr || TfLiteOpaqueTensorByteSize(input_t) == 0) {
      TfLiteOpaqueContextReportError(context, "Empty input not supported.");
      return kTfLiteError;
    }

    // Do sanity checks on the input.
    if (ngram_lengths_.empty()) {
      TfLiteOpaqueContextReportError(context,
                                     "`ngram_lengths` must be non-empty.");
      return kTfLiteError;
    }

    if (vocab_sizes_.empty()) {
      TfLiteOpaqueContextReportError(context,
                                     "`vocab_sizes` must be non-empty.");
      return kTfLiteError;
    }

    if (ngram_lengths_.size() != vocab_sizes_.size()) {
      TfLiteOpaqueContextReportError(
          context,
          "Sizes of `ngram_lengths` and `vocab_sizes` must be the same.");
      return kTfLiteError;
    }

    if (max_splits_ <= 0) {
      TfLiteOpaqueContextReportError(context, "`max_splits` must be > 0.");
      return kTfLiteError;
    }

    if (TfLiteOpaqueTensorType(input_t) != kTfLiteString) {
      TfLiteOpaqueContextReportError(context,
                                     "Input tensor must have type string.");
      return kTfLiteError;
    }
    const auto* raw_input =
        static_cast<const uint8_t*>(TfLiteOpaqueTensorData(input_t));
    const size_t input_byte_size = TfLiteOpaqueTensorByteSize(input_t);
    if (raw_input == nullptr || input_byte_size < 2 * sizeof(int32_t)) {
      TfLiteOpaqueContextReportError(
          context, "Input tensor buffer is null or undersized.");
      return kTfLiteError;
    }
    const int num_strings = TfLiteOpaqueTensorGetStringCount(input_t);
    if (num_strings <= 0 || static_cast<size_t>(num_strings) >
                                (input_byte_size / sizeof(int32_t)) - 2) {
      TfLiteOpaqueContextReportError(
          context, "Input tensor string count is invalid or exceeds buffer.");
      return kTfLiteError;
    }
    const size_t header_bytes =
        (static_cast<size_t>(num_strings) + 2) * sizeof(int32_t);
    int32_t str_start = 0;
    int32_t str_end = 0;
    std::memcpy(&str_start, raw_input + sizeof(int32_t), sizeof(int32_t));
    std::memcpy(&str_end, raw_input + 2 * sizeof(int32_t), sizeof(int32_t));
    if (str_start < 0 || str_end < str_start ||
        static_cast<size_t>(str_start) < header_bytes ||
        static_cast<size_t>(str_end) > input_byte_size) {
      TfLiteOpaqueContextReportError(
          context, "Input tensor string offsets are out of bounds.");
      return kTfLiteError;
    }

    // Obtain and tokenize the input.
    const char* input_str = nullptr;
    int input_len = 0;
    if (TfLiteOpaqueTensorGetString(input_t, /*index=*/0, &input_str,
                                    &input_len) != kTfLiteOk ||
        input_len < 0 || (input_len > 0 && input_str == nullptr)) {
      TfLiteOpaqueContextReportError(context,
                                     "Failed to read string from input.");
      return kTfLiteError;
    }
    const char* safe_input_str = input_len == 0 ? "" : input_str;
    if (lower_case_input_) {
      std::string lower_cased_str;
      LowercaseUnicodeStr(safe_input_str, input_len, &lower_cased_str);
      if (lower_cased_str.size() > kMaxTokenizeInputLength) {
        TfLiteOpaqueContextReportError(context,
                                       "Lowercased input exceeds max length.");
        return kTfLiteError;
      }

      tokenized_output_ =
          Tokenize(lower_cased_str.data(),
                   static_cast<int>(lower_cased_str.size()), max_splits_,
                   /*exclude_nonalphaspace_tokens=*/true);
    } else {
      tokenized_output_ = Tokenize(safe_input_str, input_len, max_splits_,
                                   /*exclude_nonalphaspace_tokens=*/true);
    }
    return kTfLiteOk;
  }
  uint64_t GetSeed() const { return seed_; }

  int GetNumTokens() const { return tokenized_output_.tokens.size(); }

  int GetNumNGrams() const { return ngram_lengths_.size(); }

  std::vector<int> GetNGramLengths() const { return ngram_lengths_; }

  std::vector<int> GetVocabSizes() const { return vocab_sizes_; }

  const TokenizedOutput& GetTokenizedOutput() const {
    return tokenized_output_;
  }

  TokenizedOutput tokenized_output_;

 private:
  const uint64_t seed_;
  std::vector<int> ngram_lengths_;
  std::vector<int> vocab_sizes_;
  const int max_splits_;
  const bool lower_case_input_;
};

// Convert the TypedVector into a regular std::vector.
std::vector<int> GetIntVector(TypedVector typed_vec) {
  std::vector<int> vec(typed_vec.size());
  for (int j = 0; j < typed_vec.size(); j++) {
    vec[j] = typed_vec[j].AsInt32();
  }
  return vec;
}

void GetNGramHashIndices(NGramHashParams* params, int32_t* data) {
  const int max_unicode_length = params->GetNumTokens();
  const auto ngram_lengths = params->GetNGramLengths();
  const auto vocab_sizes = params->GetVocabSizes();
  const auto& tokenized_output = params->GetTokenizedOutput();
  const auto seed = params->GetSeed();

  // Compute for each ngram.
  for (int ngram = 0; ngram < ngram_lengths.size(); ngram++) {
    const int vocab_size = vocab_sizes[ngram];
    const int ngram_length = ngram_lengths[ngram];

    // Compute for each token within the input.
    for (int start = 0; start < tokenized_output.tokens.size(); start++) {
      // Compute the number of bytes for the ngram starting at the given
      // token.
      int num_bytes = 0;
      for (int i = start;
           i < tokenized_output.tokens.size() && (i - start) < ngram_length;
           i++) {
        num_bytes += tokenized_output.tokens[i].second;
      }

      // Compute the hash for the ngram starting at the token.
      const auto str_hash = MurmurHash64WithSeed(
          tokenized_output.str.c_str() + tokenized_output.tokens[start].first,
          num_bytes, seed);

      // Map the hash to an index in the vocab.
      data[ngram * max_unicode_length + start] = (str_hash % vocab_size) + 1;
    }
  }
}

}  // namespace

void* Init(void* /*user_data*/, TfLiteOpaqueContext* context,
           const char* buffer, size_t length) {
  if (buffer == nullptr || length == 0) {
    TfLiteOpaqueContextReportError(context, "NGramHash custom options empty.");
    return nullptr;
  }
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  std::vector<uint8_t> reuse_tracker;
  if (!flexbuffers::VerifyBuffer(buffer_t, length, &reuse_tracker)) {
    TfLiteOpaqueContextReportError(
        context, "NGramHash custom options FlexBuffer is invalid.");
    return nullptr;
  }
  const flexbuffers::Reference root = GetRoot(buffer_t, length);
  if (!root.IsMap()) {
    TfLiteOpaqueContextReportError(
        context, "NGramHash custom options root is not a map.");
    return nullptr;
  }
  const Map m = root.AsMap();
  if (!m["ngram_lengths"].IsTypedVector() ||
      !m["vocab_sizes"].IsTypedVector()) {
    TfLiteOpaqueContextReportError(
        context, "NGramHash ngram_lengths/vocab_sizes must be typed vectors.");
    return nullptr;
  }

  const uint64_t seed = m["seed"].AsUInt64();
  const std::vector<int> ngram_lengths =
      GetIntVector(m["ngram_lengths"].AsTypedVector());
  for (const int ngram_length : ngram_lengths) {
    if (ngram_length <= 0) {
      TfLiteOpaqueContextReportError(context,
                                     "NGramHash ngram_lengths must be > 0.");
      return nullptr;
    }
  }
  const std::vector<int> vocab_sizes =
      GetIntVector(m["vocab_sizes"].AsTypedVector());
  for (const int vocab_size : vocab_sizes) {
    if (vocab_size <= 0) {
      TfLiteOpaqueContextReportError(context,
                                     "NGramHash vocab_sizes must be > 0.");
      return nullptr;
    }
  }
  const int max_splits =
      m["max_splits"].IsNull() ? kDefaultMaxSplits : m["max_splits"].AsInt32();
  const bool lowercase_input =
      m["lowercase_input"].IsNull() ? true : m["lowercase_input"].AsBool();

  return new NGramHashParams(seed, ngram_lengths, vocab_sizes, max_splits,
                             lowercase_input);
}

void Free(void* /*user_data*/, TfLiteOpaqueContext* context, void* buffer) {
  delete reinterpret_cast<NGramHashParams*>(buffer);
}

TfLiteStatus Resize(void* /*user_data*/, TfLiteOpaqueContext* context,
                    TfLiteOpaqueNode* node) {
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputLabel);
  if (output == nullptr) {
    TfLiteOpaqueContextReportError(context, "Output tensor is null.");
    return kTfLiteError;
  }
  TfLiteOpaqueTensorSetAllocationTypeToDynamic(output);
  return kTfLiteOk;
}

TfLiteStatus Eval(void* /*user_data*/, TfLiteOpaqueContext* context,
                  TfLiteOpaqueNode* node) {
  NGramHashParams* params =
      reinterpret_cast<NGramHashParams*>(TfLiteOpaqueNodeGetUserData(node));
  if (params == nullptr) {
    TfLiteOpaqueContextReportError(context,
                                   "NGramHash params are not initialized.");
    return kTfLiteError;
  }
  const TfLiteStatus preprocess_status = params->PreprocessInput(
      TfLiteOpaqueNodeGetInput(context, node, kInputMessage), context);
  if (preprocess_status != kTfLiteOk) {
    return preprocess_status;
  }

  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputLabel);
  if (output == nullptr) {
    TfLiteOpaqueContextReportError(context, "Output tensor is null.");
    return kTfLiteError;
  }
  if (TfLiteOpaqueTensorGetAllocationType(output) == kTfLiteDynamic) {
    TfLiteIntArray* output_size = TfLiteIntArrayCreate(3);
    if (output_size == nullptr) {
      TfLiteOpaqueContextReportError(context,
                                     "Failed to allocate output size array.");
      return kTfLiteError;
    }
    output_size->data[0] = 1;
    output_size->data[1] = params->GetNumNGrams();
    output_size->data[2] = params->GetNumTokens();
    const TfLiteStatus resize_status =
        TfLiteOpaqueContextResizeTensor(context, output, output_size);
    if (resize_status != kTfLiteOk) {
      return resize_status;
    }
  } else {
    TfLiteOpaqueContextReportError(context, "Output must by dynamic.");
    return kTfLiteError;
  }

  if (TfLiteOpaqueTensorType(output) == kTfLiteInt32) {
    auto* output_data = static_cast<int32_t*>(TfLiteOpaqueTensorData(output));
    const size_t total_elements = static_cast<size_t>(params->GetNumNGrams()) *
                                  static_cast<size_t>(params->GetNumTokens());
    if (total_elements > 0 &&
        (output_data == nullptr ||
         TfLiteOpaqueTensorByteSize(output) / sizeof(int32_t) <
             total_elements)) {
      TfLiteOpaqueContextReportError(context, "Output buffer is invalid.");
      return kTfLiteError;
    }
    GetNGramHashIndices(params, output_data);
  } else {
    TfLiteOpaqueContextReportError(context, "Output type must be Int32.");
    return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace ngram_op

TfLiteRegistration* Register_NGRAM_HASH() {
  static TfLiteRegistration r = []() {
    TfLiteRegistration reg = {};
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, "NGramHash", /*version=*/1,
                             /*user_data=*/nullptr);
    TfLiteOperatorSetInitWithData(op, ngram_op::Init);
    TfLiteOperatorSetFreeWithData(op, ngram_op::Free);
    TfLiteOperatorSetPrepareWithData(op, ngram_op::Resize);
    TfLiteOperatorSetInvokeWithData(op, ngram_op::Eval);
    reg.registration_external = op;
    return reg;
  }();
  return &r;
}

}  // namespace mediapipe::tflite_operations
