/* Copyright 2022 The MediaPipe Authors.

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

#ifndef MEDIAPIPE_TASKS_CC_TEXT_TOKENIZERS_SENTENCEPIECE_TOKENIZER_H_
#define MEDIAPIPE_TASKS_CC_TEXT_TOKENIZERS_SENTENCEPIECE_TOKENIZER_H_

#include <cstddef>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"       // from @com_google_absl
#include "absl/status/statusor.h"      // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mediapipe/framework/port/logging.h"
#include "mediapipe/tasks/cc/text/tokenizers/tokenizer.h"
#include "sentencepiece/lite/sentencepiece_lite.h"  // from @com_google_sentencepiece
#include "sentencepiece/lite/sentencepiece_model_converters.h"  // from @com_google_sentencepiece
#include "sentencepiece/src/sentencepiece_model.pb.h"  // from @com_google_sentencepiece

namespace mediapipe {
namespace tasks {
namespace text {
namespace tokenizers {

// SentencePiece tokenizer. Initialized with a model file.
class SentencePieceTokenizer : public Tokenizer {
 public:
  // Initialize the SentencePiece tokenizer from model file path.
  // TODO: Consider memory-mapping (mmap) the model file instead of
  // reading it via std::ifstream to enable zero-copy initialization when using
  // FlatBuffers (.spm.fb) models.
  explicit SentencePieceTokenizer(const std::string& path_to_model) {
    std::ifstream model_file(path_to_model, std::ios::binary);
    ABSL_CHECK(model_file.good()) << "Failed to open " << path_to_model;
    std::string content((std::istreambuf_iterator<char>(model_file)),
                        std::istreambuf_iterator<char>());
    InitializeFromBuffer(content.data(), content.size());
  }

  explicit SentencePieceTokenizer(const char* spmodel_buffer_data,
                                  size_t spmodel_buffer_size) {
    InitializeFromBuffer(spmodel_buffer_data, spmodel_buffer_size);
  }

  // Perform tokenization, return tokenized results.
  TokenizerResult Tokenize(const std::string& input) override {
    TokenizerResult result;
    std::string normalized_buf;
    std::string_view normalized = input;
    if (!sp_->CanSkipNormalization(input)) {
      const auto norm_status = sp_->Normalize(input, &normalized_buf);
      ABSL_CHECK(norm_status == sentencepiece::lite::StatusCode::kOk)
          << static_cast<int>(norm_status);
      normalized = normalized_buf;
    }
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    const auto status = sp_->EncodeNormalized(normalized, &ids, &pieces);
    ABSL_CHECK(status == sentencepiece::lite::StatusCode::kOk)
        << static_cast<int>(status);
    const int unk_id = sp_->unk_id();
    result.subwords.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      const std::string_view piece =
          (ids[i] == unk_id) ? pieces[i] : sp_->IdToPiece(ids[i]);
      result.subwords.emplace_back(piece.data(), piece.size());
    }
    return result;
  }

  // Encode to token-ids
  void Encode(const std::string& input, std::vector<int>* ids) const {
    const auto status = sp_->Encode(input, ids);
    ABSL_CHECK(status == sentencepiece::lite::StatusCode::kOk)
        << static_cast<int>(status);
  }

  // Find the id of a string token.
  bool LookupId(absl::string_view key, int* result) const override {
    *result = sp_->PieceToId(key);
    return true;
  }

  // Find the string token of an id.
  bool LookupWord(int vocab_id, absl::string_view* result) const override {
    *result = sp_->IdToPiece(vocab_id);
    return true;
  }

  int bos_id() const { return sp_->bos_id(); }
  int eos_id() const { return sp_->eos_id(); }
  int pad_id() const { return sp_->pad_id(); }

 private:
  void InitializeFromBuffer(const char* spmodel_buffer_data,
                            size_t spmodel_buffer_size) {
    const absl::string_view buffer(spmodel_buffer_data, spmodel_buffer_size);
    std::unique_ptr<sentencepiece::lite::SentencePieceLiteProcessor> sp;
    std::string fb_error;
    sentencepiece::ModelProto model_proto;
    if (model_proto.ParseFromString(buffer)) {
      if (absl::StatusOr<std::string> fb_model =
              sentencepiece::lite::ToFlatbuffer(model_proto);
          fb_model.ok()) {
        sp = std::make_unique<sentencepiece::lite::SentencePieceLiteProcessor>(
            std::make_shared<std::string>(std::move(*fb_model)));
      } else {
        fb_error = fb_model.status().ToString();
      }
    }
    if (!sp) {
      sp = std::make_unique<sentencepiece::lite::SentencePieceLiteProcessor>(
          std::make_shared<std::string>(buffer));
    }
    ABSL_CHECK(sp->status() == sentencepiece::lite::StatusCode::kOk)
        << "Failed to load SentencePiece model (status="
        << static_cast<int>(sp->status())
        << (fb_error.empty() ? "" : ", ToFlatbuffer: " + fb_error) << ")";
    sp_ = std::move(sp);
  }

  std::unique_ptr<sentencepiece::lite::SentencePieceLiteProcessor> sp_;
};

}  // namespace tokenizers
}  // namespace text
}  // namespace tasks
}  // namespace mediapipe

#endif  // MEDIAPIPE_TASKS_CC_TEXT_TOKENIZERS_SENTENCEPIECE_TOKENIZER_H_
