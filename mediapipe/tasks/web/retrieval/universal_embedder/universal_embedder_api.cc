/* Copyright 2026 The MediaPipe Authors. All Rights Reserved.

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

#ifndef __EMSCRIPTEN__
#error "This is web-only code, but was built for a non-web target platform."
#endif  // __EMSCRIPTEN__

#include <emscripten.h>
#include <emscripten/bind.h>
#include <emscripten/em_macros.h>
#include <emscripten/val.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"        // from @com_google_absl
#include "absl/strings/str_cat.h"      // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mediapipe/tasks/cc/components/containers/embedding_result.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/retrieval/universal_embedder/universal_embedder.h"
#include "runtime/util/logging.h"  // from @litert_lm

namespace mediapipe::tasks::retrieval::universal_embedder {
namespace {

// Silences extensive internal LiteRT LM logging.
void DisableLiteRtLmLogging() {
  litert::lm::SetMinLogSeverity(litert::lm::LogSeverity::kSilent);
}

// Throws a JavaScript Error exception across the Wasm boundary.
[[noreturn]] void ReportAndThrowError(absl::string_view message) {
  emscripten::val::global("Error").new_(std::string(message)).throw_();
#if defined(__GNUC__) || defined(__clang__)
  __builtin_unreachable();
#endif
}

// Throws a JavaScript Error carrying the full status (code + message), since
// some LiteRT-LM failures have an empty message.
[[noreturn]] void ReportAndThrowStatus(const absl::Status& status) {
  ReportAndThrowError(
      status.ToString(absl::StatusToStringMode::kWithNoExtraData));
}

// Validates the opaque handle and casts it back to the UniversalEmbedder
// pointer.
UniversalEmbedder* GetEmbedderFromHandleOrThrow(intptr_t handle) {
  auto* embedder = reinterpret_cast<UniversalEmbedder*>(handle);
  if (!embedder) {
    ReportAndThrowError("Invalid or closed UniversalEmbedder handle.");
  }
  return embedder;
}

// Validates the opaque builder handle and casts it back to the Part vector.
std::vector<UniversalEmbedder::Part>* GetContentBuilderFromHandleOrThrow(
    intptr_t handle) {
  auto* parts = reinterpret_cast<std::vector<UniversalEmbedder::Part>*>(handle);
  if (!parts) {
    ReportAndThrowError("Invalid ContentBuilder handle.");
  }
  return parts;
}

// Converts C++ EmbeddingResult to a JavaScript Float32Array.
emscripten::val EmbeddingResultToJs(
    const components::containers::EmbeddingResult& result) {
  if (result.embeddings.empty()) {
    return emscripten::val::array();
  }
  const auto& vec = result.embeddings[0].float_embedding;
  return emscripten::val::global("Float32Array")
      .new_(emscripten::typed_memory_view(vec.size(), vec.data()));
}

// Extracts raw bytes from a JavaScript string or Uint8Array.
std::string ExtractBytesFromJs(emscripten::val bytes_val) {
  if (bytes_val.isString()) {
    return bytes_val.as<std::string>();
  }
  const size_t length = bytes_val["byteLength"].as<size_t>();
  if (length == 0) {
    return "";
  }
  std::string bytes;
  bytes.resize(length);
  emscripten::val memory_view = emscripten::val(emscripten::typed_memory_view(
      length, reinterpret_cast<uint8_t*>(bytes.data())));
  memory_view.call<void>("set", bytes_val);
  return bytes;
}

// Extracts float samples from a JavaScript array or Float32Array.
std::vector<float> ExtractFloatArrayFromJs(emscripten::val float_array_val) {
  if (float_array_val.isArray()) {
    return emscripten::vecFromJSArray<float>(float_array_val);
  }
  const size_t length = float_array_val["length"].as<size_t>();
  if (length == 0) {
    return {};
  }
  std::vector<float> float_samples(length);
  emscripten::val memory_view = emscripten::val(
      emscripten::typed_memory_view(length, float_samples.data()));
  memory_view.call<void>("set", float_array_val);
  return float_samples;
}

// Numeric delegate codes passed from `universal_embedder.ts`; they match
// `BaseOptions::Delegate` and must stay in sync with `DELEGATE_CPU` /
// `DELEGATE_GPU` there.
constexpr int kDelegateCpu = tasks::core::BaseOptions::CPU;
constexpr int kDelegateGpu = tasks::core::BaseOptions::GPU;

// Converts a numeric delegate code from JavaScript to a BaseOptions delegate.
tasks::core::BaseOptions::Delegate ParseDelegateOrThrow(
    int delegate, absl::string_view encoder_name) {
  switch (delegate) {
    case kDelegateCpu:
      return tasks::core::BaseOptions::CPU;
    case kDelegateGpu:
      return tasks::core::BaseOptions::GPU;
    default:
      ReportAndThrowError(
          absl::StrCat("Unsupported ", encoder_name, " delegate: ", delegate));
  }
}

}  // namespace

// Creates the native UniversalEmbedder instance and returns its pointer as an
// opaque handle.
intptr_t CreateUniversalEmbedder(const std::string& model_path,
                                 bool l2_normalize, int max_input_length,
                                 int vision_tokens_per_image,
                                 int activation_data_type, int text_delegate,
                                 int vision_delegate, int audio_delegate) {
  DisableLiteRtLmLogging();
  auto options = std::make_unique<UniversalEmbedderOptions>();
  options->base_options.model_asset_path = model_path;
  // JavaScript resolves `baseOptions.delegate` into one delegate per encoder,
  // so all three are set explicitly; `base_options.delegate` is only the
  // fallback for unset per-encoder delegates.
  options->text_delegate = ParseDelegateOrThrow(text_delegate, "text");
  options->vision_delegate = ParseDelegateOrThrow(vision_delegate, "vision");
  options->audio_delegate = ParseDelegateOrThrow(audio_delegate, "audio");
  options->base_options.delegate = *options->text_delegate;
  options->l2_normalize = l2_normalize;
  if (max_input_length > 0) {
    options->max_input_length = max_input_length;
  }
  options->vision_tokens_per_image =
      vision_tokens_per_image > 0 ? vision_tokens_per_image : 70;
  switch (activation_data_type) {
    case 0:
      // Default: do not set activation_data_type.
      break;
    case 1:
      options->activation_data_type = ActivationDataType::FLOAT32;
      break;
    case 2:
      options->activation_data_type = ActivationDataType::FLOAT16;
      break;
    case 3:
      options->activation_data_type = ActivationDataType::INT16;
      break;
    case 4:
      options->activation_data_type = ActivationDataType::INT8;
      break;
    default:
      ReportAndThrowError(absl::StrCat("Unsupported activation data type: ",
                                       activation_data_type));
  }

  auto embedder_or = UniversalEmbedder::Create(std::move(options));
  if (!embedder_or.ok()) {
    ReportAndThrowStatus(embedder_or.status());
  }
  return reinterpret_cast<intptr_t>(embedder_or.value().release());
}

emscripten::val UniversalEmbedderEmbedText(intptr_t handle,
                                           const std::string& text) {
  DisableLiteRtLmLogging();
  auto* embedder = GetEmbedderFromHandleOrThrow(handle);
  auto res_or = embedder->EmbedText(text);
  if (!res_or.ok()) {
    ReportAndThrowStatus(res_or.status());
  }
  return EmbeddingResultToJs(*res_or);
}

emscripten::val UniversalEmbedderEmbedImage(intptr_t handle,
                                            emscripten::val image_val) {
  DisableLiteRtLmLogging();
  auto* embedder = GetEmbedderFromHandleOrThrow(handle);
  auto res_or = embedder->EmbedImage(ExtractBytesFromJs(image_val));
  if (!res_or.ok()) {
    ReportAndThrowStatus(res_or.status());
  }
  return EmbeddingResultToJs(*res_or);
}

emscripten::val UniversalEmbedderEmbedAudio(intptr_t handle,
                                            emscripten::val audio_samples_val,
                                            emscripten::val sample_rate_hz_val,
                                            emscripten::val num_channels_val) {
  DisableLiteRtLmLogging();
  auto* embedder = GetEmbedderFromHandleOrThrow(handle);
  auto samples = ExtractFloatArrayFromJs(audio_samples_val);
  const bool has_sample_rate = !sample_rate_hz_val.isUndefined();
  const bool has_num_channels = !num_channels_val.isUndefined();
  if (!has_sample_rate && !has_num_channels) {
    auto embedding_result = embedder->EmbedAudio(samples);
    if (!embedding_result.ok()) {
      ReportAndThrowStatus(embedding_result.status());
    }
    return EmbeddingResultToJs(*embedding_result);
  }
  if (!has_sample_rate ||
      sample_rate_hz_val.typeOf().as<std::string>() != "number") {
    ReportAndThrowStatus(absl::InvalidArgumentError(
        "Audio sample rate must be a finite number."));
  }
  const double sample_rate_hz = sample_rate_hz_val.as<double>();
  int num_channels = 1;
  if (has_num_channels) {
    if (num_channels_val.typeOf().as<std::string>() != "number") {
      ReportAndThrowStatus(absl::InvalidArgumentError(
          "Audio channel count must be an integer within [1, 32]."));
    }
    const double num_channels_d = num_channels_val.as<double>();
    if (!std::isfinite(num_channels_d) ||
        std::trunc(num_channels_d) != num_channels_d || num_channels_d < 1.0 ||
        num_channels_d > 32.0) {
      ReportAndThrowStatus(absl::InvalidArgumentError(absl::StrCat(
          "Audio channel count must be an integer within [1, 32], got ",
          num_channels_d, ".")));
    }
    num_channels = static_cast<int>(num_channels_d);
  }
  auto embedding_result =
      embedder->EmbedAudio(samples, sample_rate_hz, num_channels);
  if (!embedding_result.ok()) {
    ReportAndThrowStatus(embedding_result.status());
  }
  return EmbeddingResultToJs(*embedding_result);
}

emscripten::val UniversalEmbedderEmbedAudioBytes(
    intptr_t handle, emscripten::val audio_bytes_val) {
  DisableLiteRtLmLogging();
  auto* embedder = GetEmbedderFromHandleOrThrow(handle);
  auto embedding_result =
      embedder->EmbedAudioBytes(ExtractBytesFromJs(audio_bytes_val));
  if (!embedding_result.ok()) {
    ReportAndThrowStatus(embedding_result.status());
  }
  return EmbeddingResultToJs(*embedding_result);
}

intptr_t UniversalEmbedderCreateContentBuilder() {
  return reinterpret_cast<intptr_t>(new std::vector<UniversalEmbedder::Part>());
}

void UniversalEmbedderFreeContentBuilder(intptr_t builder_handle) {
  if (builder_handle != 0) {
    delete reinterpret_cast<std::vector<UniversalEmbedder::Part>*>(
        builder_handle);
  }
}

void UniversalEmbedderBuilderAddText(intptr_t builder_handle,
                                     const std::string& text) {
  DisableLiteRtLmLogging();
  auto* parts = GetContentBuilderFromHandleOrThrow(builder_handle);
  parts->push_back(UniversalEmbedder::TextPart{text});
}

void UniversalEmbedderBuilderAddImage(intptr_t builder_handle,
                                      emscripten::val image_val) {
  DisableLiteRtLmLogging();
  auto* parts = GetContentBuilderFromHandleOrThrow(builder_handle);
  parts->push_back(UniversalEmbedder::ImagePart{ExtractBytesFromJs(image_val)});
}

void UniversalEmbedderBuilderAddAudio(intptr_t builder_handle,
                                      emscripten::val audio_samples_val) {
  DisableLiteRtLmLogging();
  auto* parts = GetContentBuilderFromHandleOrThrow(builder_handle);
  parts->push_back(
      UniversalEmbedder::AudioPart{ExtractFloatArrayFromJs(audio_samples_val)});
}

void UniversalEmbedderBuilderAddAudioBytes(intptr_t builder_handle,
                                           emscripten::val audio_bytes_val) {
  DisableLiteRtLmLogging();
  auto* parts = GetContentBuilderFromHandleOrThrow(builder_handle);
  UniversalEmbedder::AudioPart part;
  part.audio_bytes = ExtractBytesFromJs(audio_bytes_val);
  parts->push_back(std::move(part));
}

emscripten::val UniversalEmbedderExecuteEmbedContent(intptr_t handle,
                                                     intptr_t builder_handle) {
  DisableLiteRtLmLogging();
  auto* embedder = GetEmbedderFromHandleOrThrow(handle);
  auto* parts = GetContentBuilderFromHandleOrThrow(builder_handle);

  auto res_or = embedder->EmbedContent(*parts);
  if (!res_or.ok()) {
    ReportAndThrowStatus(res_or.status());
  }
  return EmbeddingResultToJs(*res_or);
}

void UniversalEmbedderClose(intptr_t handle) {
  DisableLiteRtLmLogging();
  auto* embedder = reinterpret_cast<UniversalEmbedder*>(handle);
  if (embedder) {
    embedder->Close().IgnoreError();
    delete embedder;
  }
}

EMSCRIPTEN_BINDINGS(universal_embedder_api) {
  emscripten::function("createUniversalEmbedder", &CreateUniversalEmbedder);
  emscripten::function("universalEmbedder_embedText",
                       &UniversalEmbedderEmbedText);
  emscripten::function("universalEmbedder_embedImage",
                       &UniversalEmbedderEmbedImage);
  emscripten::function("universalEmbedder_embedAudio",
                       &UniversalEmbedderEmbedAudio);
  emscripten::function("universalEmbedder_embedAudioBytes",
                       &UniversalEmbedderEmbedAudioBytes);
  emscripten::function("universalEmbedder_createContentBuilder",
                       &UniversalEmbedderCreateContentBuilder);
  emscripten::function("universalEmbedder_builderAddText",
                       &UniversalEmbedderBuilderAddText);
  emscripten::function("universalEmbedder_builderAddImage",
                       &UniversalEmbedderBuilderAddImage);
  emscripten::function("universalEmbedder_builderAddAudio",
                       &UniversalEmbedderBuilderAddAudio);
  emscripten::function("universalEmbedder_builderAddAudioBytes",
                       &UniversalEmbedderBuilderAddAudioBytes);
  emscripten::function("universalEmbedder_executeEmbedContent",
                       &UniversalEmbedderExecuteEmbedContent);
  emscripten::function("universalEmbedder_freeContentBuilder",
                       &UniversalEmbedderFreeContentBuilder);
  emscripten::function("universalEmbedder_close", &UniversalEmbedderClose);
}

}  // namespace mediapipe::tasks::retrieval::universal_embedder
