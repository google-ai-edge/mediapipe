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

#include "mediapipe/tasks/cc/retrieval/universal_embedder/universal_embedder.h"

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/cleanup/cleanup.h"       // from @com_google_absl
#include "absl/memory/memory.h"         // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/str_cat.h"       // from @com_google_absl
#include "absl/strings/string_view.h"   // from @com_google_absl
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/timestamp.h"
#include "mediapipe/tasks/cc/components/containers/embedding_result.h"
#include "mediapipe/tasks/cc/components/utils/cosine_similarity.h"
#include "mediapipe/tasks/cc/components/utils/tga_utils.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/core/embedding_provider.h"
#include "mediapipe/tasks/cc/core/litert_lm_utils.h"
#include "mediapipe/tasks/cc/core/logging/factory/logging_factory.h"
#include "mediapipe/tasks/cc/core/logging/tasks_logger.h"
#include "mediapipe/tasks/cc/core/running_mode.h"
#include "runtime/core/embedding_engine_impl.h"        // from @litert_lm
#include "runtime/engine/embedding_engine.h"           // from @litert_lm
#include "runtime/engine/embedding_engine_settings.h"  // from @litert_lm
#include "runtime/engine/io_types.h"                   // from @litert_lm
#include "runtime/executor/executor_settings_base.h"   // from @litert_lm
#include "runtime/util/memory_mapped_file.h"           // from @litert_lm
#ifdef __EMSCRIPTEN__
#include "runtime/util/file_data_stream.h"  // from @litert_lm
#else
#include "absl/log/absl_log.h"              // from @com_google_absl
#include "absl/strings/match.h"             // from @com_google_absl
#include "absl/strings/str_split.h"         // from @com_google_absl
#include "runtime/util/litert_lm_loader.h"  // from @litert_lm
#include "runtime/util/scoped_file.h"       // from @litert_lm
#endif

namespace mediapipe::tasks::retrieval::universal_embedder {
namespace {

using ::litert::lm::Backend;
using ::litert::lm::EmbeddingEngineImpl;
using ::litert::lm::EmbeddingEngineSettings;
using ::litert::lm::EmbeddingOptions;
using ::litert::lm::InputAudio;
using ::litert::lm::InputData;
using ::litert::lm::InputImage;
using ::litert::lm::InputText;
using ::litert::lm::MemoryMappedFile;
using ::litert::lm::ModelAssets;
using ::mediapipe::tasks::components::utils::EncodeToTga;

#ifndef __EMSCRIPTEN__
using ::litert::lm::GetBackendString;
using ::litert::lm::LitertLmLoader;
using ::litert::lm::ScopedFile;
#endif  // !__EMSCRIPTEN__

// Returns true if `path` refers to an existing regular file that can be opened
// for reading. This is checked up front so that a bad model path never reaches
// the inference engine and always surfaces as a regular error status.
bool IsReadableFile(const std::string& path) {
  std::error_code ec;
  const std::filesystem::path fs_path(path);
  if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
    return false;
  }
  std::ifstream stream(fs_path, std::ios::binary);
  return stream.good();
}

#ifndef __EMSCRIPTEN__
struct LoadedModelAssets {
  ModelAssets model_assets;
  std::shared_ptr<MemoryMappedFile> shared_mmap;
};

// Opens `model_path` as a file-backed `ScopedFile` when NPU execution is
// requested (avoiding a full-file mmap of large bundles) and as a
// `MemoryMappedFile` otherwise.
absl::StatusOr<LoadedModelAssets> LoadNativeModelAssets(
    absl::string_view model_path, bool use_scoped_file) {
  if (use_scoped_file) {
    ABSL_ASSIGN_OR_RETURN(ScopedFile scoped_file, ScopedFile::Open(model_path));
    auto shared_scoped_file =
        std::make_shared<ScopedFile>(std::move(scoped_file));
    ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                          ModelAssets::Create(shared_scoped_file, model_path));
    return LoadedModelAssets{
        .model_assets = std::move(model_assets),
        .shared_mmap = nullptr,
    };
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<MemoryMappedFile> mmap_file,
                        MemoryMappedFile::Create(model_path));
  auto shared_mmap = std::shared_ptr<MemoryMappedFile>(std::move(mmap_file));
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(shared_mmap, model_path));
  return LoadedModelAssets{
      .model_assets = std::move(model_assets),
      .shared_mmap = std::move(shared_mmap),
  };
}

absl::StatusOr<std::unique_ptr<LitertLmLoader>> CreateHeaderLoader(
    const ModelAssets& model_assets) {
  if (model_assets.HasScopedFile()) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<ScopedFile> scoped_file,
                          model_assets.GetScopedFile());
    return LitertLmLoader::Create(std::move(scoped_file));
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<MemoryMappedFile> mmap_file,
                        model_assets.GetMemoryMappedFile());
  return LitertLmLoader::Create(std::move(mmap_file));
}
#endif  // !__EMSCRIPTEN__

}  // namespace

#ifndef __EMSCRIPTEN__
bool UniversalEmbedder::ShouldUseScopedFile(Backend text_backend,
                                            Backend vision_backend,
                                            Backend audio_backend) {
  return text_backend == Backend::NPU || vision_backend == Backend::NPU ||
         audio_backend == Backend::NPU;
}

// Resolves an unset modality backend against the model's comma-separated
// `backend_constraint`. Keeps `requested_backend` when unconstrained or
// allowed, pins to `Backend::CPU` when the requested backend is disallowed but
// `"cpu"` is allowed, and otherwise leaves `requested_backend` intact so
// LiteRT-LM validation surfaces the mismatch.
Backend UniversalEmbedder::ResolveModalityBackend(
    Backend requested_backend,
    const std::optional<std::string>& backend_constraint,
    absl::string_view modality_name) {
  if (!backend_constraint.has_value() || backend_constraint->empty()) {
    return requested_backend;
  }
  const std::string requested_str = GetBackendString(requested_backend);
  bool cpu_allowed = false;
  // Match LiteRT-LM's ValidateBackendConstraint exact comma-split semantics
  // (without trimming whitespace) so both layers agree on allowed backends.
  for (absl::string_view token : absl::StrSplit(*backend_constraint, ',')) {
    if (absl::EqualsIgnoreCase(token, requested_str)) {
      return requested_backend;
    }
    if (absl::EqualsIgnoreCase(token, "cpu")) {
      cpu_allowed = true;
    }
  }
  if (cpu_allowed) {
    ABSL_LOG(INFO) << "Model " << modality_name << " encoder constraint ["
                   << *backend_constraint << "] does not include requested "
                   << requested_str << " backend; pinning unset "
                   << modality_name << " delegate to CPU.";
    return Backend::CPU;
  }
  return requested_backend;
}

// Inspects the LiteRT-LM header to pin unset vision/audio delegates to CPU when
// the bundle's backend constraints disallow `base_delegate` but permit CPU.
// Explicit caller overrides and the primary text encoder are left untouched.
void UniversalEmbedder::ResolveUnsetModalityBackends(
    const UniversalEmbedderOptions& options, const ModelAssets& model_assets,
    Backend& vision_backend, Backend& audio_backend) {
  // Nothing to pin when unset modalities already inherit CPU or when both
  // multimodal delegates were explicitly specified by the caller.
  if (options.base_options.delegate == tasks::core::BaseOptions::CPU ||
      (options.vision_delegate.has_value() &&
       options.audio_delegate.has_value())) {
    return;
  }

  absl::StatusOr<std::unique_ptr<LitertLmLoader>> loader =
      CreateHeaderLoader(model_assets);
  if (!loader.ok()) {
    // Defer malformed-bundle error reporting to EmbeddingEngineImpl::Create.
    return;
  }

  if (!options.vision_delegate.has_value()) {
    std::optional<std::string> vision_constraint =
        (*loader)->GetTFLiteModelBackendConstraint("tf_lite_vision_encoder");
    vision_backend =
        ResolveModalityBackend(vision_backend, vision_constraint, "Vision");
  }
  if (!options.audio_delegate.has_value()) {
    std::optional<std::string> audio_constraint =
        (*loader)->GetTFLiteModelBackendConstraint("tf_lite_audio_encoder_hw");
    audio_backend =
        ResolveModalityBackend(audio_backend, audio_constraint, "Audio");
  }
}
#endif  // !__EMSCRIPTEN__

UniversalEmbedder::UniversalEmbedder(
    std::shared_ptr<MemoryMappedFile> shared_mmap,
    std::unique_ptr<::litert::lm::EmbeddingEngine> engine, bool l2_normalize,
    std::unique_ptr<tasks::core::logging::TasksLogger> tasks_logger)
    : shared_mmap_(std::move(shared_mmap)),
      engine_(std::move(engine)),
      l2_normalize_(l2_normalize),
      tasks_logger_(std::move(tasks_logger)) {}

absl::StatusOr<std::unique_ptr<UniversalEmbedder>> UniversalEmbedder::Create(
    std::unique_ptr<UniversalEmbedderOptions> options) {
  if (options == nullptr) {
    return absl::InvalidArgumentError(
        "UniversalEmbedderOptions must not be null.");
  }

  const std::string& model_path = options->base_options.model_asset_path;
  if (model_path.empty()) {
    return absl::FailedPreconditionError(
        "No model asset path specified in BaseOptions.");
  }
  if (!IsReadableFile(model_path)) {
    return absl::NotFoundError(absl::StrCat(
        "Model asset path does not exist or is not a readable file: ",
        model_path));
  }

  const tasks::core::BaseOptions::Delegate base_delegate =
      options->base_options.delegate;
  const Backend text_backend = tasks::core::ToLiteRtLmBackend(
      options->text_delegate.value_or(base_delegate));
  Backend vision_backend = tasks::core::ToLiteRtLmBackend(
      options->vision_delegate.value_or(base_delegate));
  Backend audio_backend = tasks::core::ToLiteRtLmBackend(
      options->audio_delegate.value_or(base_delegate));

  std::shared_ptr<MemoryMappedFile> shared_mmap = nullptr;
#ifdef __EMSCRIPTEN__
  ABSL_ASSIGN_OR_RETURN(auto file_stream,
                        ::litert::lm::FileDataStream::Create(model_path));
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(file_stream));
#else
  const bool use_scoped_file =
      ShouldUseScopedFile(text_backend, vision_backend, audio_backend);
  ABSL_ASSIGN_OR_RETURN(LoadedModelAssets loaded_assets,
                        LoadNativeModelAssets(model_path, use_scoped_file));
  shared_mmap = std::move(loaded_assets.shared_mmap);
  ModelAssets model_assets = std::move(loaded_assets.model_assets);
  ResolveUnsetModalityBackends(*options, model_assets, vision_backend,
                               audio_backend);
#endif

  ABSL_ASSIGN_OR_RETURN(EmbeddingEngineSettings settings,
                        EmbeddingEngineSettings::CreateDefault(
                            std::move(model_assets), text_backend,
                            vision_backend, audio_backend));

  settings.SetLazyLoadMultimodalEncoders(
      options->lazy_load_multimodal_encoders);
  if (options->max_input_length.has_value()) {
    settings.SetMaxInputLength(options->max_input_length);
  }
  if (options->vision_tokens_per_image.has_value()) {
    settings.SetVisionTokensPerImage(options->vision_tokens_per_image);
  }

  if (options->activation_data_type.has_value()) {
    ::litert::lm::ActivationDataType litert_activation_type =
        ::litert::lm::ActivationDataType::FLOAT32;
    switch (*options->activation_data_type) {
      case ActivationDataType::FLOAT32:
        litert_activation_type = ::litert::lm::ActivationDataType::FLOAT32;
        break;
      case ActivationDataType::FLOAT16:
        litert_activation_type = ::litert::lm::ActivationDataType::FLOAT16;
        break;
      case ActivationDataType::INT16:
        litert_activation_type = ::litert::lm::ActivationDataType::INT16;
        break;
      case ActivationDataType::INT8:
        litert_activation_type = ::litert::lm::ActivationDataType::INT8;
        break;
    }
    settings.GetMutableMainExecutorSettings().SetActivationDataType(
        litert_activation_type);
    if (settings.GetMutableVisionExecutorSettings().has_value()) {
      settings.GetMutableVisionExecutorSettings()->SetActivationDataType(
          litert_activation_type);
    }
    if (settings.GetMutableAudioExecutorSettings().has_value()) {
      settings.GetMutableAudioExecutorSettings()->SetActivationDataType(
          litert_activation_type);
    }
  }

  if (options->cache_dir.has_value() && !options->cache_dir->empty()) {
    settings.GetMutableMainExecutorSettings().SetCacheDir(*options->cache_dir);
    if (settings.GetMutableVisionExecutorSettings().has_value()) {
      settings.GetMutableVisionExecutorSettings()->SetCacheDir(
          *options->cache_dir);
    }
    if (settings.GetMutableAudioExecutorSettings().has_value()) {
      settings.GetMutableAudioExecutorSettings()->SetCacheDir(
          *options->cache_dir);
    }
  }

  if (options->base_options.delegate_options.has_value() &&
      std::holds_alternative<tasks::core::BaseOptions::NpuOptions>(
          *options->base_options.delegate_options)) {
    const std::string& dispatch_dir =
        std::get<tasks::core::BaseOptions::NpuOptions>(
            *options->base_options.delegate_options)
            .dispatch_library_directory;
    if (!dispatch_dir.empty()) {
      settings.GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
          dispatch_dir);
      if (settings.GetMutableVisionExecutorSettings().has_value()) {
        settings.GetMutableVisionExecutorSettings()->SetLitertDispatchLibDir(
            dispatch_dir);
      }
      if (settings.GetMutableAudioExecutorSettings().has_value()) {
        settings.GetMutableAudioExecutorSettings()->SetLitertDispatchLibDir(
            dispatch_dir);
      }
    }
  }

#ifdef __EMSCRIPTEN__
  // In WebAssembly / Emscripten, virtual filesystem does not support XNNPack
  // mmap weight caching.
  settings.GetMutableMainExecutorSettings().SetDisableWeightCache(true);
  settings.GetMutableMainExecutorSettings().SetCacheDir(":nocache");
  if (settings.GetMutableVisionExecutorSettings().has_value()) {
    settings.GetMutableVisionExecutorSettings()->SetDisableWeightCache(true);
    settings.GetMutableVisionExecutorSettings()->SetCacheDir(":nocache");
  }
  if (settings.GetMutableAudioExecutorSettings().has_value()) {
    settings.GetMutableAudioExecutorSettings()->SetDisableWeightCache(true);
    settings.GetMutableAudioExecutorSettings()->SetCacheDir(":nocache");
  }
#endif

  ABSL_ASSIGN_OR_RETURN(auto engine,
                        EmbeddingEngineImpl::Create(std::move(settings)));

  // Only set up telemetry once the engine exists, so that a failed Create()
  // (e.g. missing model) does not construct and tear down the logging client.
  auto tasks_logger = tasks::core::logging::CreateTasksLogger(
      {.task_name = "UniversalEmbedder",
       .task_running_mode = tasks::core::RunningMode::kUnspecified,
       .host_environment = options->base_options.host_environment,
       .host_system = options->base_options.host_system,
       .host_version = options->base_options.host_version,
       .app_id = options->base_options.app_id,
       .app_version = options->base_options.app_version,
       .ca_bundle_path = options->base_options.ca_bundle_path});
  tasks_logger->LogSessionStart();

  return absl::WrapUnique(
      new UniversalEmbedder(std::move(shared_mmap), std::move(engine),
                            options->l2_normalize, std::move(tasks_logger)));
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::ExecuteInference(const std::vector<InputData>& contents,
                                    absl::string_view error_message) {
  mediapipe::Timestamp task_logger_ts(tasks_logger_timestamp_++);
  tasks_logger_->RecordCpuInputArrival(task_logger_ts);
  absl::Cleanup log_invocation_end = [this, task_logger_ts] {
    tasks_logger_->RecordInvocationEnd(task_logger_ts);
  };

  EmbeddingOptions options;
  options.normalize = l2_normalize_;
  options.insert_special_tokens = true;

  ABSL_ASSIGN_OR_RETURN(auto response,
                        engine_->ComputeEmbedding(contents, options),
                        _ << error_message);

  components::containers::EmbeddingResult result;
  components::containers::Embedding embedding;
  embedding.float_embedding = std::move(response.embedding);
  embedding.head_index = 0;
  result.embeddings.push_back(std::move(embedding));

  return result;
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::EmbedText(absl::string_view text) {
  std::vector<InputData> contents;
  contents.push_back(InputText(std::string(text)));
  return ExecuteInference(contents, "Failed to compute text embedding.");
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::EmbedImage(absl::string_view image_bytes) {
  std::vector<InputData> contents;
  contents.push_back(InputImage(std::string(image_bytes)));
  return ExecuteInference(contents, "Failed to compute image embedding.");
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::EmbedImage(const mediapipe::Image& image) {
  ABSL_ASSIGN_OR_RETURN(std::string tga_bytes, EncodeToTga(image));
  return EmbedImage(tga_bytes);
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::EmbedAudio(const std::vector<float>& audio_data) {
  std::vector<InputData> contents;
  contents.push_back(InputAudio(audio_data));
  return ExecuteInference(contents, "Failed to compute audio embedding.");
}

absl::StatusOr<components::containers::EmbeddingResult>
UniversalEmbedder::EmbedContent(const std::vector<Part>& content) {
  std::vector<InputData> contents;
  for (const auto& part : content) {
    auto status = std::visit(
        [&contents](const auto& arg) -> absl::Status {
          using T = std::decay_t<decltype(arg)>;
          if constexpr (std::is_same_v<T, TextPart>) {
            contents.push_back(InputText(arg.text));
          } else if constexpr (std::is_same_v<T, ImagePart>) {
            contents.push_back(InputImage(arg.image_bytes));
          } else if constexpr (std::is_same_v<T, AudioPart>) {
            contents.push_back(InputAudio(arg.audio_data));
          }
          return absl::OkStatus();
        },
        part);
    if (!status.ok()) {
      return status;
    }
  }

  return ExecuteInference(contents, "Failed to compute content embedding.");
}

absl::StatusOr<double> UniversalEmbedder::CosineSimilarity(
    const components::containers::Embedding& u,
    const components::containers::Embedding& v) {
  return components::utils::CosineSimilarity(u, v);
}

std::unique_ptr<core::EmbeddingProvider> UniversalEmbedder::GetProvider() {
  class UniversalEmbedderProvider : public core::EmbeddingProvider {
   public:
    explicit UniversalEmbedderProvider(UniversalEmbedder* embedder)
        : embedder_(embedder) {}
    absl::StatusOr<std::optional<std::vector<float>>> EmbedContent(
        const std::vector<mediapipe::tasks::core::TaskPart>& content) override {
      std::vector<UniversalEmbedder::Part> cpp_parts;
      cpp_parts.reserve(content.size());
      for (const auto& part : content) {
        if (std::holds_alternative<mediapipe::tasks::core::TextPart>(part)) {
          cpp_parts.push_back(UniversalEmbedder::TextPart{
              .text = std::get<mediapipe::tasks::core::TextPart>(part).text});
        } else if (std::holds_alternative<mediapipe::tasks::core::ImagePart>(
                       part)) {
          cpp_parts.push_back(UniversalEmbedder::ImagePart{
              .image_bytes = std::get<mediapipe::tasks::core::ImagePart>(part)
                                 .image_bytes});
        } else if (std::holds_alternative<mediapipe::tasks::core::AudioPart>(
                       part)) {
          cpp_parts.push_back(UniversalEmbedder::AudioPart{
              .audio_data = std::get<mediapipe::tasks::core::AudioPart>(part)
                                .audio_data});
        }
      }
      auto result_status = embedder_->EmbedContent(cpp_parts);
      if (!result_status.ok()) {
        return result_status.status();
      }
      if (result_status->embeddings.empty()) {
        return std::nullopt;
      }
      return result_status->embeddings[0].float_embedding;
    }

   private:
    UniversalEmbedder* embedder_;
  };
  return std::make_unique<UniversalEmbedderProvider>(this);
}

UniversalEmbedder::~UniversalEmbedder() { Close().IgnoreError(); }

absl::Status UniversalEmbedder::Close() {
  if (tasks_logger_) {
    tasks_logger_->LogSessionEnd();
    tasks_logger_.reset();
  }
  return absl::OkStatus();
}

}  // namespace mediapipe::tasks::retrieval::universal_embedder
