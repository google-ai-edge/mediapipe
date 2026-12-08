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

#include "mediapipe/tasks/cc/text/text_embedder/text_embedder.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/memory/memory.h"         // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/string_view.h"   // from @com_google_absl
#include "absl/strings/substitute.h"    // from @com_google_absl
#include "mediapipe/framework/api2/builder.h"
#include "mediapipe/framework/calculator.pb.h"
#include "mediapipe/tasks/cc/components/containers/embedding_result.h"
#include "mediapipe/tasks/cc/components/processors/embedder_options.h"
#include "mediapipe/tasks/cc/components/processors/proto/embedder_options.pb.h"
#include "mediapipe/tasks/cc/components/utils/cosine_similarity.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/core/embedding_provider.h"
#include "mediapipe/tasks/cc/core/proto/base_options.pb.h"
#include "mediapipe/tasks/cc/core/proto/external_file.pb.h"
#include "mediapipe/tasks/cc/core/running_mode.h"
#include "mediapipe/tasks/cc/core/task_runner.h"
#include "mediapipe/tasks/cc/text/text_embedder/graph_text_embedder_executor.h"
#include "mediapipe/tasks/cc/text/text_embedder/litert_lm_text_embedder_executor.h"
#include "mediapipe/tasks/cc/text/text_embedder/proto/text_embedder_graph_options.pb.h"
#include "mediapipe/tasks/cc/text/text_embedder/text_embedder_executor.h"

namespace mediapipe::tasks::text::text_embedder {

using ::mediapipe::tasks::core::EmbeddingProvider;
using ::mediapipe::tasks::core::TaskPart;
using ::mediapipe::tasks::core::TextPart;

namespace {

constexpr absl::string_view kQueryTemplate = "task: $0 | query: $1";
constexpr absl::string_view kDocumentTemplate = "title: $0 | text: $1";

std::string GetTaskString(const EmbeddingType& task_type) {
  switch (task_type) {
    case EmbeddingType::RETRIEVAL_QUERY:
      return "search result";
    case EmbeddingType::SEMANTIC_SIMILARITY:
      return "sentence similarity";
    case EmbeddingType::CLASSIFICATION:
      return "classification";
    case EmbeddingType::CLUSTERING:
      return "clustering";
    case EmbeddingType::QUESTION_ANSWERING:
      return "question answering";
    case EmbeddingType::FACT_CHECKING:
      return "fact checking";
    case EmbeddingType::CODE_RETRIEVAL:
      return "code retrieval";
    default:
      return "search result";
  }
}

std::string GetFormattedEmbeddingText(absl::string_view text,
                                      const TextFormatContext& format_context) {
  EmbeddingType task_type = format_context.task_type;
  bool is_query = format_context.role != TextRole::kDocument;
  const std::string title =
      format_context.title.has_value() && !format_context.title->empty()
          ? *format_context.title
          : "none";
  switch (task_type) {
    case EmbeddingType::RETRIEVAL_DOCUMENT:
      return absl::Substitute(kDocumentTemplate, title, text);
    case EmbeddingType::RETRIEVAL_QUERY:
      return absl::Substitute(kQueryTemplate, GetTaskString(task_type), text);
    case EmbeddingType::QUESTION_ANSWERING:
    case EmbeddingType::FACT_CHECKING:
    case EmbeddingType::CODE_RETRIEVAL:
      return is_query ? absl::Substitute(kQueryTemplate,
                                         GetTaskString(task_type), text)
                      : absl::Substitute(kDocumentTemplate, title, text);
    default:
      return absl::Substitute(kQueryTemplate, GetTaskString(task_type), text);
  }
}

constexpr char kTaskName[] = "TextEmbedder";
constexpr char kTextTag[] = "TEXT";
constexpr char kEmbeddingsTag[] = "EMBEDDINGS";
constexpr char kTextInStreamName[] = "text_in";
constexpr char kEmbeddingsStreamName[] = "embeddings_out";
constexpr char kGraphTypeName[] =
    "mediapipe.tasks.text.text_embedder.TextEmbedderGraph";

// Creates a MediaPipe graph config that contains a single node of type
// "mediapipe.tasks.text.text_embedder.TextEmbedderGraph".
CalculatorGraphConfig CreateGraphConfig(
    std::unique_ptr<proto::TextEmbedderGraphOptions> options_proto) {
  api2::builder::Graph graph;
  auto& task_graph = graph.AddNode(kGraphTypeName);
  task_graph.GetOptions<proto::TextEmbedderGraphOptions>().Swap(
      options_proto.get());
  graph.In(kTextTag).SetName(kTextInStreamName) >> task_graph.In(kTextTag);
  task_graph.Out(kEmbeddingsTag).SetName(kEmbeddingsStreamName) >>
      graph.Out(kEmbeddingsTag);
  return graph.GetConfig();
}

// Converts the user-facing TextEmbedderOptions struct to the internal
// TextEmbedderGraphOptions proto.
std::unique_ptr<proto::TextEmbedderGraphOptions>
ConvertTextEmbedderOptionsToProto(TextEmbedderOptions* options) {
  auto options_proto = std::make_unique<proto::TextEmbedderGraphOptions>();
  auto base_options_proto = std::make_unique<tasks::core::proto::BaseOptions>(
      tasks::core::ConvertBaseOptionsToProto(&(options->base_options),
                                             /*use_litert=*/true));
  options_proto->mutable_base_options()->Swap(base_options_proto.get());
  auto embedder_options_proto =
      std::make_unique<components::processors::proto::EmbedderOptions>(
          components::processors::ConvertEmbedderOptionsToProto(
              &(options->embedder_options)));
  options_proto->mutable_embedder_options()->Swap(embedder_options_proto.get());
  if (options->sentence_piece_model_path.has_value() &&
      !options->sentence_piece_model_path->empty()) {
    options_proto->mutable_sentence_piece_model()->set_file_name(
        *options->sentence_piece_model_path);
  }
  return options_proto;
}

}  // namespace

absl::StatusOr<std::unique_ptr<TextEmbedder>> TextEmbedder::Create(
    std::unique_ptr<TextEmbedderOptions> options) {
  // Text embedding models can produce wrong embeddings on GPU without
  // reporting an error, so only the CPU delegate is accepted for now.
  if (options->base_options.delegate != tasks::core::BaseOptions::CPU) {
    return absl::InvalidArgumentError("Only CPU delegate is supported.");
  }

  // See if this is LiteRT LM model, otherwise fall back to graph executor.
  if (tasks::core::IsLiteRtLmModel(options->base_options)) {
    if (options->sentence_piece_model_path.has_value() &&
        !options->sentence_piece_model_path->empty()) {
      return absl::InvalidArgumentError(
          "sentence_piece_model_path is not supported for LiteRT LM models.");
    }
    ABSL_ASSIGN_OR_RETURN(
        auto executor, LiteRtLmTextEmbedderExecutor::Create(
                           options->base_options, options->embedder_options));
    return absl::WrapUnique(new TextEmbedder(std::move(executor)));
  }

  auto options_proto = ConvertTextEmbedderOptionsToProto(options.get());
  auto task_runner_options = core::TaskRunnerOptions{
      .config = CreateGraphConfig(std::move(options_proto)),
      .task_name = kTaskName,
      .task_running_mode = core::RunningMode::kUnspecified,
      .op_resolver = std::move(options->base_options.op_resolver),
      .host_environment = options->base_options.host_environment,
      .host_system = options->base_options.host_system,
      .host_version = options->base_options.host_version,
      .app_id = options->base_options.app_id,
      .app_version = options->base_options.app_version,
      .ca_bundle_path = options->base_options.ca_bundle_path,
  };

  ABSL_ASSIGN_OR_RETURN(auto executor, GraphTextEmbedderExecutor::Create(
                                           std::move(task_runner_options)));
  return absl::WrapUnique(new TextEmbedder(std::move(executor)));
}

TextEmbedder::TextEmbedder(std::unique_ptr<TextEmbedderExecutor> executor)
    : executor_(std::move(executor)) {}

TextEmbedder::~TextEmbedder() = default;

absl::StatusOr<TextEmbedderResult> TextEmbedder::Embed(absl::string_view text) {
  return executor_->Embed(text);
}

absl::StatusOr<TextEmbedderResult> TextEmbedder::Embed(
    absl::string_view text, const TextFormatContext& format_context) {
  std::string processed_text = GetFormattedEmbeddingText(text, format_context);
  return executor_->Embed(processed_text);
}

std::unique_ptr<::mediapipe::tasks::core::EmbeddingProvider>
TextEmbedder::GetProvider() {
  class TextEmbedderProvider : public EmbeddingProvider {
   public:
    explicit TextEmbedderProvider(TextEmbedder* embedder)
        : embedder_(embedder) {}
    absl::StatusOr<std::optional<std::vector<float>>> EmbedContent(
        const std::vector<TaskPart>& content) override {
      for (const auto& part : content) {
        if (std::holds_alternative<TextPart>(part)) {
          const auto& text_part = std::get<TextPart>(part);
          auto result_or = embedder_->Embed(text_part.text);
          if (!result_or.ok()) {
            return result_or.status();
          }
          if (result_or->embeddings.empty()) {
            return std::nullopt;
          }
          return result_or->embeddings[0].float_embedding;
        }
      }
      return std::nullopt;
    }

   private:
    TextEmbedder* embedder_;
  };
  return std::make_unique<TextEmbedderProvider>(this);
}

absl::StatusOr<double> TextEmbedder::CosineSimilarity(
    const components::containers::Embedding& u,
    const components::containers::Embedding& v) {
  return components::utils::CosineSimilarity(u, v);
}

}  // namespace mediapipe::tasks::text::text_embedder
