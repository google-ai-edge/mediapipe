/* Copyright 2026 The MediaPipe Authors.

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

#include "mediapipe/tasks/cc/text/text_summarizer/text_summarizer.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/log_severity.h"         // from @com_google_absl
#include "absl/base/thread_annotations.h"   // from @com_google_absl
#include "absl/cleanup/cleanup.h"           // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"              // from @com_google_absl
#include "absl/log/globals.h"               // from @com_google_absl
#include "absl/memory/memory.h"             // from @com_google_absl
#include "absl/status/status.h"             // from @com_google_absl
#include "absl/status/status_macros.h"      // from @com_google_absl
#include "absl/status/statusor.h"           // from @com_google_absl
#include "absl/strings/ascii.h"             // from @com_google_absl
#include "absl/strings/str_cat.h"           // from @com_google_absl
#include "absl/strings/string_view.h"       // from @com_google_absl
#include "absl/strings/substitute.h"        // from @com_google_absl
#include "absl/synchronization/mutex.h"     // from @com_google_absl
#include "c/conversation.h"                 // from @litert_lm
#include "c/engine.h"                       // from @litert_lm
#include "c/error_reporter.h"               // from @litert_lm
#include "mediapipe/framework/port/logging.h"
#include "mediapipe/framework/port/threadpool.h"
#include "mediapipe/framework/timestamp.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/core/logging/factory/logging_factory.h"
#include "mediapipe/tasks/cc/core/logging/tasks_logger.h"
#include "mediapipe/tasks/cc/core/running_mode.h"
#include "mediapipe/tasks/cc/text/utils/genai_utils.h"
#include "runtime/util/logging.h"  // from @litert_lm

namespace mediapipe::tasks::text::text_summarizer {
namespace {

using ::mediapipe::tasks::core::BaseOptions;
using ::mediapipe::tasks::text::utils::CreateConversationTextUserMessage;
using ::mediapipe::tasks::text::utils::ExtractConversationTextResponse;

constexpr int kDefaultMaxNumTokens = 8192;
constexpr int kPrefillChunkSize = 64;
#ifndef NDEBUG
constexpr LiteRtLmLogSeverity kDefaultLiteRtLmLogSeverity =
    kLiteRtLmLogSeverityVerbose;
#else
constexpr LiteRtLmLogSeverity kDefaultLiteRtLmLogSeverity =
    kLiteRtLmLogSeverityInfo;
#endif

absl::string_view ModeToString(TextSummarizerOptions::Mode mode) {
  switch (mode) {
    case TextSummarizerOptions::Mode::TLDR:
      return "TLDR";
    case TextSummarizerOptions::Mode::KEYPOINTS:
      return "Keypoints";
    default:
      return "";
  }
}

// Post processes the response text from the LiteRT LM engine. If
// `trim_whitespace` is true, leading whitespace is trimmed from the decoded
// string. Returns the processed string or an error status if parsing fails.
absl::StatusOr<std::string> PostProcessResponse(absl::string_view response_text,
                                                bool trim_whitespace = true) {
  ABSL_ASSIGN_OR_RETURN(std::string decoded,
                        ExtractConversationTextResponse(response_text));
  if (trim_whitespace && !decoded.empty()) {
    // Trim leading whitespace from the decoded string.
    absl::StripLeadingAsciiWhitespace(&decoded);
  }
  return decoded;
}

// Updates the active status to true and resets the cancelled flag.
// Returns UnavailableError if already active.
absl::Status TryLockEngine(absl::Mutex* mutex, bool* is_active,
                           bool* cancelled) {
  absl::MutexLock lock(*mutex);
  if (*is_active) {
    return absl::UnavailableError(
        "Another conversation is working on the engine.");
  }
  *is_active = true;
  *cancelled = false;
  return absl::OkStatus();
}

// Updates the active status to false.
void UnlockEngine(absl::Mutex* mutex, bool* is_active) {
  absl::MutexLock lock(*mutex);
  *is_active = false;
}

}  // namespace

struct TextSummarizer::StreamContext {
  TextSummarizer* summarizer = nullptr;
  absl::AnyInvocable<void(absl::StatusOr<TextSummarizerStreamResult>)> callback;
  std::string input_msg;
  bool trim_leading_whitespace = true;
  mediapipe::Timestamp task_logger_ts;
};

// Helper to finish the stream.
// - Releases the conversation off LiteRT-LM's callback thread to avoid
//   deadlocking ~Conversation()::WaitUntilDone().
// - Moves the callback out of the context, deletes the context, and unlocks the
//   engine.
// - Invokes the callback.
void TextSummarizer::FinishStream(
    StreamContext* context, absl::StatusOr<TextSummarizerStreamResult> result) {
  auto complete = [this, context, result = std::move(result)]() mutable {
    if (thread_pool_ != nullptr) {
      ResetConversation();
    }
    tasks_logger_->RecordInvocationEnd(context->task_logger_ts);
    auto callback = std::move(context->callback);
    UnlockEngine(&mutex_, &is_active_);
    delete context;
    callback(std::move(result));
  };
  if (thread_pool_ != nullptr) {
    thread_pool_->Schedule(std::move(complete));
  } else {
    complete();
  }
}

// Internal callback for the engine.
void TextSummarizer::StaticStreamCallback(void* callback_data,
                                          const LiteRtLmStreamChunk* chunk) {
  if (!callback_data) {
    ABSL_LOG(ERROR)
        << "TextSummarizer failed: The callback_data should not be null.";
    return;
  }
  auto* context = reinterpret_cast<StreamContext*>(callback_data);
  TextSummarizer* summarizer = context->summarizer;

  const char* error_msg = nullptr;
  if (litert_lm_stream_chunk_get_error(chunk, &error_msg) !=
      kLiteRtLmStatusOk) {
    summarizer->FinishStream(
        context, absl::InternalError("Failed to read stream chunk error."));
    return;
  }
  if (error_msg) {
    bool was_cancelled = false;
    {
      absl::MutexLock lock(summarizer->mutex_);
      was_cancelled = summarizer->cancelled_;
    }
    summarizer->FinishStream(context, was_cancelled
                                          ? absl::CancelledError(error_msg)
                                          : absl::InternalError(error_msg));
    return;
  }

  std::string output_chunk;
  const char* text = nullptr;
  if (litert_lm_stream_chunk_get_text(chunk, &text) != kLiteRtLmStatusOk) {
    summarizer->FinishStream(
        context, absl::InternalError("Failed to read stream chunk text."));
    return;
  }
  if (text) {
    auto processed_chunk =
        PostProcessResponse(text, context->trim_leading_whitespace);
    if (!processed_chunk.ok()) {
      summarizer->FinishStream(context, processed_chunk.status());
      return;
    }
    output_chunk = *processed_chunk;
    // After reaching the first non-empty chunk, stop trimming leading
    // whitespace from the decoded string.
    if (!output_chunk.empty()) {
      context->trim_leading_whitespace = false;
    }
  }

  bool is_final = false;
  if (litert_lm_stream_chunk_is_final(chunk, &is_final) != kLiteRtLmStatusOk) {
    summarizer->FinishStream(
        context, absl::InternalError("Failed to read stream chunk state."));
    return;
  }
  if (is_final) {
    summarizer->FinishStream(
        context, TextSummarizerStreamResult{.chunk = std::move(output_chunk),
                                            .done = true});
  } else {
    context->callback(TextSummarizerStreamResult{
        .chunk = std::move(output_chunk), .done = false});
  }
}

absl::StatusOr<std::unique_ptr<TextSummarizer>> TextSummarizer::Create(
    std::unique_ptr<TextSummarizerOptions> options) {
  return Create(std::move(options), /*tasks_logger=*/nullptr);
}

absl::StatusOr<std::unique_ptr<TextSummarizer>> TextSummarizer::Create(
    std::unique_ptr<TextSummarizerOptions> options,
    std::unique_ptr<tasks::core::logging::TasksLogger> tasks_logger) {
  if (!options) {
    return absl::InvalidArgumentError("Options must not be null.");
  }
  // Throw error if both the model path is empty and the file descriptor is
  // invalid
  if (options->base_options.model_asset_path.empty() &&
      options->base_options.model_asset_descriptor_meta.fd < 0) {
    return absl::InvalidArgumentError(
        "Model path or valid file descriptor must be provided.");
  }

  if (options->base_options.delegate != BaseOptions::Delegate::CPU) {
    return absl::InvalidArgumentError("Only CPU delegate is supported.");
  }
  const absl::LogSeverityAtLeast previous_absl_level = absl::MinLogLevel();
  const absl::LogSeverityAtLeast previous_stderr_threshold =
      absl::StderrThreshold();
  const std::optional<litert::lm::LogSeverity> previous_lm_severity =
      litert::lm::GetMinLogSeverity();
  const bool applied_log_severity =
      options->min_log_severity > 0 &&
      litert_lm_set_min_log_level(static_cast<LiteRtLmLogSeverity>(
          options->min_log_severity)) == kLiteRtLmStatusOk;
  absl::Cleanup restore_log_severity =
      [applied_log_severity, previous_lm_severity, previous_absl_level,
       previous_stderr_threshold]() {
        if (!applied_log_severity) {
          return;
        }
        const LiteRtLmLogSeverity restore_lm_severity =
            previous_lm_severity.has_value()
                ? static_cast<LiteRtLmLogSeverity>(*previous_lm_severity)
                : kDefaultLiteRtLmLogSeverity;
        // Restore LiteRT-LM (and underlying LiteRT/TFLite loggers) before
        // absl, since litert_lm_set_min_log_level also overwrites absl levels.
        litert_lm_set_min_log_level(restore_lm_severity);
        absl::SetMinLogLevel(previous_absl_level);
        absl::SetStderrThreshold(previous_stderr_threshold);
      };
  const char* backend = "cpu";

  LiteRtLmEngineSettings* settings = nullptr;
  if (options->base_options.model_asset_descriptor_meta.fd >= 0) {
    litert_lm_engine_settings_create_from_raw_file_descriptor(
        options->base_options.model_asset_descriptor_meta.fd, backend, nullptr,
        nullptr, &settings);
  } else {
    litert_lm_engine_settings_create(
        options->base_options.model_asset_path.c_str(), backend, nullptr,
        nullptr, &settings);
  }

  if (!settings) {
    return absl::InternalError("Failed to create engine settings.");
  }

  // Set the prefill chunk size for dynamic model to lower the peak ram usage.
  litert_lm_engine_settings_set_prefill_chunk_size(settings, kPrefillChunkSize);

  litert_lm_engine_settings_set_parallel_file_section_loading(
      settings, options->parallel_file_section_loading);

#ifdef __EMSCRIPTEN__
  litert_lm_engine_settings_set_single_threaded_execution(settings, true);
#endif

  // Set the max num tokens to the required buffer size.
  if (options->max_num_tokens > 0) {
    if (options->max_num_tokens > kDefaultMaxNumTokens) {
      litert_lm_engine_settings_delete(settings);
      return absl::InvalidArgumentError(
          absl::Substitute("Max num tokens exceeds the model's capacity around "
                           "$0 num tokens.",
                           kDefaultMaxNumTokens));
    }
    litert_lm_engine_settings_set_max_num_tokens(settings,
                                                 options->max_num_tokens);
  }

  if (!options->cache_dir.empty()) {
    litert_lm_engine_settings_set_cache_dir(settings,
                                            options->cache_dir.c_str());
  }

  LiteRtLmEngine* engine = nullptr;
  litert_lm_engine_create(settings, &engine);
  litert_lm_engine_settings_delete(settings);
  std::move(restore_log_severity).Invoke();

  if (!engine) {
    return absl::InternalError("Failed to create engine.");
  }

  if (tasks_logger == nullptr) {
    tasks_logger = tasks::core::logging::CreateTasksLogger(
        {.task_name = "TextSummarizer",
         .task_running_mode = tasks::core::RunningMode::kUnspecified,
         .host_environment = options->base_options.host_environment,
         .host_system = options->base_options.host_system,
         .host_version = options->base_options.host_version,
         .app_id = options->base_options.app_id,
         .app_version = options->base_options.app_version,
         .ca_bundle_path = options->base_options.ca_bundle_path});
  }
  tasks_logger->LogSessionStart();

  return absl::WrapUnique(new TextSummarizer(
      TextSummarizer::LiteRtLmEnginePtr(engine), options->mode,
      options->max_num_tokens, options->cache_dir, std::move(tasks_logger)));
}

TextSummarizer::TextSummarizer(
    TextSummarizer::LiteRtLmEnginePtr engine, TextSummarizerOptions::Mode mode,
    int max_num_tokens, std::string cache_dir,
    std::unique_ptr<tasks::core::logging::TasksLogger> tasks_logger)
    : engine_(std::move(engine)),
      mode_(mode),
      max_num_tokens_(max_num_tokens),
      cache_dir_(cache_dir),
      tasks_logger_(std::move(tasks_logger)) {
#ifndef __EMSCRIPTEN__
  thread_pool_ =
      std::make_unique<::mediapipe::ThreadPool>("summarizer_pool", 1);
  thread_pool_->StartWorkers();
#endif  // __EMSCRIPTEN__
}

TextSummarizer::~TextSummarizer() { Close().IgnoreError(); }

absl::StatusOr<TextSummarizerResult> TextSummarizer::Summarize(
    absl::string_view text) {
  ABSL_RETURN_IF_ERROR(
      TryLockEngine(&mutex_, /*is_active=*/&is_active_, &cancelled_));
  absl::Cleanup cleanup = [this] {
    ResetConversation();
    UnlockEngine(&mutex_, &is_active_);
  };

  ABSL_ASSIGN_OR_RETURN(LiteRtLmConversation * conversation_ptr,
                        ResetAndCreateConversation(text));

  mediapipe::Timestamp task_logger_ts(tasks_logger_timestamp_++);
  tasks_logger_->RecordCpuInputArrival(task_logger_ts);
  absl::Cleanup log_invocation_end = [this, task_logger_ts] {
    tasks_logger_->RecordInvocationEnd(task_logger_ts);
  };

  std::string msg =
      CreateConversationTextUserMessage(text, ModeToString(mode_));
  {
    absl::MutexLock lock(mutex_);
    if (cancelled_) {
      return absl::CancelledError("Summarization was cancelled.");
    }
  }
  LiteRtLmJsonResponse* response = nullptr;
  if (litert_lm_conversation_send_message(
          conversation_ptr, msg.c_str(), /*extra_context=*/nullptr,
          /*optional_args=*/nullptr, &response) != kLiteRtLmStatusOk) {
    bool was_cancelled = false;
    {
      absl::MutexLock lock(mutex_);
      was_cancelled = cancelled_;
    }
    const char* message = litert_lm_get_last_error_message();
    if (was_cancelled) {
      return absl::CancelledError(absl::StrCat("Summarization was cancelled. ",
                                               message ? message : ""));
    }
    return absl::InternalError(
        absl::StrCat("Failed to generate content. ", message ? message : ""));
  }

  TextSummarizerResult result;
  const char* response_text = nullptr;
  if (litert_lm_json_response_get_string(response, &response_text) !=
      kLiteRtLmStatusOk) {
    litert_lm_json_response_delete(response);
    return absl::InternalError("Failed to read the generated content.");
  }

  ABSL_ASSIGN_OR_RETURN(result.summary, PostProcessResponse(response_text));

  litert_lm_json_response_delete(response);
  return result;
}

absl::Status TextSummarizer::SummarizeStreaming(
    absl::string_view text,
    absl::AnyInvocable<void(absl::StatusOr<TextSummarizerStreamResult>)>
        callback) {
  ABSL_RETURN_IF_ERROR(
      TryLockEngine(&mutex_, /*is_active=*/&is_active_, &cancelled_));
  absl::Cleanup failure_cleanup = [this] {
    ResetConversation();
    UnlockEngine(&mutex_, &is_active_);
  };

  ABSL_ASSIGN_OR_RETURN(LiteRtLmConversation * conversation_ptr,
                        ResetAndCreateConversation(text));

  mediapipe::Timestamp task_logger_ts(tasks_logger_timestamp_++);
  tasks_logger_->RecordCpuInputArrival(task_logger_ts);
  absl::Cleanup failure_logger_cleanup = [this, task_logger_ts] {
    tasks_logger_->RecordInvocationEnd(task_logger_ts);
  };

  auto context = std::make_unique<StreamContext>();
  context->summarizer = this;
  context->callback = std::move(callback);
  context->input_msg =
      CreateConversationTextUserMessage(text, ModeToString(mode_));
  context->task_logger_ts = task_logger_ts;

  {
    absl::MutexLock lock(mutex_);
    if (cancelled_) {
      return absl::CancelledError("Summarization was cancelled.");
    }
    // Keep `conversation_` and `this` alive across the send + post-send
    // recancel check even if the stream finishes on a background thread first.
    ++in_flight_cancels_;
  }
  absl::Cleanup release_send_guard = [this] {
    absl::MutexLock lock(mutex_);
    --in_flight_cancels_;
  };

  int status = litert_lm_conversation_send_message_stream(
      conversation_ptr, context->input_msg.c_str(), /*extra_context=*/nullptr,
      /*optional_args=*/nullptr, &StaticStreamCallback, context.get());

  if (status != kLiteRtLmStatusOk) {
    // LiteRtLmStatusCode values are identical to absl::StatusCode values.
    const char* message = litert_lm_get_last_error_message();
    return absl::Status(
        static_cast<absl::StatusCode>(status),
        absl::StrCat("LiteRT LM engine error: ", message ? message : ""));
  }

  // Cancel the cleanup for UnlockEngine as the engine is now managed by the
  // streaming callback.
  std::move(failure_cleanup).Cancel();
  // Cancel the cleanup for logging as the end of invocation will be logged
  // in the StaticStreamCallback.
  std::move(failure_logger_cleanup).Cancel();

  // Release the context before the stream is driven below, so that
  // `FinishStream` can safely take ownership of and delete it from within the
  // callback.
  context.release();

  // Re-check whether Cancel() arrived in the window between publishing
  // `conversation_` and registering the stream task with LiteRT-LM.
  bool needs_recancel = false;
  {
    absl::MutexLock lock(mutex_);
    needs_recancel =
        is_active_ && cancelled_ && conversation_.get() == conversation_ptr;
  }
  if (needs_recancel) {
    litert_lm_conversation_cancel_process(conversation_ptr);
  }

#ifdef __EMSCRIPTEN__
  int wait_status = litert_lm_conversation_wait_until_done(conversation_ptr);
  // Release the in-flight send guard before resetting `conversation_`, since
  // `ResetConversation()` waits for `in_flight_cancels_ == 0`.
  std::move(release_send_guard).Invoke();
  ResetConversation();
  if (wait_status != 0) {
    // The streaming callback may never run, so release the engine here to
    // avoid blocking `Close()` on `is_active_` forever.
    UnlockEngine(&mutex_, &is_active_);
    return absl::InternalError("Failed waiting for streaming completion.");
  }
#endif  // __EMSCRIPTEN__

  return absl::OkStatus();
}

absl::Status TextSummarizer::Cancel() {
  LiteRtLmConversation* conversation_to_cancel = nullptr;
  {
    absl::MutexLock lock(mutex_);
    if (!is_active_) {
      return absl::OkStatus();
    }
    cancelled_ = true;
    if (conversation_) {
      conversation_to_cancel = conversation_.get();
      ++in_flight_cancels_;
    }
  }
  if (conversation_to_cancel != nullptr) {
    absl::Cleanup release_cancel = [this] {
      absl::MutexLock lock(mutex_);
      --in_flight_cancels_;
    };
    LiteRtLmStatusCode status =
        litert_lm_conversation_cancel_process(conversation_to_cancel);
    if (status != kLiteRtLmStatusOk) {
      const char* message = litert_lm_get_last_error_message();
      return absl::Status(static_cast<absl::StatusCode>(status),
                          absl::StrCat("Failed to cancel summarization: ",
                                       message ? message : ""));
    }
  }
  return absl::OkStatus();
}

absl::Status TextSummarizer::Close() {
  LiteRtLmConversationPtr old_conversation;
  {
    absl::MutexLock lock(mutex_);
    // Atomically wait for both no active streaming session and no in-flight
    // Cancel() / stream-start guards before moving conversation_ or engine_.
    auto is_idle = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
      return !is_active_ && in_flight_cancels_ == 0;
    };
    mutex_.Await(absl::Condition(&is_idle));

    old_conversation = std::move(conversation_);
  }
  old_conversation.reset();
  tasks_logger_->LogSessionEnd();
  engine_.reset();
  // Joins the worker thread so that the final streaming callback has returned
  // before Close() does. Nothing schedules new work once the engine is gone.
  thread_pool_.reset();
  return absl::OkStatus();
}

void TextSummarizer::ResetConversation() {
  LiteRtLmConversationPtr old_conversation;
  {
    absl::MutexLock lock(mutex_);
    mutex_.Await(absl::Condition(
        +[](int* cancels) { return *cancels == 0; }, &in_flight_cancels_));
    old_conversation = std::move(conversation_);
  }
  old_conversation.reset();
}

absl::StatusOr<LiteRtLmConversation*>
TextSummarizer::ResetAndCreateConversation(absl::string_view text) {
  LiteRtLmConversationPtr old_conversation;
  {
    absl::MutexLock lock(mutex_);
    mutex_.Await(absl::Condition(
        +[](int* cancels) { return *cancels == 0; }, &in_flight_cancels_));
    if (cancelled_) {
      return absl::CancelledError("Summarization was cancelled.");
    }
    old_conversation = std::move(conversation_);
  }
  // Destroy the old conversation and create a new one outside `mutex_` to
  // avoid lock-order inversion with LiteRT-LM's internal executor mutex when
  // `Cancel()` or `UnlockEngine()` is invoked from a streaming callback.
  old_conversation.reset();
  ABSL_ASSIGN_OR_RETURN(auto new_conversation, CreateConversation(text));
  LiteRtLmConversation* raw_conversation = new_conversation.get();
  {
    absl::MutexLock lock(mutex_);
    if (cancelled_) {
      return absl::CancelledError("Summarization was cancelled.");
    }
    conversation_ = std::move(new_conversation);
  }
  return raw_conversation;
}

absl::StatusOr<TextSummarizer::LiteRtLmConversationPtr>
TextSummarizer::CreateConversation(absl::string_view text) {
  if (!engine_) {
    return absl::InternalError("Engine is not initialized.");
  }
  if (text.empty()) {
    return absl::InvalidArgumentError(
        "Input text is empty. Please provide a non-empty text.");
  }
  LiteRtLmConversation* raw_conversation = nullptr;
  if (litert_lm_conversation_create(engine_.get(), nullptr,
                                    &raw_conversation) != kLiteRtLmStatusOk) {
    const char* message = litert_lm_get_last_error_message();
    return absl::InternalError(absl::StrCat("Failed to create conversation. ",
                                            message ? message : ""));
  }
  return TextSummarizer::LiteRtLmConversationPtr(raw_conversation);
}

}  // namespace mediapipe::tasks::text::text_summarizer
