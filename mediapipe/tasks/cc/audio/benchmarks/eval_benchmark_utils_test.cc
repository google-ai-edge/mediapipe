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

#include "mediapipe/tasks/cc/audio/benchmarks/eval_benchmark_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>

#include "absl/flags/flag.h"              // from @com_google_absl
#include "absl/status/status.h"           // from @com_google_absl
#include "absl/status/status_macros.h"    // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"         // from @com_google_absl
#include "absl/strings/match.h"           // from @com_google_absl
#include "absl/strings/str_cat.h"         // from @com_google_absl
#include "absl/strings/string_view.h"     // from @com_google_absl
#include "mediapipe/framework/deps/file_path.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/tasks/cc/audio/text_to_speech/phonon/common.h"
#include "mediapipe/tasks/cc/audio/text_to_speech/pocket_tts/common.h"
#include "runtime/components/model_resources.h"            // from @litert_lm
#include "runtime/components/model_resources_litert_lm.h"  // from @litert_lm
#include "runtime/proto/text2speech_metadata.pb.h"         // from @litert_lm
#include "runtime/util/litert_lm_loader.h"                 // from @litert_lm
#include "runtime/util/scoped_file.h"                      // from @litert_lm
#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"

namespace mediapipe::tasks::audio::benchmarks {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Not;

absl::Status WriteBytesFile(absl::string_view path, absl::string_view content) {
  ABSL_RETURN_IF_ERROR(
      mediapipe::file::RecursivelyCreateDir(mediapipe::file::Dirname(path)));
  return mediapipe::file::SetContents(path, content);
}

absl::Status WriteSafetensorsFile(absl::string_view path,
                                  absl::string_view header_json,
                                  size_t payload_bytes) {
  const uint64_t header_len = static_cast<uint64_t>(header_json.size());
  std::string bytes;
  bytes.reserve(sizeof(uint64_t) + header_json.size() + payload_bytes);
  for (int i = 0; i < 8; ++i) {
    bytes.push_back(static_cast<char>((header_len >> (i * 8)) & 0xFFu));
  }
  bytes.append(header_json.data(), header_json.size());
  bytes.append(payload_bytes, '\0');
  return WriteBytesFile(path, bytes);
}

absl::StatusOr<std::unique_ptr<::litert::lm::ModelResources>> OpenLitertLm(
    absl::string_view path) {
  ABSL_ASSIGN_OR_RETURN(::litert::lm::ScopedFile scoped_file,
                        ::litert::lm::ScopedFile::Open(path));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<::litert::lm::LitertLmLoader> loader,
      ::litert::lm::LitertLmLoader::Create(std::move(scoped_file)));
  return ::litert::lm::ModelResourcesLitertLm::Create(std::move(loader));
}

TEST(EvalBenchmarkUtilsTest,
     EnsurePocketTtsLitertLmModelWritesEnglishMetadataAndFiltersVoices) {
  const std::string cache_dir =
      mediapipe::file::JoinPath(::testing::TempDir(), "pocket_tts_pack_test");
  absl::SetFlag(&FLAGS_cache_dir, cache_dir);

  const std::string hf_dir =
      mediapipe::file::JoinPath(cache_dir, "pocket_tts_hf");
  const std::string tokenizer_path =
      mediapipe::file::JoinPath(hf_dir, "tokenizer.model");
  MP_ASSERT_OK(WriteBytesFile(tokenizer_path, "dummy_sp_tokenizer"));
  MP_ASSERT_OK(WriteSafetensorsFile(
      mediapipe::file::JoinPath(hf_dir, "model.safetensors"),
      R"({"dummy.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})",
      /*payload_bytes=*/4));

  // One frame of PocketTTS KV cache: 2 * 1024 floats = 8192 bytes.
  constexpr size_t kOneFrameKvBytes = 2u * 1024u * sizeof(float);
  const std::string voice_header =
      absl::StrCat(R"({"transformer.layers.0.self_attn/cache":{)",
                   R"("dtype":"F32","shape":[2,1,1024],"data_offsets":[0,)",
                   kOneFrameKvBytes, "]}}");
  MP_ASSERT_OK(WriteSafetensorsFile(
      mediapipe::file::JoinPath(hf_dir, "embeddings", "alba.safetensors"),
      voice_header, kOneFrameKvBytes));
  MP_ASSERT_OK(WriteSafetensorsFile(
      mediapipe::file::JoinPath(hf_dir, "embeddings", "estelle.safetensors"),
      voice_header, kOneFrameKvBytes));

  MP_ASSERT_OK_AND_ASSIGN(std::string output_path,
                          EnsurePocketTtsLitertLmModel());
  EXPECT_EQ(output_path,
            mediapipe::file::JoinPath(cache_dir, kPocketTtsModelName));
  MP_EXPECT_OK(mediapipe::file::Exists(absl::StrCat(output_path, ".v4")));

  MP_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<::litert::lm::ModelResources> resources,
      OpenLitertLm(output_path));
  MP_ASSERT_OK_AND_ASSIGN(const ::litert::lm::proto::Text2SpeechMetadata* meta,
                          resources->GetText2SpeechMetadata());
  ASSERT_NE(meta, nullptr);
  EXPECT_EQ(meta->output_sample_rate(), kSampleRate24kHz);
  EXPECT_THAT(meta->supported_languages(), ElementsAre("en-US"));

  MP_ASSERT_OK_AND_ASSIGN(absl::string_view weights,
                          resources->GetGenericBinaryDataBuffer(
                              ::mediapipe::tasks::audio::text_to_speech::
                                  pocket_tts::kPocketTtsWeightsSectionName));
  EXPECT_TRUE(absl::StartsWith(weights, "PKTW"));

  // English voice is packed; non-English voice is skipped.
  MP_ASSERT_OK_AND_ASSIGN(absl::string_view alba,
                          resources->GetGenericBinaryDataBuffer("alba"));
  EXPECT_TRUE(absl::StartsWith(alba, "PKTV"));
  EXPECT_THAT(resources->GetGenericBinaryDataBuffer("estelle"),
              StatusIs(absl::StatusCode::kNotFound));

  // Second invocation reuses the .v4 cached output even after removing inputs.
  ASSERT_EQ(std::remove(tokenizer_path.c_str()), 0);
  MP_ASSERT_OK_AND_ASSIGN(std::string cached_path,
                          EnsurePocketTtsLitertLmModel());
  EXPECT_EQ(cached_path, output_path);
}

TEST(EvalBenchmarkUtilsTest,
     EnsurePhononLitertLmModelWritesEnglishMetadataAndDropsPlaceholders) {
  const std::string cache_dir =
      mediapipe::file::JoinPath(::testing::TempDir(), "phonon_pack_test");
  absl::SetFlag(&FLAGS_cache_dir, cache_dir);

  const std::string hf_dir = mediapipe::file::JoinPath(cache_dir, "phonon_hf");
  const std::string tokenizer_path =
      mediapipe::file::JoinPath(hf_dir, "tokenizer.model");
  MP_ASSERT_OK(WriteBytesFile(tokenizer_path, "dummy_sp_tokenizer"));
  MP_ASSERT_OK(WriteSafetensorsFile(
      mediapipe::file::JoinPath(hf_dir, "model.safetensors"),
      R"({"dummy.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
      /*payload_bytes=*/8));

  MP_ASSERT_OK_AND_ASSIGN(std::string output_path, EnsurePhononLitertLmModel());
  EXPECT_EQ(output_path,
            mediapipe::file::JoinPath(cache_dir, kPhononModelName));
  MP_EXPECT_OK(mediapipe::file::Exists(absl::StrCat(output_path, ".v4")));

  MP_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<::litert::lm::ModelResources> resources,
      OpenLitertLm(output_path));
  MP_ASSERT_OK_AND_ASSIGN(const ::litert::lm::proto::Text2SpeechMetadata* meta,
                          resources->GetText2SpeechMetadata());
  ASSERT_NE(meta, nullptr);
  EXPECT_EQ(meta->output_sample_rate(), kSampleRate24kHz);
  EXPECT_THAT(meta->supported_languages(), ElementsAre("en-US"));

  // Real text embedding table is packed; placeholder Kokoro-conflicting TFLite
  // sections are omitted.
  EXPECT_THAT(resources->GetTFLiteModelBuffer("tf_lite_text_embedding"),
              IsOk());
  EXPECT_THAT(resources->GetTFLiteModelBuffer("tf_lite_acoustic"), Not(IsOk()));
  EXPECT_THAT(resources->GetTFLiteModelBuffer("tf_lite_mtp_drafter"),
              Not(IsOk()));
  EXPECT_THAT(resources->GetTFLiteModelBuffer("tf_lite_vocoder"), Not(IsOk()));

  MP_ASSERT_OK_AND_ASSIGN(absl::string_view weights,
                          resources->GetGenericBinaryDataBuffer(
                              ::mediapipe::tasks::audio::text_to_speech::
                                  phonon::kPhononWeightsSectionName));
  EXPECT_TRUE(absl::StartsWith(weights, "PHNW"));

  for (absl::string_view voice :
       {"freya", "claire", "lukas", "sofia", "lucas"}) {
    EXPECT_THAT(resources->GetGenericBinaryDataBuffer(voice), IsOk())
        << "voice=" << voice;
  }

  // Second invocation reuses the .v4 cached output even after removing inputs.
  ASSERT_EQ(std::remove(tokenizer_path.c_str()), 0);
  MP_ASSERT_OK_AND_ASSIGN(std::string cached_path, EnsurePhononLitertLmModel());
  EXPECT_EQ(cached_path, output_path);
}

}  // namespace
}  // namespace mediapipe::tasks::audio::benchmarks
