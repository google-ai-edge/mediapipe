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

#ifndef MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_INTERNAL_H_
#define MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_INTERNAL_H_

#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/statusor.h"          // from @com_google_absl
#include "mediapipe/tasks/c/retrieval/semantic_retriever/sqlite_vector_store.h"

namespace mediapipe::tasks::c::retrieval::semantic_retriever {

std::string NormalizeSqliteDatabasePath(const char* database_path);

void PopulateRecordIdsResult(const std::vector<std::string>& cpp_ids,
                             struct MpRecordIdsResult* result);

absl::StatusOr<absl::flat_hash_map<std::string, std::string>>
ConvertMetadataMap(const struct MpKeyValuePair* metadata, int metadata_count);

}  // namespace mediapipe::tasks::c::retrieval::semantic_retriever

#endif  // MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_INTERNAL_H_
