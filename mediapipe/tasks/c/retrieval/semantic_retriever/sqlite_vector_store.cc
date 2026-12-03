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

#include "mediapipe/tasks/c/retrieval/semantic_retriever/sqlite_vector_store.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"            // from @com_google_absl
#include "absl/status/status_macros.h"     // from @com_google_absl
#include "absl/status/statusor.h"          // from @com_google_absl
#include "absl/strings/str_cat.h"          // from @com_google_absl
#include "absl/strings/string_view.h"      // from @com_google_absl
#include "absl/types/span.h"               // from @com_google_absl
#include "mediapipe/tasks/c/core/mp_status.h"
#include "mediapipe/tasks/c/core/mp_status_converter.h"
#include "mediapipe/tasks/c/retrieval/semantic_retriever/sqlite_vector_store_internal.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/memory_store.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/proto/memory.pb.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/sqlite_memory_store.h"

struct MpSqliteVectorStoreInternal {
  std::unique_ptr<::mediapipe::tasks::retrieval::MemoryStore> store;
  int dimension;
};

namespace mediapipe::tasks::c::retrieval::semantic_retriever {

namespace {

using ::mediapipe::tasks::retrieval::KeyValuePair;
using ::mediapipe::tasks::retrieval::MemoryRecord;
using ::mediapipe::tasks::retrieval::MemoryStore;
using ::mediapipe::tasks::retrieval::Metadata;
using ::mediapipe::tasks::retrieval::Part;

constexpr int kMaxSqliteVectorDimension =
    (std::numeric_limits<uint16_t>::max() - 4) / sizeof(float);

void PopulateCTaskPartFromProto(const Part& cpp_part, MpTaskPart* out_part) {
  *out_part = MpTaskPart{};
  const std::string& payload = cpp_part.has_text() ? cpp_part.text() : "";
  switch (cpp_part.kind()) {
    case Part::IMAGE:
      out_part->kind = kMpTaskPartImage;
      out_part->image_part.file_path =
          payload.empty() ? nullptr : strdup(payload.c_str());
      break;
    case Part::AUDIO:
      out_part->kind = kMpTaskPartAudio;
      out_part->audio_part.audio_path =
          payload.empty() ? nullptr : strdup(payload.c_str());
      break;
    case Part::TEXT:
    default:
      out_part->kind = kMpTaskPartText;
      out_part->text_part.text = strdup(payload.c_str());
      break;
  }
}

void PopulateVectorStoreRecordsResult(
    const std::vector<MemoryRecord>& cpp_records,
    struct MpVectorStoreRecordsResult* result) {
  result->records_count = static_cast<uint32_t>(cpp_records.size());
  if (cpp_records.empty()) {
    result->records = nullptr;
    return;
  }
  auto* records = new MpVectorStoreRecord[cpp_records.size()];
  for (size_t i = 0; i < cpp_records.size(); ++i) {
    const MemoryRecord& cpp_rec = cpp_records[i];
    MpVectorStoreRecord& c_rec = records[i];
    c_rec = MpVectorStoreRecord{};
    c_rec.id = strdup(cpp_rec.record_id().c_str());

    if (cpp_rec.parts_size() > 0) {
      c_rec.parts_count = cpp_rec.parts_size();
      auto* parts = new MpTaskPart[c_rec.parts_count];
      for (int j = 0; j < c_rec.parts_count; ++j) {
        PopulateCTaskPartFromProto(cpp_rec.parts(j), &parts[j]);
      }
      c_rec.parts = parts;
    } else {
      c_rec.parts_count = 1;
      auto* parts = new MpTaskPart[1];
      parts[0] = MpTaskPart{};
      const std::string& payload = cpp_rec.text();
      if (cpp_rec.content_type() == "IMAGE") {
        parts[0].kind = kMpTaskPartImage;
        parts[0].image_part.file_path =
            payload.empty() ? nullptr : strdup(payload.c_str());
      } else if (cpp_rec.content_type() == "AUDIO") {
        parts[0].kind = kMpTaskPartAudio;
        parts[0].audio_part.audio_path =
            payload.empty() ? nullptr : strdup(payload.c_str());
      } else {
        parts[0].kind = kMpTaskPartText;
        parts[0].text_part.text = strdup(payload.c_str());
      }
      c_rec.parts = parts;
    }

    if (cpp_rec.embeddings_size() > 0) {
      c_rec.embeddings_count = cpp_rec.embeddings_size();
      auto* embeddings = new float[c_rec.embeddings_count];
      std::memcpy(embeddings, cpp_rec.embeddings().data(),
                  sizeof(float) * static_cast<size_t>(c_rec.embeddings_count));
      c_rec.embeddings = embeddings;
    }

    c_rec.has_similarity_score = cpp_rec.has_similarity_score();
    c_rec.similarity_score =
        cpp_rec.has_similarity_score() ? cpp_rec.similarity_score() : 0.0f;

    if (cpp_rec.has_metadata() &&
        !cpp_rec.metadata().key_value_pairs().empty()) {
      c_rec.metadata_count = cpp_rec.metadata().key_value_pairs_size();
      auto* meta = new MpKeyValuePair[c_rec.metadata_count];
      for (int j = 0; j < c_rec.metadata_count; ++j) {
        const KeyValuePair& pair = cpp_rec.metadata().key_value_pairs(j);
        meta[j].key = strdup(pair.key().c_str());
        meta[j].value = strdup(pair.value().c_str());
      }
      c_rec.metadata = meta;
    }

    if (!cpp_rec.parent_id().empty()) {
      c_rec.parent_id = strdup(cpp_rec.parent_id().c_str());
    }

    if (cpp_rec.child_ids_size() > 0) {
      c_rec.child_ids_count = cpp_rec.child_ids_size();
      auto* child_ids = new const char*[c_rec.child_ids_count];
      for (int j = 0; j < c_rec.child_ids_count; ++j) {
        child_ids[j] = strdup(cpp_rec.child_ids(j).c_str());
      }
      c_rec.child_ids = child_ids;
    }
  }
  result->records = records;
}

absl::StatusOr<MemoryRecord> ConvertVectorStoreRecord(
    const MpVectorStoreRecord& c_rec, int expected_dimension) {
  if (c_rec.id == nullptr || c_rec.id[0] == '\0') {
    return absl::InvalidArgumentError("Record id cannot be empty.");
  }
  if (c_rec.parts == nullptr || c_rec.parts_count <= 0) {
    return absl::InvalidArgumentError("Record content cannot be empty.");
  }

  MemoryRecord cpp_record;
  cpp_record.set_record_id(c_rec.id);

  if (c_rec.child_ids_count < 0) {
    return absl::InvalidArgumentError("child_ids_count must be non-negative.");
  }
  if (c_rec.child_ids_count > 0 && c_rec.child_ids == nullptr) {
    return absl::InvalidArgumentError(
        "child_ids must be non-null when child_ids_count is positive.");
  }
  for (int j = 0; j < c_rec.child_ids_count; ++j) {
    if (c_rec.child_ids[j] == nullptr || c_rec.child_ids[j][0] == '\0') {
      return absl::InvalidArgumentError("Child id cannot be empty.");
    }
    cpp_record.add_child_ids(c_rec.child_ids[j]);
  }

  const bool is_unembedded_parent = !cpp_record.child_ids().empty() &&
                                    c_rec.embeddings == nullptr &&
                                    c_rec.embeddings_count == 0;
  if (!is_unembedded_parent && (c_rec.embeddings == nullptr ||
                                c_rec.embeddings_count != expected_dimension)) {
    return absl::InvalidArgumentError(
        "Embedding dimension does not match configured dimension.");
  }

  if (c_rec.embeddings != nullptr && c_rec.embeddings_count > 0) {
    cpp_record.mutable_embeddings()->Add(
        c_rec.embeddings, c_rec.embeddings + c_rec.embeddings_count);
  }

  if (c_rec.parts_count == 1) {
    const MpTaskPart& single = c_rec.parts[0];
    switch (single.kind) {
      case kMpTaskPartImage:
        cpp_record.set_content_type("IMAGE");
        cpp_record.set_text(
            absl::NullSafeStringView(single.image_part.file_path));
        break;
      case kMpTaskPartAudio:
        cpp_record.set_content_type("AUDIO");
        cpp_record.set_text(
            absl::NullSafeStringView(single.audio_part.audio_path));
        break;
      case kMpTaskPartText:
      default:
        cpp_record.set_content_type("TEXT");
        cpp_record.set_text(absl::NullSafeStringView(single.text_part.text));
        break;
    }
  }

  for (int j = 0; j < c_rec.parts_count; ++j) {
    const MpTaskPart& c_part = c_rec.parts[j];
    Part* cpp_part = cpp_record.add_parts();
    switch (c_part.kind) {
      case kMpTaskPartImage:
        cpp_part->set_kind(Part::IMAGE);
        cpp_part->set_text(
            absl::NullSafeStringView(c_part.image_part.file_path));
        break;
      case kMpTaskPartAudio:
        cpp_part->set_kind(Part::AUDIO);
        cpp_part->set_text(
            absl::NullSafeStringView(c_part.audio_part.audio_path));
        break;
      case kMpTaskPartText:
      default:
        cpp_part->set_kind(Part::TEXT);
        cpp_part->set_text(absl::NullSafeStringView(c_part.text_part.text));
        break;
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<std::string, std::string> validated_metadata),
      ConvertMetadataMap(c_rec.metadata, c_rec.metadata_count));
  if (!validated_metadata.empty()) {
    Metadata* cpp_meta = cpp_record.mutable_metadata();
    for (const auto& [key, value] : validated_metadata) {
      KeyValuePair* pair = cpp_meta->add_key_value_pairs();
      pair->set_key(key);
      pair->set_value(value);
    }
  }

  if (c_rec.parent_id != nullptr && c_rec.parent_id[0] != '\0') {
    cpp_record.set_parent_id(c_rec.parent_id);
  }

  return cpp_record;
}

void CppSemanticRetrieverCloseRecordIdsResult(
    struct MpRecordIdsResult* result) {
  if (result == nullptr) {
    return;
  }
  if (result->ids != nullptr) {
    for (uint32_t i = 0; i < result->ids_count; ++i) {
      free(result->ids[i]);
    }
    delete[] result->ids;
    result->ids = nullptr;
  }
  result->ids_count = 0;
}

}  // namespace

std::string NormalizeSqliteDatabasePath(const char* database_path) {
  absl::string_view path = absl::NullSafeStringView(database_path);
  return path == ":memory:" ? "" : std::string(path);
}

void PopulateRecordIdsResult(const std::vector<std::string>& cpp_ids,
                             struct MpRecordIdsResult* result) {
  result->ids_count = static_cast<uint32_t>(cpp_ids.size());
  if (cpp_ids.empty()) {
    result->ids = nullptr;
    return;
  }
  result->ids = new char*[cpp_ids.size()];
  for (size_t i = 0; i < cpp_ids.size(); ++i) {
    result->ids[i] = strdup(cpp_ids[i].c_str());
  }
}

absl::StatusOr<absl::flat_hash_map<std::string, std::string>>
ConvertMetadataMap(const struct MpKeyValuePair* metadata, int metadata_count) {
  absl::flat_hash_map<std::string, std::string> cpp_metadata;
  if (metadata_count < 0) {
    return absl::InvalidArgumentError("metadata_count must be non-negative.");
  }
  if (metadata_count == 0) {
    return cpp_metadata;
  }
  if (metadata == nullptr) {
    return absl::InvalidArgumentError(
        "metadata must be non-null when metadata_count is positive.");
  }
  cpp_metadata.reserve(static_cast<size_t>(metadata_count));
  for (int i = 0; i < metadata_count; ++i) {
    if (metadata[i].key == nullptr || metadata[i].value == nullptr) {
      return absl::InvalidArgumentError(
          "metadata key and value must be non-null.");
    }
    auto [it, inserted] =
        cpp_metadata.try_emplace(metadata[i].key, metadata[i].value);
    if (!inserted && it->second != metadata[i].value) {
      return absl::InvalidArgumentError(
          "Conflicting duplicate keys in metadata.");
    }
  }
  return cpp_metadata;
}

absl::Status CppSqliteVectorStoreCreate(const char* database_path,
                                        int embedding_dimension,
                                        MpSqliteVectorStorePtr* store) {
  if (store == nullptr) {
    return absl::InvalidArgumentError("Output store pointer cannot be null.");
  }
  *store = nullptr;
  if (embedding_dimension <= 0 ||
      embedding_dimension > kMaxSqliteVectorDimension) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Embedding dimension must be in [1, ", kMaxSqliteVectorDimension,
        "], got ", embedding_dimension, "."));
  }
  std::string normalized_path = NormalizeSqliteDatabasePath(database_path);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<MemoryStore> memory_store,
      ::mediapipe::tasks::retrieval::SqliteMemoryStore::Create(
          normalized_path, embedding_dimension));
  *store = new MpSqliteVectorStoreInternal{
      .store = std::move(memory_store),
      .dimension = embedding_dimension,
  };
  return absl::OkStatus();
}

absl::Status CppSqliteVectorStoreUpsert(
    MpSqliteVectorStorePtr store, const struct MpVectorStoreRecord* records,
    int records_count) {
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  if (records_count == 0) {
    return absl::OkStatus();
  }
  if (records == nullptr || records_count < 0) {
    return absl::InvalidArgumentError(
        "Records pointer must be non-null when records_count is non-zero.");
  }

  std::vector<MemoryRecord> cpp_records;
  cpp_records.reserve(static_cast<size_t>(records_count));
  for (int i = 0; i < records_count; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        MemoryRecord cpp_record,
        ConvertVectorStoreRecord(records[i], store->dimension));
    cpp_records.push_back(std::move(cpp_record));
  }

  absl::flat_hash_map<std::string, size_t> last_index_by_id;
  last_index_by_id.reserve(cpp_records.size());
  for (size_t i = 0; i < cpp_records.size(); ++i) {
    last_index_by_id[cpp_records[i].record_id()] = i;
  }

  std::vector<MemoryRecord> deduped_records;
  deduped_records.reserve(last_index_by_id.size());
  std::vector<std::string> distinct_ids;
  distinct_ids.reserve(last_index_by_id.size());
  for (size_t i = 0; i < cpp_records.size(); ++i) {
    if (last_index_by_id[cpp_records[i].record_id()] == i) {
      distinct_ids.push_back(cpp_records[i].record_id());
      deduped_records.push_back(std::move(cpp_records[i]));
    }
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<MemoryRecord> existing_records,
                        store->store->GetRecords(distinct_ids));
  std::vector<std::string> ids_to_delete = distinct_ids;
  for (const MemoryRecord& existing : existing_records) {
    for (const std::string& child_id : existing.child_ids()) {
      if (!child_id.empty() &&
          last_index_by_id.try_emplace(child_id, cpp_records.size()).second) {
        ids_to_delete.push_back(child_id);
      }
    }
  }
  for (const std::string& id_to_delete : ids_to_delete) {
    ABSL_RETURN_IF_ERROR(store->store->DeleteById(id_to_delete));
  }

  return store->store->InsertBatch(absl::MakeConstSpan(deduped_records));
}

absl::Status CppSqliteVectorStoreSearch(
    MpSqliteVectorStorePtr store, const float* query_embedding,
    int query_embedding_size, int limit, float min_similarity_score,
    const struct MpKeyValuePair* metadata_filter, int metadata_filter_count,
    struct MpVectorStoreRecordsResult* result) {
  if (result == nullptr) {
    return absl::InvalidArgumentError("Output result pointer cannot be null.");
  }
  *result = MpVectorStoreRecordsResult{};
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  if (query_embedding == nullptr || query_embedding_size <= 0 || limit <= 0) {
    return absl::InvalidArgumentError(
        "query_embedding must be non-empty and limit must be positive.");
  }
  if (query_embedding_size != store->dimension) {
    return absl::InvalidArgumentError(
        "Embedding dimension does not match configured dimension.");
  }

  std::vector<float> cpp_query(query_embedding,
                               query_embedding + query_embedding_size);
  ABSL_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<std::string, std::string> cpp_filter),
      ConvertMetadataMap(metadata_filter, metadata_filter_count));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<MemoryRecord> cpp_records,
      store->store->GetNearestRecords(std::move(cpp_query), limit,
                                      min_similarity_score, cpp_filter));
  PopulateVectorStoreRecordsResult(cpp_records, result);
  return absl::OkStatus();
}

absl::Status CppSqliteVectorStoreGetRecords(
    MpSqliteVectorStorePtr store, const char* const* ids, int ids_count,
    struct MpVectorStoreRecordsResult* result) {
  if (result == nullptr) {
    return absl::InvalidArgumentError("Output result pointer cannot be null.");
  }
  *result = MpVectorStoreRecordsResult{};
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  if (ids_count == 0) {
    return absl::OkStatus();
  }
  if (ids == nullptr || ids_count < 0) {
    return absl::InvalidArgumentError(
        "ids must be non-null when ids_count is non-zero.");
  }

  std::vector<std::string> cpp_ids;
  cpp_ids.reserve(static_cast<size_t>(ids_count));
  for (int i = 0; i < ids_count; ++i) {
    if (ids[i] == nullptr || ids[i][0] == '\0') {
      return absl::InvalidArgumentError("Record id cannot be empty.");
    }
    cpp_ids.emplace_back(ids[i]);
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<MemoryRecord> cpp_records,
                        store->store->GetRecords(cpp_ids));
  PopulateVectorStoreRecordsResult(cpp_records, result);
  return absl::OkStatus();
}

absl::Status CppSqliteVectorStoreGetAllRecordIds(
    MpSqliteVectorStorePtr store, struct MpRecordIdsResult* result) {
  if (result == nullptr) {
    return absl::InvalidArgumentError("Output result pointer cannot be null.");
  }
  *result = MpRecordIdsResult{};
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<std::string> cpp_ids,
                        store->store->GetAllRecordIds());
  PopulateRecordIdsResult(cpp_ids, result);
  return absl::OkStatus();
}

absl::Status CppSqliteVectorStoreDeleteByIds(MpSqliteVectorStorePtr store,
                                             const char* const* ids,
                                             int ids_count) {
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  if (ids_count == 0) {
    return absl::OkStatus();
  }
  if (ids == nullptr || ids_count < 0) {
    return absl::InvalidArgumentError(
        "ids must be non-null when ids_count is non-zero.");
  }
  for (int i = 0; i < ids_count; ++i) {
    if (ids[i] == nullptr || ids[i][0] == '\0') {
      return absl::InvalidArgumentError("Record id cannot be empty.");
    }
  }
  for (int i = 0; i < ids_count; ++i) {
    ABSL_RETURN_IF_ERROR(store->store->DeleteById(ids[i]));
  }
  return absl::OkStatus();
}

absl::Status CppSqliteVectorStoreDeleteByMetadata(
    MpSqliteVectorStorePtr store, const struct MpKeyValuePair* metadata_filter,
    int metadata_filter_count) {
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  ABSL_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<std::string, std::string> cpp_filter),
      ConvertMetadataMap(metadata_filter, metadata_filter_count));
  if (cpp_filter.empty()) {
    return absl::InvalidArgumentError("metadata_filter cannot be empty.");
  }
  return store->store->DeleteByMetadata(cpp_filter);
}

absl::Status CppSqliteVectorStoreDeleteAll(MpSqliteVectorStorePtr store) {
  if (store == nullptr || store->store == nullptr) {
    return absl::InvalidArgumentError("Vector store is null or closed.");
  }
  return store->store->DeleteAll();
}

void CppSqliteVectorStoreCloseRecordsResult(
    struct MpVectorStoreRecordsResult* result) {
  if (result == nullptr) {
    return;
  }
  if (result->records != nullptr) {
    for (uint32_t i = 0; i < result->records_count; ++i) {
      MpVectorStoreRecord& rec = result->records[i];
      free(const_cast<char*>(rec.id));
      if (rec.parts != nullptr) {
        for (int j = 0; j < rec.parts_count; ++j) {
          free(const_cast<char*>(rec.parts[j].text_part.text));
          free(const_cast<char*>(rec.parts[j].image_part.file_path));
          free(const_cast<char*>(rec.parts[j].audio_part.audio_path));
        }
        delete[] rec.parts;
      }
      delete[] rec.embeddings;
      if (rec.metadata != nullptr) {
        for (int j = 0; j < rec.metadata_count; ++j) {
          free(const_cast<char*>(rec.metadata[j].key));
          free(const_cast<char*>(rec.metadata[j].value));
        }
        delete[] rec.metadata;
      }
      free(const_cast<char*>(rec.parent_id));
      if (rec.child_ids != nullptr) {
        for (int j = 0; j < rec.child_ids_count; ++j) {
          free(const_cast<char*>(rec.child_ids[j]));
        }
        delete[] rec.child_ids;
      }
    }
    delete[] result->records;
    result->records = nullptr;
  }
  result->records_count = 0;
}

absl::Status CppSqliteVectorStoreClose(MpSqliteVectorStorePtr store) {
  delete store;
  return absl::OkStatus();
}

}  // namespace mediapipe::tasks::c::retrieval::semantic_retriever

extern "C" {

MP_EXPORT void MpSemanticRetrieverCloseRecordIdsResult(
    struct MpRecordIdsResult* result) {
  mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSemanticRetrieverCloseRecordIdsResult(result);
}

MP_EXPORT MpStatus MpSqliteVectorStoreCreate(const char* database_path,
                                             int embedding_dimension,
                                             MpSqliteVectorStorePtr* store,
                                             char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreCreate(database_path, embedding_dimension, store);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreUpsert(
    MpSqliteVectorStorePtr store, const struct MpVectorStoreRecord* records,
    int records_count, char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreUpsert(store, records, records_count);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreSearch(
    MpSqliteVectorStorePtr store, const float* query_embedding,
    int query_embedding_size, int limit, float min_similarity_score,
    const struct MpKeyValuePair* metadata_filter, int metadata_filter_count,
    struct MpVectorStoreRecordsResult* result, char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreSearch(store, query_embedding, query_embedding_size,
                                 limit, min_similarity_score, metadata_filter,
                                 metadata_filter_count, result);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreGetRecords(
    MpSqliteVectorStorePtr store, const char* const* ids, int ids_count,
    struct MpVectorStoreRecordsResult* result, char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreGetRecords(store, ids, ids_count, result);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreGetAllRecordIds(
    MpSqliteVectorStorePtr store, struct MpRecordIdsResult* result,
    char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreGetAllRecordIds(store, result);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreDeleteByIds(MpSqliteVectorStorePtr store,
                                                  const char* const* ids,
                                                  int ids_count,
                                                  char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreDeleteByIds(store, ids, ids_count);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreDeleteByMetadata(
    MpSqliteVectorStorePtr store, const struct MpKeyValuePair* metadata_filter,
    int metadata_filter_count, char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreDeleteByMetadata(store, metadata_filter,
                                           metadata_filter_count);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT MpStatus MpSqliteVectorStoreDeleteAll(MpSqliteVectorStorePtr store,
                                                char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreDeleteAll(store);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT void MpSqliteVectorStoreCloseRecordsResult(
    struct MpVectorStoreRecordsResult* result) {
  mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreCloseRecordsResult(result);
}

MP_EXPORT MpStatus MpSqliteVectorStoreClose(MpSqliteVectorStorePtr store,
                                            char** error_msg) {
  absl::Status status = mediapipe::tasks::c::retrieval::semantic_retriever::
      CppSqliteVectorStoreClose(store);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

}  // extern "C"
