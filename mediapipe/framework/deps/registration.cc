// Copyright 2019 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "mediapipe/framework/deps/registration.h"

#include <memory>
#include <string>

#include "absl/base/no_destructor.h"       // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_check.h"           // from @com_google_absl
#include "absl/strings/string_view.h"      // from @com_google_absl
#include "absl/synchronization/mutex.h"    // from @com_google_absl

namespace mediapipe {

namespace {

// List of namespaces that can register calculators inside the namespace
// and still refer to them using an unqualified name.  This allowlist
// is meant to facilitate migration from unqualified to fully qualified
// calculator names.
constexpr char const* kTopNamespaces[] = {
    "mediapipe",
};

template <size_t SIZE, class T>
inline size_t array_size(T (&arr)[SIZE]) {
  return SIZE;
}

}  // namespace

namespace registration_internal {

void* GetOrCreateGlobalRegistry(absl::string_view key, void* (*factory)()) {
  struct RegistryEntry {
    absl::Mutex init_mutex;
    void* instance ABSL_GUARDED_BY(init_mutex) = nullptr;
  };
  static absl::NoDestructor<absl::Mutex> map_mutex;
  static absl::NoDestructor<
      absl::flat_hash_map<std::string, std::unique_ptr<RegistryEntry>>>
      registries;
  RegistryEntry* entry = nullptr;
  {
    absl::MutexLock map_lock(*map_mutex);
    auto it = registries->find(key);
    if (it == registries->end()) {
      it = registries->emplace(key, std::make_unique<RegistryEntry>()).first;
    }
    entry = it->second.get();
  }
  // Run `factory()` under the per-key mutex rather than `map_mutex` so a
  // registry constructor that touches another registry cannot deadlock, and
  // only store non-null results so failed/throwing factories never poison the
  // cache with nullptr.
  absl::MutexLock entry_lock(entry->init_mutex);
  if (entry->instance == nullptr) {
    void* instance = factory();
    ABSL_CHECK_NE(instance, nullptr)
        << "Registry factory returned null for key: " << key;
    entry->instance = instance;
  }
  return entry->instance;
}

}  // namespace registration_internal

/*static*/
const absl::flat_hash_set<std::string>& NamespaceAllowlist::TopNamespaces() {
  static absl::flat_hash_set<std::string>* result =
      new absl::flat_hash_set<std::string>(
          kTopNamespaces, kTopNamespaces + array_size(kTopNamespaces));
  return *result;
}

}  // namespace mediapipe
