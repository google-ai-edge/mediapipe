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

#import <Foundation/Foundation.h>

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>

#include "absl/log/absl_log.h"          // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/match.h"         // from @com_google_absl
#include "absl/strings/string_view.h"   // from @com_google_absl
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/util/resource_util.h"

namespace mediapipe {

namespace {
NSString* ToNSString(absl::string_view str) {
  if (absl::StrContains(str, '\0')) {
    return nil;
  }
  return [NSString stringWithUTF8String:std::string(str).c_str()];
}

absl::StatusOr<std::string> PathToResourceAsFileInternal(
    absl::string_view path) {
  NSString* ns_path = ToNSString(path);
  if (ns_path == nil) {
    return absl::InvalidArgumentError(
        "path is not valid UTF-8 or contains an embedded NUL");
  }
  Class mediapipeGraphClass = NSClassFromString(@"MPPGraph");
  NSString* resource_dir =
      [[NSBundle bundleForClass:mediapipeGraphClass] resourcePath];
  if (resource_dir == nil) {
    return absl::NotFoundError("bundle resourcePath is nil");
  }
  NSString* resolved_ns_path =
      [resource_dir stringByAppendingPathComponent:ns_path];
  NSData* utf8_data = [resolved_ns_path dataUsingEncoding:NSUTF8StringEncoding];
  if (utf8_data == nil) {
    return absl::InternalError("failed to encode resolved path as UTF-8");
  }
  std::string resolved_path =
      utf8_data.bytes ? std::string(static_cast<const char*>(utf8_data.bytes),
                                    utf8_data.length)
                      : std::string();
  RET_CHECK([[NSFileManager defaultManager] fileExistsAtPath:resolved_ns_path])
      << "cannot find file: " << resolved_path;
  return resolved_path;
}
}  // namespace

namespace internal {
absl::Status DefaultGetResourceContents(const std::string& path,
                                        std::string* output,
                                        bool read_as_binary) {
  if (!read_as_binary) {
    ABSL_LOG(WARNING)
        << "Setting \"read_as_binary\" to false is a no-op on ios.";
  }
  ABSL_ASSIGN_OR_RETURN(std::string full_path, PathToResourceAsFile(path));
  return file::GetContents(full_path, output, read_as_binary);
}
}  // namespace internal

absl::StatusOr<std::string> PathToResourceAsFile(absl::string_view path,
                                                 bool /*shadow_copy*/) {
  if (absl::StrContains(path, '\0')) {
    return absl::InvalidArgumentError("path contains an embedded NUL");
  }

  // Return full path.
  if (absl::StartsWith(path, "/")) {
    return std::string(path);
  }

  // Try to load a relative path or a base filename as is.
  {
    auto status_or_path = PathToResourceAsFileInternal(path);
    if (status_or_path.ok()) {
      ABSL_LOG(INFO) << "Successfully loaded: " << path;
      return status_or_path;
    }
  }

  // If that fails, assume it was a relative path, and try just the base name.
  {
    const size_t last_slash_idx = path.find_last_of("\\/");
    RET_CHECK(last_slash_idx != absl::string_view::npos)
        << path << " doesn't have a slash in it";  // Make sure it's a path.
    auto base_name = path.substr(last_slash_idx + 1);
    auto status_or_path = PathToResourceAsFileInternal(base_name);
    if (status_or_path.ok()) {
      ABSL_LOG(INFO) << "Successfully loaded: " << base_name;
      return status_or_path;
    }
  }

  // Try the test environment.
  {
    absl::string_view workspace = "mediapipe";
    const char* test_srcdir = std::getenv("TEST_SRCDIR");
    auto test_path =
        file::JoinPath(test_srcdir ? test_srcdir : "", workspace, path);
    NSString* ns_test_path = ToNSString(test_path);
    if (ns_test_path != nil &&
        [[NSFileManager defaultManager] fileExistsAtPath:ns_test_path]) {
      ABSL_LOG(INFO) << "Successfully loaded: " << test_path;
      return test_path;
    }
  }

  return std::string(path);
}

}  // namespace mediapipe
