// Copyright 2026 The MediaPipe Authors.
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

#include "mediapipe/framework/tool/type_util.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "mediapipe/framework/port.h"

namespace mediapipe {
#if MEDIAPIPE_HAS_RTTI
namespace {

constexpr int kMaxParserDepth = 256;

bool IsLowerHexDigit(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

bool IsSimpleBuiltin(char c) {
  return c != '\0' && std::strchr("vwbcahstijlmxynofdegz", c) != nullptr;
}

// Fail-closed recursive-descent validator for concrete Itanium C++ ABI `<type>`
// manglings. Returns true only when the entire mangled type name is a
// recognized external-linkage type with no anonymous-namespace
// (`_GLOBAL__N_...`), function-local (`Z`), closure/unnamed (`Ul`/`Ut`/
// `$_<digits>`), or internal-linkage (`L`) components. Any unrecognized,
// truncated, or overly deep construct fails closed (treated as local so
// `CrossDylibRttiImpl` falls back to pointer identity and cannot cause type
// confusion).
//
// Intentionally limited to concrete C++/Objective-C++ types that appear in
// MediaPipe `typeid(T).name()` strings; dependent-only and rare C99/C23/TM
// productions (`Dp`, `Ts`/`Tu`/`Te`, `Da`/`Dc`, `Dw`, `Dx`, `Dd`/`De`/`Df`,
// `DB`/`DU`, `C`/`G`, `H`, `u`) are omitted and fail closed safely.
//
// Self-contained rather than reusing `abi::__cxa_demangle` (which strips
// internal-linkage `L` markers from template arguments) or Abseil's internal
// demangler (which targets full `_Z` symbols rather than bare
// `std::type_info::name()` `<type>` encodings).
class ExternalItaniumTypeParser {
 public:
  explicit ExternalItaniumTypeParser(const char* name) : cursor_(name) {}

  bool ParseFullType() { return ParseType() && *cursor_ == '\0'; }

 private:
  class DepthGuard {
   public:
    explicit DepthGuard(int* depth)
        : depth_(depth), ok_(*depth < kMaxParserDepth) {
      ++(*depth_);
    }
    ~DepthGuard() { --(*depth_); }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;

    bool ok() const { return ok_; }

   private:
    int* depth_;
    bool ok_;
  };

  void ConsumeCvQualifiers() {
    if (*cursor_ == 'r') ++cursor_;
    if (*cursor_ == 'V') ++cursor_;
    if (*cursor_ == 'K') ++cursor_;
  }

  // Parses `<source-name> ::= <positive length number> <identifier>`,
  // rejecting anonymous namespaces (`_GLOBAL_[_.$]N...`) and compiler-synthetic
  // internal-linkage unnamed/closure names (Clang `$_<digits>`, GCC `.<name>`
  // such as `._anon_<N>` / `._<N>`, and GCC `__anon_<digits>`).
  bool ParseExternalSourceName() {
    if (*cursor_ < '1' || *cursor_ > '9') return false;
    size_t length = 0;
    while (*cursor_ >= '0' && *cursor_ <= '9') {
      size_t digit = static_cast<size_t>(*cursor_ - '0');
      if (length > (std::numeric_limits<size_t>::max() - digit) / 10) {
        return false;
      }
      length = length * 10 + digit;
      ++cursor_;
    }
    const char* start = cursor_;
    size_t consumed = 0;
    while (consumed < length && *cursor_ != '\0') {
      ++cursor_;
      ++consumed;
    }
    if (consumed != length) return false;
    if (length >= 10 && std::memcmp(start, "_GLOBAL_", 8) == 0 &&
        (start[8] == '_' || start[8] == '.' || start[8] == '$') &&
        start[9] == 'N') {
      return false;
    }
    if (length >= 1 && start[0] == '.') {
      return false;
    }
    if (length >= 3 && start[0] == '$' && start[1] == '_' && start[2] >= '0' &&
        start[2] <= '9') {
      return false;
    }
    if (length >= 8 && std::memcmp(start, "__anon_", 7) == 0 &&
        start[7] >= '0' && start[7] <= '9') {
      return false;
    }
    return true;
  }

  // Parses `<abi-tags> ::= (B <source-name>)*`.
  bool ParseAbiTags() {
    while (*cursor_ == 'B') {
      ++cursor_;
      if (!ParseExternalSourceName()) return false;
    }
    return true;
  }

  // Parses `<substitution>` (excluding `St`, which only prefixes names).
  bool ParseSubstitution() {
    if (*cursor_ != 'S') return false;
    char next = cursor_[1];
    if (next == 'a' || next == 'b' || next == 's' || next == 'i' ||
        next == 'o' || next == 'd') {
      cursor_ += 2;
      return ParseAbiTags();
    }
    ++cursor_;
    while ((*cursor_ >= '0' && *cursor_ <= '9') ||
           (*cursor_ >= 'A' && *cursor_ <= 'Z')) {
      ++cursor_;
    }
    if (*cursor_ != '_') return false;
    ++cursor_;
    return true;
  }

  // Parses `<nested-name> ::= N [<qualifiers>] <prefix> <unqualified-name> E`
  // (or `... <template-args> E`), rejecting local (`Z`), internal-linkage
  // (`L`), closure/unnamed (`Ul`/`Ut`), and unsupported components.
  bool ParseNestedName() {
    if (*cursor_ != 'N') return false;
    ++cursor_;
    ConsumeCvQualifiers();
    if (*cursor_ == 'R' || *cursor_ == 'O') ++cursor_;
    bool has_prefix = false;
    bool prev_was_template_args = false;
    while (*cursor_ != 'E') {
      if (*cursor_ == '\0') return false;
      if (*cursor_ == 'S') {
        if (has_prefix) return false;
        if (cursor_[1] == 't') {
          cursor_ += 2;
        } else if (!ParseSubstitution()) {
          return false;
        }
        has_prefix = true;
        prev_was_template_args = false;
      } else if (*cursor_ == 'I') {
        if (!has_prefix || prev_was_template_args) return false;
        if (!ParseTemplateArgs()) return false;
        prev_was_template_args = true;
      } else if (*cursor_ >= '1' && *cursor_ <= '9') {
        if (!ParseExternalSourceName() || !ParseAbiTags()) return false;
        has_prefix = true;
        prev_was_template_args = false;
      } else {
        return false;
      }
    }
    if (!has_prefix) return false;
    ++cursor_;
    return true;
  }

  // Parses `<name>` (unscoped or nested, with optional template args),
  // rejecting `<local-name>` (`Z`) and internal-linkage (`L`) prefixes.
  bool ParseName() {
    if (*cursor_ == 'N') return ParseNestedName();
    if (*cursor_ == 'Z') return false;
    if (*cursor_ == 'S' && cursor_[1] == 't') cursor_ += 2;
    if (!ParseExternalSourceName() || !ParseAbiTags()) return false;
    if (*cursor_ == 'I') return ParseTemplateArgs();
    return true;
  }

  // Parses `<expr-primary> ::= L ... E`, rejecting internal-linkage symbol
  // references (`L_ZL...`, `L_ZN...L...`) and any nested local types.
  bool ParseExprPrimary() {
    DepthGuard guard(&depth_);
    if (!guard.ok()) return false;
    if (*cursor_ != 'L') return false;
    ++cursor_;
    if (*cursor_ == '_' && cursor_[1] == 'Z') {
      cursor_ += 2;
      if (!ParseName()) return false;
      // Optional parameter types for external function-pointer NTTPs.
      while (*cursor_ != 'E') {
        if (*cursor_ == '\0' || !ParseType()) return false;
      }
      ++cursor_;
      return true;
    }
    if (*cursor_ == 'b') {
      if ((cursor_[1] == '0' || cursor_[1] == '1') && cursor_[2] == 'E') {
        cursor_ += 3;
        return true;
      }
      return false;
    }
    if (*cursor_ == 'D' && cursor_[1] == 'n') {
      cursor_ += 2;
      if (*cursor_ == '0') ++cursor_;
      if (*cursor_ != 'E') return false;
      ++cursor_;
      return true;
    }
    if (*cursor_ == 'f' || *cursor_ == 'd' || *cursor_ == 'e' ||
        *cursor_ == 'g') {
      ++cursor_;
      if (!IsLowerHexDigit(*cursor_)) return false;
      while (IsLowerHexDigit(*cursor_)) ++cursor_;
      if (*cursor_ != 'E') return false;
      ++cursor_;
      return true;
    }
    // Fail closed on string (`LA...E`), lambda (`LUl...E`), and invalid `LT...`
    // primary expressions.
    if (*cursor_ == 'A' || *cursor_ == 'U' || *cursor_ == 'T') return false;
    // Integer, char, typed-null-pointer, extended-float, or enum literal:
    // `L <type> <value> E`.
    bool is_hex_float =
        (*cursor_ == 'D' && (cursor_[1] == 'F' || cursor_[1] == 'h'));
    if (!ParseType()) return false;
    if (is_hex_float) {
      if (!IsLowerHexDigit(*cursor_)) return false;
      while (IsLowerHexDigit(*cursor_)) ++cursor_;
    } else {
      if (*cursor_ == 'n') ++cursor_;
      if (*cursor_ < '0' || *cursor_ > '9') return false;
      while (*cursor_ >= '0' && *cursor_ <= '9') ++cursor_;
    }
    if (*cursor_ != 'E') return false;
    ++cursor_;
    return true;
  }

  // Parses `<template-arg>`: type, argument pack (`J...E`), primary literal
  // (`L...E`), or address-of external symbol (`XadL...EE`).
  bool ParseTemplateArg() {
    DepthGuard guard(&depth_);
    if (!guard.ok()) return false;
    if (*cursor_ == 'J') {
      ++cursor_;
      while (*cursor_ != 'E') {
        if (*cursor_ == '\0' || !ParseTemplateArg()) return false;
      }
      ++cursor_;
      return true;
    }
    if (*cursor_ == 'L') return ParseExprPrimary();
    if (*cursor_ == 'X') {
      if (cursor_[1] == 'a' && cursor_[2] == 'd' && cursor_[3] == 'L') {
        cursor_ += 3;
        if (!ParseExprPrimary() || *cursor_ != 'E') return false;
        ++cursor_;
        return true;
      }
      return false;
    }
    return ParseType();
  }

  // Parses `<template-args> ::= I <template-arg>* E`.
  bool ParseTemplateArgs() {
    if (*cursor_ != 'I') return false;
    ++cursor_;
    while (*cursor_ != 'E') {
      if (*cursor_ == '\0' || !ParseTemplateArg()) return false;
    }
    ++cursor_;
    return true;
  }

  // Parses `<function-type> ::= [<CV-qualifiers>] [Do] F [Y]
  // <bare-function-type> [<ref-qualifier>] E`.
  bool ParseFunctionType() {
    ConsumeCvQualifiers();
    if (*cursor_ == 'D' && cursor_[1] == 'o') cursor_ += 2;
    if (*cursor_ != 'F') return false;
    ++cursor_;
    if (*cursor_ == 'Y') ++cursor_;
    if (!ParseType()) return false;
    if (*cursor_ == 'E' ||
        ((*cursor_ == 'R' || *cursor_ == 'O') && cursor_[1] == 'E')) {
      return false;
    }
    while (*cursor_ != 'E') {
      if ((*cursor_ == 'R' || *cursor_ == 'O') && cursor_[1] == 'E') {
        cursor_ += 2;
        return true;
      }
      if (!ParseType()) return false;
    }
    ++cursor_;
    return true;
  }

  // Parses concrete `D`-prefixed builtins (`Dh`/`Di`/`Ds`/`Du`/`Dn`/`DF`),
  // Apple SIMD vector types (`Dv`), and `noexcept` function types (`Do`).
  bool ParseDType() {
    switch (cursor_[1]) {
      case 'h':
      case 'i':
      case 's':
      case 'u':
      case 'n':
        cursor_ += 2;
        return true;
      case 'F': {
        cursor_ += 2;
        if (*cursor_ < '1' || *cursor_ > '9') return false;
        while (*cursor_ >= '0' && *cursor_ <= '9') ++cursor_;
        if (*cursor_ == '_' || *cursor_ == 'b' || *cursor_ == 'x') {
          ++cursor_;
          return true;
        }
        return false;
      }
      case 'v': {
        cursor_ += 2;
        if (*cursor_ < '1' || *cursor_ > '9') return false;
        while (*cursor_ >= '0' && *cursor_ <= '9') ++cursor_;
        if (*cursor_ != '_') return false;
        ++cursor_;
        return ParseType();
      }
      case 'o':
        return ParseFunctionType();
      default:
        return false;
    }
  }

  // Parses a single concrete Itanium C++ ABI `<type>` production.
  bool ParseType() {
    DepthGuard guard(&depth_);
    if (!guard.ok()) return false;
    switch (*cursor_) {
      case 'r':
      case 'V':
      case 'K': {
        const char* peek = cursor_;
        if (*peek == 'r') ++peek;
        if (*peek == 'V') ++peek;
        if (*peek == 'K') ++peek;
        if (*peek == 'F' || (*peek == 'D' && peek[1] == 'o')) {
          return ParseFunctionType();
        }
        cursor_ = peek;
        return ParseType();
      }
      case 'U': {
        // Vendor-extended qualifier `U <source-name> [<template-args>] <type>`
        // (e.g., Objective-C++ `U8__strong` / `U...objcproto`). Rejects
        // `Ul`/`Ut` because `cursor_[1]` is not a length digit.
        ++cursor_;
        if (!ParseExternalSourceName()) return false;
        if (*cursor_ == 'I' && !ParseTemplateArgs()) return false;
        return ParseType();
      }
      case 'D':
        return ParseDType();
      case 'F':
        return ParseFunctionType();
      case 'A': {
        ++cursor_;
        while (*cursor_ >= '0' && *cursor_ <= '9') ++cursor_;
        if (*cursor_ != '_') return false;
        ++cursor_;
        return ParseType();
      }
      case 'M':
        ++cursor_;
        return ParseType() && ParseType();
      case 'P':
      case 'R':
      case 'O':
        ++cursor_;
        return ParseType();
      case 'S': {
        if (cursor_[1] == 't') return ParseName();
        if (!ParseSubstitution()) return false;
        if (*cursor_ == 'I') return ParseTemplateArgs();
        return true;
      }
      default:
        if (IsSimpleBuiltin(*cursor_)) {
          ++cursor_;
          return true;
        }
        return ParseName();
    }
  }

  const char* cursor_;
  int depth_ = 0;
};

}  // namespace

namespace type_util_internal {

bool IsLocalTypeName(const char* name) {
  if (name == nullptr || *name == '\0') return true;
  ExternalItaniumTypeParser parser(name);
  return !parser.ParseFullType();
}

size_t HashTypeName(const char* name) {
  constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
  constexpr uint64_t kFnvPrime = 1099511628211ULL;
  uint64_t hash = kFnvOffsetBasis;
  for (const char* cursor = name; *cursor != '\0'; ++cursor) {
    hash ^= static_cast<uint64_t>(static_cast<unsigned char>(*cursor));
    hash *= kFnvPrime;
  }
  return static_cast<size_t>(hash);
}

}  // namespace type_util_internal
#endif  // MEDIAPIPE_HAS_RTTI
}  // namespace mediapipe
