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

#include "mediapipe/tasks/cc/text/text_classifier/text_classifier_test_utils.h"

#include <cstddef>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>

#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/str_format.h"    // from @com_google_absl
#include "absl/strings/string_view.h"   // from @com_google_absl
#include "mediapipe/tasks/cc/common.h"
#include "tflite/builtin_ops.h"                  // from @litert
#include "tflite/c/c_api_opaque.h"               // from @litert
#include "tflite/c/c_api_types.h"                // from @litert
#include "tflite/c/common.h"                     // from @litert
#include "tflite/mutable_op_resolver.h"          // from @litert
#include "tflite/portable_type_to_tflitetype.h"  // from @litert

namespace mediapipe {
namespace tasks {
namespace text {
namespace {

using ::mediapipe::tasks::CreateStatusWithPayload;

constexpr absl::string_view kInputStr = "hello";
constexpr bool kBooleanData[] = {true, true, false};
constexpr size_t kBooleanDataSize = std::size(kBooleanData);

// Checks and returns type of a tensor, fails if tensor type is not T.
template <typename T>
absl::StatusOr<T*> AssertAndReturnTypedTensor(TfLiteOpaqueTensor* tensor) {
  void* raw_data = TfLiteOpaqueTensorData(tensor);
  const char* name = TfLiteOpaqueTensorName(tensor);
  if (!raw_data) {
    return CreateStatusWithPayload(
        absl::StatusCode::kInternal,
        absl::StrFormat("Tensor (%s) has no raw data.", name ? name : ""));
  }

  // Checks if data type of tensor is T and returns the pointer casted to T if
  // applicable, returns nullptr if tensor type is not T.
  // See type_to_tflitetype.h for a mapping from plain C++ type to TfLiteType.
  if (TfLiteOpaqueTensorType(tensor) == tflite::typeToTfLiteType<T>()) {
    return reinterpret_cast<T*>(raw_data);
  }
  return CreateStatusWithPayload(
      absl::StatusCode::kInternal,
      absl::StrFormat("Type mismatch for tensor %s. Required %d, got %d.",
                      name ? name : "", tflite::typeToTfLiteType<T>(),
                      TfLiteOpaqueTensorType(tensor)));
}

// Populates tensor with array of data, fails if data type doesn't match tensor
// type or they don't have the same number of elements.
template <typename T, typename = std::enable_if_t<
                          std::negation_v<std::is_same<T, std::string>>>>
absl::Status PopulateTensor(const T* data, int num_elements,
                            TfLiteOpaqueTensor* tensor) {
  ABSL_ASSIGN_OR_RETURN(T * v, AssertAndReturnTypedTensor<T>(tensor));
  size_t bytes = num_elements * sizeof(T);
  size_t tensor_bytes = TfLiteOpaqueTensorByteSize(tensor);
  if (tensor_bytes != bytes) {
    return CreateStatusWithPayload(
        absl::StatusCode::kInternal,
        absl::StrFormat("tensor->bytes (%d) != bytes (%d)", tensor_bytes,
                        bytes));
  }
  std::memcpy(v, data, bytes);
  return absl::OkStatus();
}

TfLiteStatus PrepareStringToBool(void* /*user_data*/,
                                 TfLiteOpaqueContext* context,
                                 TfLiteOpaqueNode* node) {
  TfLiteOpaqueTensor* output = TfLiteOpaqueNodeGetOutput(context, node, 0);
  if (output == nullptr) {
    return kTfLiteError;
  }
  TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
  if (dims == nullptr) {
    return kTfLiteError;
  }
  dims->data[0] = kBooleanDataSize;
  return TfLiteOpaqueContextResizeTensor(context, output, dims);
}

TfLiteStatus InvokeStringToBool(void* /*user_data*/,
                                TfLiteOpaqueContext* context,
                                TfLiteOpaqueNode* node) {
  const TfLiteOpaqueTensor* input_tensor =
      TfLiteOpaqueNodeGetInput(context, node, 0);
  if (input_tensor == nullptr) {
    return kTfLiteError;
  }
  const char* input_str = nullptr;
  int input_len = 0;
  if (TfLiteOpaqueTensorGetString(input_tensor, /*index=*/0, &input_str,
                                  &input_len) != kTfLiteOk) {
    return kTfLiteError;
  }
  if (absl::string_view(input_str, input_len) != kInputStr) {
    return kTfLiteError;
  }
  TfLiteOpaqueTensor* output = TfLiteOpaqueNodeGetOutput(context, node, 0);
  if (output == nullptr) {
    return kTfLiteError;
  }
  if (!PopulateTensor(kBooleanData, kBooleanDataSize, output).ok()) {
    return kTfLiteError;
  }
  return kTfLiteOk;
}

// This custom op takes a string tensor in and outputs a bool tensor with
// value{true, true, false}, it's used to mimic a real text classification model
// which classifies a string into scores of different categories.
TfLiteRegistration* RegisterStringToBool() {
  // Dummy implementation of custom OP
  // This op takes string as input and outputs bool[]
  static TfLiteRegistration r = []() {
    TfLiteRegistration reg = {};
    TfLiteOperator* op = TfLiteOperatorCreate(
        kTfLiteBuiltinCustom, "CUSTOM_OP_STRING_TO_BOOLS", /*version=*/1,
        /*user_data=*/nullptr);
    TfLiteOperatorSetPrepareWithData(op, PrepareStringToBool);
    TfLiteOperatorSetInvokeWithData(op, InvokeStringToBool);
    reg.registration_external = op;
    return reg;
  }();
  return &r;
}
}  // namespace

std::unique_ptr<tflite::MutableOpResolver> CreateCustomResolver() {
  tflite::MutableOpResolver resolver;
  resolver.AddCustom("CUSTOM_OP_STRING_TO_BOOLS", RegisterStringToBool());
  return std::make_unique<tflite::MutableOpResolver>(resolver);
}

}  // namespace text
}  // namespace tasks
}  // namespace mediapipe
