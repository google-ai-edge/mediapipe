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

#include <memory>

#include "absl/status/status.h"    // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "mediapipe/calculators/tensor/inference_calculator.h"
#include "mediapipe/framework/api2/packet.h"
#include "mediapipe/framework/calculator_framework.h"
#include "tflite/core/api/op_resolver.h"  // from @litert
#include "tflite/kernels/register.h"      // from @litert
#if defined(LITERT_DYNAMIC_RUNTIME)
#include "tflite/mutable_op_resolver.h"  // from @litert
#endif                                   // defined(LITERT_DYNAMIC_RUNTIME)

namespace mediapipe {
namespace api2 {

absl::StatusOr<Packet<tflite::OpResolver>>
InferenceCalculator::GetOpResolverAsPacket(CalculatorContext* cc) {
  if (kSideInOpResolver(cc).IsConnected()) {
    return kSideInOpResolver(cc).As<tflite::OpResolver>();
  } else if (kSideInCustomOpResolver(cc).IsConnected()) {
#if defined(LITERT_DYNAMIC_RUNTIME)
    const mediapipe::Packet& packet =
        cc->InputSidePackets().Tag("CUSTOM_OP_RESOLVER");
    if (packet.ValidateAsType<tflite::OpResolver>().ok()) {
      return FromOldPacket(packet).As<tflite::OpResolver>();
    }
    if (packet.ValidateAsType<tflite::ops::builtin::BuiltinOpResolver>().ok()) {
      const tflite::OpResolver* resolver =
          &packet.Get<tflite::ops::builtin::BuiltinOpResolver>();
      return FromOldPacket(mediapipe::PointToForeign<tflite::OpResolver>(
                               resolver, [owner = packet]() {}))
          .As<tflite::OpResolver>();
    }
    if (packet.ValidateAsType<tflite::MutableOpResolver>().ok()) {
      const tflite::OpResolver* resolver =
          &packet.Get<tflite::MutableOpResolver>();
      return FromOldPacket(mediapipe::PointToForeign<tflite::OpResolver>(
                               resolver, [owner = packet]() {}))
          .As<tflite::OpResolver>();
    }
    return absl::InvalidArgumentError(
        "CUSTOM_OP_RESOLVER must hold BuiltinOpResolver, MutableOpResolver, "
        "or OpResolver.");
#else
    const mediapipe::Packet& packet =
        cc->InputSidePackets().Tag("CUSTOM_OP_RESOLVER");
    const tflite::OpResolver* resolver = &kSideInCustomOpResolver(cc).Get();
    return FromOldPacket(mediapipe::PointToForeign<tflite::OpResolver>(
                             resolver, [owner = packet]() {}))
        .As<tflite::OpResolver>();
#endif  // defined(LITERT_DYNAMIC_RUNTIME)
  }
  return PacketAdopting<tflite::OpResolver>(
      std::make_unique<
          tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates>());
}

}  // namespace api2
}  // namespace mediapipe
