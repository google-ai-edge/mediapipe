// Copyright 2024 The MediaPipe Authors.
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
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"          // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/time/time.h"             // from @com_google_absl
#include "litert/c/litert_common.h"     // from @litert  // IWYU pragma: keep
#include "litert/c/options/litert_cpu_options.h"            // from @litert
#include "litert/cc/litert_macros.h"                        // from @litert
#include "litert/cc/litert_options.h"                       // from @litert
#include "litert/cc/options/litert_cpu_options.h"           // from @litert
#include "litert/tflite_support/op_resolver/op_resolver.h"  // from @litert
#include "mediapipe/calculators/tensor/inference_calculator.h"
#include "mediapipe/calculators/tensor/inference_runner.h"
#include "mediapipe/calculators/tensor/inference_runner_litert.h"
#include "mediapipe/calculators/tensor/litert/litert_service.h"
#include "mediapipe/calculators/tensor/tensor_span.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/memory_manager_service.h"
#include "mediapipe/framework/port.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/util/tflite/tflite_model_loader.h"
#if defined(LITERT_DYNAMIC_RUNTIME)
#include "tflite/core/api/op_resolver.h"  // from @litert
#endif                                    // defined(LITERT_DYNAMIC_RUNTIME)
#include "tflite/mutable_op_resolver.h"   // from @litert

#if !MEDIAPIPE_DISABLE_GPU
#include "mediapipe/gpu/gl_calculator_helper.h"
#endif  // !MEDIAPIPE_DISABLE_GPU

#if MEDIAPIPE_METAL_ENABLED
#include "mediapipe/gpu/MPPMetalHelper.h"
#endif  // MEDIAPIPE_METAL_ENABLED

namespace mediapipe {
namespace api2 {

// Inference calculator backend for LiteRt API.
// Note: The model has to be provided as a MP resource.
class InferenceCalculatorLiteRtImpl
    : public InferenceCalculatorNodeImpl<InferenceCalculatorLiteRt,
                                         InferenceCalculatorLiteRtImpl> {
 public:
  static absl::Status UpdateContract(CalculatorContract* cc);

  absl::Status Open(CalculatorContext* cc) override;
  absl::Status Close(CalculatorContext* cc) override;

 private:
  absl::StatusOr<std::vector<Tensor>> Process(
      CalculatorContext* cc, const TensorSpan& tensor_span) override;
  absl::StatusOr<std::unique_ptr<InferenceRunner>> CreateInferenceRunner(
      CalculatorContext* cc);
  absl::StatusOr<TfLiteDelegatePtr> CreateDelegate(CalculatorContext* cc);

#if !MEDIAPIPE_DISABLE_GPU
  mediapipe::GlCalculatorHelper gpu_helper_;
#endif  // !MEDIAPIPE_DISABLE_GPU
  std::unique_ptr<InferenceRunner> inference_runner_;
  // Enable pooling of AHWBs in Tensor instances.
  MemoryManager* memory_manager_ = nullptr;
};

bool UseGpu(const mediapipe::InferenceCalculatorOptions& options) {
  return options.delegate().litert().has_gpu();
}

namespace {

#if defined(LITERT_DYNAMIC_RUNTIME)
struct OpResolverWithOwner {
  const tflite::OpResolver* resolver = nullptr;
  mediapipe::Packet owner;
};

// Returns the OP_RESOLVER (or deprecated CUSTOM_OP_RESOLVER) side packet and
// its owning Packet, or an empty struct if neither is connected. Returns
// InvalidArgumentError if CUSTOM_OP_RESOLVER holds an unsupported concrete
// packet type (Packet::ValidateAsType requires exact TypeId equality).
absl::StatusOr<OpResolverWithOwner> GetOpaqueOpResolver(CalculatorContext* cc) {
  if (InferenceCalculator::kSideInOpResolver(cc).IsConnected()) {
    return OpResolverWithOwner{
        &InferenceCalculator::kSideInOpResolver(cc).Get(),
        cc->InputSidePackets().Tag("OP_RESOLVER")};
  }
  if (InferenceCalculator::kSideInCustomOpResolver(cc).IsConnected()) {
    const mediapipe::Packet& packet =
        cc->InputSidePackets().Tag("CUSTOM_OP_RESOLVER");
    if (packet.ValidateAsType<tflite::OpResolver>().ok()) {
      return OpResolverWithOwner{&packet.Get<tflite::OpResolver>(), packet};
    }
    if (packet.ValidateAsType<tflite::MutableOpResolver>().ok()) {
      return OpResolverWithOwner{&packet.Get<tflite::MutableOpResolver>(),
                                 packet};
    }
    return absl::InvalidArgumentError(
        "CUSTOM_OP_RESOLVER side packet has unsupported concrete type under "
        "dynamic LiteRT runtime; pass OP_RESOLVER (tflite::OpResolver) or "
        "tflite::MutableOpResolver instead.");
  }
  return OpResolverWithOwner{};
}
#else
// Returns the OP_RESOLVER (or deprecated CUSTOM_OP_RESOLVER) side packet, or
// nullptr if not connected. Static LiteRT SetOpResolver needs a
// tflite::MutableOpResolver.
absl::StatusOr<const tflite::MutableOpResolver*> GetOpResolver(
    CalculatorContext* cc) {
  if (InferenceCalculator::kSideInOpResolver(cc).IsConnected()) {
    const auto* resolver = dynamic_cast<const tflite::MutableOpResolver*>(
        &InferenceCalculator::kSideInOpResolver(cc).Get());
    RET_CHECK(resolver != nullptr)
        << "OP_RESOLVER must be a tflite::MutableOpResolver.";
    return resolver;
  }
  if (InferenceCalculator::kSideInCustomOpResolver(cc).IsConnected()) {
    return &InferenceCalculator::kSideInCustomOpResolver(cc).Get();
  }
  return nullptr;
}
#endif  // defined(LITERT_DYNAMIC_RUNTIME)

}  // namespace

absl::Status InferenceCalculatorLiteRtImpl::UpdateContract(
    CalculatorContract* cc) {
  ABSL_RETURN_IF_ERROR(TensorContractCheck(cc));

  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  RET_CHECK(!options.model_path().empty() ^ kSideInModel(cc).IsConnected())
      << "Either model as side packet or model path in options is required.";

  cc->UseService(kMemoryManagerService).Optional();
  cc->UseService(kLiteRtService).Optional();
  if (UseGpu(options)) {
#if defined(LITERT_DISABLE_GPU)
    return absl::UnimplementedError(
        "InferenceCalculatorLiteRt was built without GPU support. Request the "
        "CPU accelerator instead.");
#elif !MEDIAPIPE_DISABLE_GPU
    ABSL_RETURN_IF_ERROR(mediapipe::GlCalculatorHelper::UpdateContract(cc));
#endif  // defined(LITERT_DISABLE_GPU)
  }
  return absl::OkStatus();
}

absl::Status InferenceCalculatorLiteRtImpl::Open(CalculatorContext* cc) {
  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  if (cc->Service(kMemoryManagerService).IsAvailable()) {
    memory_manager_ = &cc->Service(kMemoryManagerService).GetObject();
  }

#if !MEDIAPIPE_DISABLE_GPU
  if (UseGpu(options)) {
    ABSL_RETURN_IF_ERROR(gpu_helper_.Open(cc));
  }
#endif  // !MEDIAPIPE_DISABLE_GPU

  // Builds without the hook that completes a deferred creation on the first
  // packet (open source) cannot honor defer_runner_creation and create the
  // runner here. Internal builds return above when the option is set.
  if (options.delegate().litert().defer_runner_creation()) {
    ABSL_LOG(WARNING) << "defer_runner_creation is not supported in this "
                         "build. Creating the inference runner for "
                      << cc->NodeName() << " in Open().";
  }
  ABSL_ASSIGN_OR_RETURN(inference_runner_, CreateInferenceRunner(cc));
  return InferenceCalculatorNodeImpl::UpdateIoMapping(
      cc, inference_runner_->GetInputOutputTensorNames());
}

absl::StatusOr<std::vector<Tensor>> InferenceCalculatorLiteRtImpl::Process(
    CalculatorContext* cc, const TensorSpan& tensor_span) {
  std::vector<Tensor> output_tensors;
#if !MEDIAPIPE_DISABLE_GPU
  if (UseGpu(cc->Options<mediapipe::InferenceCalculatorOptions>())) {
    ABSL_RETURN_IF_ERROR(gpu_helper_.RunInGlContext([&]() -> absl::Status {
      ABSL_ASSIGN_OR_RETURN(output_tensors,
                            inference_runner_->Run(cc, tensor_span));
      return absl::OkStatus();
    }));
    return output_tensors;
  }
#endif  // !MEDIAPIPE_DISABLE_GPU
  ABSL_ASSIGN_OR_RETURN(output_tensors,
                        inference_runner_->Run(cc, tensor_span));
  return output_tensors;
}

absl::Status InferenceCalculatorLiteRtImpl::Close(CalculatorContext* cc) {
  inference_runner_ = nullptr;
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<InferenceRunner>>
InferenceCalculatorLiteRtImpl::CreateInferenceRunner(CalculatorContext* cc) {
  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  ABSL_ASSIGN_OR_RETURN(auto model_packet, GetModelAsPacket(cc));
  auto litert = options.delegate().litert();

  LiteRtSystemHandles system_handles;
  if (cc->Service(kLiteRtService).IsAvailable()) {
    const auto& litert_service = cc->Service(kLiteRtService).GetObject();
    system_handles = litert_service.GetSystemHandles();
    // If dispatch library path is not specified, try to get it from the
    // service.
    if (litert.has_npu() && litert.npu().dispatch_library_path().empty()) {
      litert.mutable_npu()->set_dispatch_library_path(
          litert_service.GetDispatchLibraryPath());
    }
  }
#if MEDIAPIPE_METAL_ENABLED
  void* metal_helper = nullptr;
  MPPMetalHelper* helper = nil;
  if (UseGpu(options)) {
    helper = [[MPPMetalHelper alloc] initWithCalculatorContext:cc];
    metal_helper = (__bridge void*)helper;
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  auto get_glcontext_fn = [&]() -> std::shared_ptr<mediapipe::GlContext> {
#if MEDIAPIPE_DISABLE_GPU
    return nullptr;
#else
    return UseGpu(options) ? gpu_helper_.GetSharedGlContext() : nullptr;
#endif  // MEDIAPIPE_DISABLE_GPU
  };

  std::optional<litert::Options> litert_options;
  mediapipe::Packet op_resolver_packet;
  // Static in-process LiteRT uses `SetOpResolver`, which replaces the runtime's
  // builtin op resolver, requires a `tflite::MutableOpResolver`, and supports
  // legacy non-opaque `TfLiteRegistration`s.
  //
  // Dynamic LiteRT (`LITERT_DYNAMIC_RUNTIME`) uses `SetOpaqueOpResolver`, which
  // chains ahead of the runtime's builtin op resolver, accepts any
  // `tflite::OpResolver`, resolves `TfLiteOperator*` registrations
  // (`registration_external != nullptr`), and ignores legacy registrations
  // without `registration_external` (such custom ops fail at model creation
  // with only a log).
  //
  // TODO: Remove this `LITERT_DYNAMIC_RUNTIME` / `SetOpResolver`
  // split once the unified op resolver API (item 4) lands.
#if !defined(LITERT_DYNAMIC_RUNTIME)
  // Copies only the ops of the op resolver, not TFLite's default XNNPACK
  // delegate, which would otherwise run on top of the LiteRT accelerators.
  // This copy must outlive InferenceRunnerLiteRt::Create().
  tflite::MutableOpResolver resolver_without_default_delegates;
#endif  // !defined(LITERT_DYNAMIC_RUNTIME)
  if (system_handles.runtime == 0) {
#if defined(LITERT_DYNAMIC_RUNTIME)
    ABSL_ASSIGN_OR_RETURN(OpResolverWithOwner opaque_op_resolver,
                          GetOpaqueOpResolver(cc));
    if (opaque_op_resolver.resolver != nullptr) {
      LITERT_ASSIGN_OR_RETURN(litert_options, litert::Options::Create());
      LITERT_RETURN_IF_ERROR(litert::tflite_support::SetOpaqueOpResolver(
          *litert_options, *opaque_op_resolver.resolver));
      op_resolver_packet = std::move(opaque_op_resolver.owner);
    }
#else
    ABSL_ASSIGN_OR_RETURN(const tflite::MutableOpResolver* op_resolver,
                          GetOpResolver(cc));
    if (op_resolver != nullptr) {
      resolver_without_default_delegates.AddAll(*op_resolver);
      LITERT_ASSIGN_OR_RETURN(litert_options, litert::Options::Create());
      LITERT_RETURN_IF_ERROR(litert::tflite_support::SetOpResolver(
          *litert_options, &resolver_without_default_delegates));
      // When the caller supplies an op resolver without default delegates
      // (e.g., BuiltinOpResolverWithoutDefaultDelegates or a custom
      // MutableOpResolver) and does not explicitly request XNNPACK, run
      // builtin CPU kernels to match legacy TFLite's behavior and avoid
      // XNNPACK weight-packing memory/init overhead. Also default
      // `num_threads` to -1 when unset on native builds (or 1 on Emscripten),
      // matching legacy CreateInferenceInterpreterDelegateRunner instead of
      // GetCpuDefaultNumThreads() (up to 4 on mobile). On ARM64 builds with
      // TFLITE_WITH_RUY, -1 maps to 1 thread in CpuBackendContext; on non-ruy
      // and Flex builds it preserves TFLite's runtime defaults.
      if (litert.has_cpu() && !litert.cpu().has_xnnpack() &&
          op_resolver->GetDelegateCreators().empty()) {
        LITERT_ASSIGN_OR_RETURN(auto& cpu_options,
                                litert_options->GetCpuOptions());
        LITERT_RETURN_IF_ERROR(
            cpu_options.SetKernelMode(kLiteRtCpuKernelModeBuiltin));
        if (!litert.cpu().has_num_threads()) {
#if defined(__EMSCRIPTEN__)
          litert.mutable_cpu()->set_num_threads(1);
#else
          litert.mutable_cpu()->set_num_threads(-1);
#endif  // defined(__EMSCRIPTEN__)
        }
      }
    }
#endif  // defined(LITERT_DYNAMIC_RUNTIME)
  } else if (InferenceCalculator::kSideInOpResolver(cc).IsConnected() ||
             InferenceCalculator::kSideInCustomOpResolver(cc).IsConnected()) {
    // TODO: Wire `SetOpaqueOpResolver` for external system
    // runtimes (item 2) once `TfLiteOpaque*` symbols resolve from the external
    // system runtime rather than from a client-linked `c_api_opaque` /
    // `libLiteRt.so`.
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Ignoring OP_RESOLVER/CUSTOM_OP_RESOLVER side packet with external "
           "LiteRT system runtime.";
  }

  return InferenceRunnerLiteRt::Create(
      std::move(model_packet), litert,
      options.has_input_output_config() ? &options.input_output_config()
                                        : nullptr,
      memory_manager_, get_glcontext_fn(),
#if defined(__EMSCRIPTEN__)
      /*.webgpu_service=*/nullptr,
#endif  // __EMSCRIPTEN__
#if MEDIAPIPE_METAL_ENABLED
      metal_helper,
#endif  // MEDIAPIPE_METAL_ENABLED
      std::move(litert_options), system_handles, std::move(op_resolver_packet));
}

}  // namespace api2
}  // namespace mediapipe
