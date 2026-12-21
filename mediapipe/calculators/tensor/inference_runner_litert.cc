#include "mediapipe/calculators/tensor/inference_runner_litert.h"

#include <optional>

#include "litert/cc/litert_api_types.h"  // from @litert

#if MEDIAPIPE_METAL_ENABLED
#import <Metal/Metal.h>

#include "mediapipe/gpu/MPPMetalHelper.h"
#endif  // MEDIAPIPE_METAL_ENABLED

#include <algorithm>
#include <cstdint>
#include <cstring>  // IWYU pragma: keep
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"   // from @com_google_absl
#include "absl/base/nullability.h"      // from @com_google_absl
#include "absl/log/absl_log.h"          // from @com_google_absl
#include "absl/log/log.h"               // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/str_cat.h"       // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl  // IWYU pragma: keep
#include "absl/strings/str_join.h"                 // from @com_google_absl
#include "absl/strings/string_view.h"              // from @com_google_absl
#include "absl/types/span.h"                       // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"           // from @litert
#include "litert/cc/litert_common.h"               // from @litert
#include "litert/cc/litert_compiled_model.h"       // from @litert
#include "litert/cc/litert_element_type.h"         // from @litert
#include "litert/cc/litert_environment.h"          // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_layout.h"               // from @litert
#include "litert/cc/litert_macros.h"               // from @litert
#include "litert/cc/litert_model_types.h"          // from @litert
#include "litert/cc/litert_options.h"              // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"   // from @litert
#include "litert/cc/litert_tensor_buffer.h"        // from @litert
#include "litert/cc/litert_tensor_buffer_requirements.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"         // from @litert
#include "litert/cc/options/litert_cpu_options.h"         // from @litert
#include "mediapipe/calculators/tensor/inference_calculator.pb.h"
#include "mediapipe/calculators/tensor/inference_calculator_utils.h"
#include "mediapipe/calculators/tensor/inference_feedback_manager_litert.h"
#include "mediapipe/calculators/tensor/inference_io_mapper.h"
#include "mediapipe/calculators/tensor/litert/litert_service.h"
#include "mediapipe/calculators/tensor/litert/litert_utils.h"
#include "mediapipe/calculators/tensor/tensor_span.h"
#include "mediapipe/framework/api2/packet.h"
#include "mediapipe/framework/calculator_context.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/port.h"  // IWYU pragma: keep
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/util/tflite/tflite_model_loader.h"
#include "mediapipe/util/tflite/tflite_signature_reader.h"
#ifndef BUILD_FOR_3P
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#endif                                                       // BUILD_FOR_3P
#include "litert/cc/options/litert_gpu_options.h"            // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"       // from @litert

#if MEDIAPIPE_METAL_ENABLED
#include "mediapipe/framework/formats/tensor_mtl_buffer_view.h"
#include "tflite/delegates/gpu/metal/metal_device.h"  // from @litert
#endif                                                // MEDIAPIPE_METAL_ENABLED
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#include "mediapipe/gpu/gl_context.h"
#endif

#if MEDIAPIPE_TENSOR_USE_AHWB
#include "mediapipe/framework/formats/shared_fd.h"
#include "mediapipe/framework/formats/tensor_fd_finished_func.h"  // IWYU pragma: keep
#include "mediapipe/util/sync_wait.h"
#endif

#if defined(__EMSCRIPTEN__)
#include "mediapipe/gpu/webgpu/webgpu_service.h"
#endif  // __EMSCRIPTEN__

namespace mediapipe {

namespace {

#ifndef BUILD_FOR_3P
using ::litert::google_tensor::GoogleTensorOptions;
#endif  // BUILD_FOR_3P

// Preferred buffer types for input and output tensors.
// Note: Order indicates the priority of the buffer type, i.e. the order in
// which LiteRT's buffer requirements will be checked.
constexpr litert::TensorBufferType kPreferredBufferTypes[] = {
    litert::TensorBufferType::kWebGpuTexture,
#if MEDIAPIPE_TENSOR_USE_AHWB
    litert::TensorBufferType::kAhwb,
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
    litert::TensorBufferType::kHostMemory,
    litert::TensorBufferType::kFastRpc,
    litert::TensorBufferType::kDmaBuf,
#if MEDIAPIPE_METAL_ENABLED
    litert::TensorBufferType::kMetalBufferPacked,
#endif  // MEDIAPIPE_METAL_ENABLED
    litert::TensorBufferType::kGlBuffer,
    litert::TensorBufferType::kOpenClTextureFp16,
    litert::TensorBufferType::kOpenClBuffer,
    litert::TensorBufferType::kOpenClBufferPacked,
    litert::TensorBufferType::kWebGpuBuffer,
    litert::TensorBufferType::kWebGpuBufferPacked,
};

// Buffer types that require copying to/from the MP tensor and are managed by
// LiteRT. Should be a subset of kPreferredBufferTypes.
constexpr litert::TensorBufferType kLiteRtManagedBufferTypes[] = {
    litert::TensorBufferType::kFastRpc,
    litert::TensorBufferType::kDmaBuf,
    litert::TensorBufferType::kOpenClBuffer,
    litert::TensorBufferType::kOpenClTextureFp16,
    litert::TensorBufferType::kOpenClBufferPacked,
    litert::TensorBufferType::kWebGpuBuffer,
    litert::TensorBufferType::kWebGpuBufferPacked,
};

#ifndef BUILD_FOR_3P
// Returns the Google Tensor performance mode for `mp_mode`, or std::nullopt for
// PERFORMANCE_MODE_DEFAULT.
absl::StatusOr<std::optional<GoogleTensorOptions::PerformanceMode>>
ToLiteRtGoogleTensorPerformanceMode(
    InferenceCalculatorOptions::Delegate::LiteRt::Npu::Darwinn::PerformanceMode
        mp_mode) {
  using DarwinnDelegateOptions =
      InferenceCalculatorOptions::Delegate::LiteRt::Npu::Darwinn;

  switch (mp_mode) {
    case DarwinnDelegateOptions::PERFORMANCE_MODE_DEFAULT:
      return std::nullopt;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_BALANCED:
      return GoogleTensorOptions::PerformanceMode::kBalanced;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_EXTREME_POWER_SAVER:
      return GoogleTensorOptions::PerformanceMode::kExtremePowerSaver;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_POWER_SAVER:
      return GoogleTensorOptions::PerformanceMode::kPowerSaver;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_HIGH_PERFORMANCE:
      return GoogleTensorOptions::PerformanceMode::kHighPerformance;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_SUSTAINED_PERFORMANCE:
      return GoogleTensorOptions::PerformanceMode::kSustainedPerformance;
    case DarwinnDelegateOptions::PERFORMANCE_MODE_BURST:
      return GoogleTensorOptions::PerformanceMode::kBurst;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported DarwiNN performance mode ", static_cast<int>(mp_mode)));
  }
}
#endif  // BUILD_FOR_3P

absl::StatusOr<litert::qualcomm::QualcommOptions::HtpPerformanceMode>
ToLiteRtHtpPerformanceMode(InferenceCalculatorOptions::Delegate::LiteRt::Npu::
                               Qualcomm::HtpPerformanceMode mp_mode) {
  using HtpPerformanceMode =
      litert::qualcomm::QualcommOptions::HtpPerformanceMode;
  using QualcommDelegateOptions =
      InferenceCalculatorOptions::Delegate::LiteRt::Npu::Qualcomm;

  switch (mp_mode) {
    case QualcommDelegateOptions::DEFAULT:
      return HtpPerformanceMode::kDefault;
    case QualcommDelegateOptions::SUSTAINED_HIGH_PERFORMANCE:
      return HtpPerformanceMode::kSustainedHighPerformance;
    case QualcommDelegateOptions::BURST:
      return HtpPerformanceMode::kBurst;
    case QualcommDelegateOptions::HIGH_PERFORMANCE:
      return HtpPerformanceMode::kHighPerformance;
    case QualcommDelegateOptions::POWER_SAVER:
      return HtpPerformanceMode::kPowerSaver;
    case QualcommDelegateOptions::LOW_POWER_SAVER:
      return HtpPerformanceMode::kLowPowerSaver;
    case QualcommDelegateOptions::HIGH_POWER_SAVER:
      return HtpPerformanceMode::kHighPowerSaver;
    case QualcommDelegateOptions::LOW_BALANCED:
      return HtpPerformanceMode::kLowBalanced;
    case QualcommDelegateOptions::BALANCED:
      return HtpPerformanceMode::kBalanced;
    case QualcommDelegateOptions::EXTREME_POWER_SAVER:
      return HtpPerformanceMode::kExtremePowerSaver;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported Qualcomm HTP performance mode ",
                       static_cast<int>(mp_mode)));
  }
}

absl::StatusOr<litert::qualcomm::QualcommOptions::LogLevel> ToLiteRtLogLevel(
    InferenceCalculatorOptions::Delegate::LiteRt::Npu::Qualcomm::LogLevel
        mp_log_level) {
  using LogLevel = litert::qualcomm::QualcommOptions::LogLevel;
  using QualcommDelegateOptions =
      InferenceCalculatorOptions::Delegate::LiteRt::Npu::Qualcomm;
  switch (mp_log_level) {
    case QualcommDelegateOptions::LOG_LEVEL_OFF:
      return LogLevel::kOff;
    case QualcommDelegateOptions::LOG_LEVEL_ERROR:
      return LogLevel::kError;
    case QualcommDelegateOptions::LOG_LEVEL_WARN:
      return LogLevel::kWarn;
    case QualcommDelegateOptions::LOG_LEVEL_INFO:
      return LogLevel::kInfo;
    case QualcommDelegateOptions::LOG_LEVEL_VERBOSE:
      return LogLevel::kVerbose;
    case QualcommDelegateOptions::LOG_LEVEL_DEBUG:
      return LogLevel::kDebug;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported Qualcomm log level ", static_cast<int>(mp_log_level)));
  }
}

absl::StatusOr<litert::qualcomm::QualcommOptions::HtpPdSession>
ToLiteRtHtpPdSession(
    InferenceCalculatorOptions::Delegate::LiteRt::Npu::Qualcomm::HtpPdSession
        mp_pd_session) {
  using HtpPdSession = litert::qualcomm::QualcommOptions::HtpPdSession;
  using QualcommDelegateOptions =
      InferenceCalculatorOptions::Delegate::LiteRt::Npu::Qualcomm;
  switch (mp_pd_session) {
    case QualcommDelegateOptions::HTP_PD_SESSION_UNSPECIFIED:
    case QualcommDelegateOptions::HTP_PD_SESSION_UNSIGNED:
      return HtpPdSession::kUnsigned;
    case QualcommDelegateOptions::HTP_PD_SESSION_SIGNED:
      return HtpPdSession::kSigned;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported Qualcomm HTP PD session ",
                       static_cast<int>(mp_pd_session)));
  }
}

bool CanUseAhwbForInput(
    const Tensor& input_tensor,
    absl::Span<const litert::TensorBufferType> supported_types) {
  // Tensor::GetAHardwareBufferReadView() does not support converting from
  // OpenGL 2D textures.
  if (input_tensor.ready_as_opengl_texture_2d()) {
    return false;
  }
  // Prefer direct GL-CL buffer sharing (`kGlBuffer`) when available if the
  // input tensor is an OpenGL buffer not already backed by AHWB.
  if (!input_tensor.ready_as_ahwb() && input_tensor.ready_as_opengl_buffer() &&
      absl::c_contains(supported_types, litert::TensorBufferType::kGlBuffer)) {
    return false;
  }
  return true;
}

// Returns the best supported LiteRT tensor buffer type.
absl::StatusOr<litert::TensorBufferType> ChooseBestBufferType(
    const litert::TensorBufferRequirements& buffer_requirements,
    const Tensor* input_tensor = nullptr) {
  LITERT_ASSIGN_OR_RETURN(const auto supported_types,
                          buffer_requirements.SupportedTypes());
  for (const auto& buffer_type : kPreferredBufferTypes) {
    if (buffer_type == litert::TensorBufferType::kAhwb &&
        input_tensor != nullptr &&
        !CanUseAhwbForInput(*input_tensor, supported_types)) {
      continue;
    }
    if (absl::c_contains(supported_types, buffer_type)) {
      return buffer_type;
    }
  }
  std::vector<std::string> supported_types_str;
  absl::c_transform(supported_types, std::back_inserter(supported_types_str),
                    litert::BufferTypeToStringCC);
  std::vector<std::string> preferred_types_str;
  absl::c_transform(kPreferredBufferTypes,
                    std::back_inserter(preferred_types_str),
                    litert::BufferTypeToStringCC);
  return absl::InternalError(absl::StrCat(
      "LiteRT buffer requirements not supported. Supported types: ",
      absl::StrJoin(supported_types_str, ", "),
      ". Preferred types: ", absl::StrJoin(preferred_types_str, ", ")));
}

absl::StatusOr<litert::HwAcceleratorSet> GetLiteRtHwAccelerators(
    const InferenceCalculatorOptions::Delegate::LiteRt& options) {
  litert::HwAcceleratorSet accelerators(litert::HwAccelerators::kNone);
  if (options.has_cpu()) {
    accelerators |= litert::HwAccelerators::kCpu;
  }
  if (options.has_gpu()) {
    accelerators |= litert::HwAccelerators::kGpu;
  }
  if (options.has_npu()) {
    accelerators |= litert::HwAccelerators::kNpu;
  }
#if defined(__EMSCRIPTEN__)
  if (options.has_webnn()) {
    accelerators = accelerators | litert::HwAccelerators::kWebNn;
  }
#endif  // __EMSCRIPTEN__
  if (accelerators.value == static_cast<int>(litert::HwAccelerators::kNone)) {
    return absl::InvalidArgumentError("No accelerator is specified");
  }
  return accelerators;
}

absl::StatusOr<litert::Environment> InitializeLiteRtEnvironment(
    const InferenceCalculatorOptions::Delegate::LiteRt& options,
    const mediapipe::GlContext* gl_context,
#if MEDIAPIPE_METAL_ENABLED
    id<MTLCommandQueue> metal_command_queue, id<MTLDevice> metal_device,
#endif  // MEDIAPIPE_METAL_ENABLED
#if defined(__EMSCRIPTEN__)
    WebGpuService* webgpu_service,
#endif  // __EMSCRIPTEN__
    LiteRtSystemHandles system_handles) {
  std::vector<litert::EnvironmentOptions::Option> environment_options;
#if MEDIAPIPE_METAL_ENABLED
  bool share_metal_context = metal_command_queue != nil;
  // TODO: Remove once the LiteRT WebGPU delegate works with an
  // externally created GPU environment. Passing Metal options makes LiteRT
  // create its GPU environment up front, so the WebGPU delegate never adds its
  // device to the environment options and allocating managed WebGPU tensor
  // buffers fails ("Failed to create custom tensor buffer").
  if (options.has_gpu() &&
      options.gpu().backend() ==
          InferenceCalculatorOptions::Delegate::LiteRt::Gpu::WEBGPU) {
    share_metal_context = false;
  }
  // NOTE: these are unretained pointers, so the caller must keep the queue and
  // device alive for at least as long as the returned environment. The runner
  // does so by retaining the command queue (see b/561616000).
  if (share_metal_context) {
    if (metal_device == nil) {
      metal_device = metal_command_queue.device;
    }
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kMetalCommandQueue,
        /*.value=*/(__bridge void*)metal_command_queue,
    });
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kMetalDevice,
        /*.value=*/(__bridge void*)metal_device,
    });
  }
#endif  // MEDIAPIPE_METAL_ENABLED
  if (options.has_npu()) {
    if (options.npu().has_compiler_plugin_library_path()) {
      environment_options.push_back(litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          /*.value=*/options.npu().compiler_plugin_library_path().c_str(),
      });
    }
    if (options.npu().has_dispatch_library_path()) {
      environment_options.push_back(litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          /*.value=*/options.npu().dispatch_library_path().c_str(),
      });
    }
  }

  // By default, creating a LiteRT environment registers every accelerator it
  // can find. When only the CPU accelerator requested, register just the CPU
  // accelerator.
  bool cpu_only = options.has_cpu() && !options.has_gpu() && !options.has_npu();
#if defined(__EMSCRIPTEN__)
  cpu_only = cpu_only && !options.has_webnn();
#endif  // __EMSCRIPTEN__
  if (cpu_only) {
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
        /*.value=*/static_cast<int64_t>(litert::HwAccelerators::kCpu),
    });
  }

#if defined(__EMSCRIPTEN__)
  if (webgpu_service != nullptr) {
    const wgpu::Device& device = webgpu_service->device();
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kWebGpuDevice,
        /*.value=*/reinterpret_cast<int64_t>(device.Get()),
    });
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kWebGpuQueue,
        /*.value=*/reinterpret_cast<int64_t>(device.GetQueue().Get()),
    });
  }

#endif  // defined(__EMSCRIPTEN__)

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  bool share_egl_context = gl_context != nullptr;
#if defined(__linux__) && !defined(__ANDROID__)
  // TODO: Remove once the LiteRT WebGPU delegate works with a GPU
  // environment created from EGL options. The EGL options make LiteRT create
  // its GPU environment up front. The WebGPU delegate then creates its own
  // device without adding it to the environment options, and allocating
  // managed WebGPU tensor buffers fails ("Failed to create custom tensor
  // buffer"). WebGPU cannot share GL buffers anyway, so let the delegate create
  // the GPU environment, as LiteRT-LM does.
  if (options.has_gpu() &&
      options.gpu().backend() ==
          InferenceCalculatorOptions::Delegate::LiteRt::Gpu::WEBGPU) {
    share_egl_context = false;
  }
#endif  // defined(__linux__) && !defined(__ANDROID__)
  if (share_egl_context) {
    // We expect EGL context and display to outlive the LiteRT environment.
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kEglContext,
        /*.value=*/reinterpret_cast<int64_t>(gl_context->egl_context()),
    });
    environment_options.push_back(litert::EnvironmentOptions::Option{
        /*.tag=*/litert::EnvironmentOptions::Tag::kEglDisplay,
        /*.value=*/reinterpret_cast<int64_t>(gl_context->egl_display()),
    });
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31

  if (system_handles.runtime != 0) {
    return CreateLiteRtEnvironment(system_handles, environment_options);
  }
  auto environment = litert::Environment::Create(
      litert::EnvironmentOptions(environment_options));
  if (!environment) {
    return absl::InternalError(
        absl::StrCat("Failed to create LiteRt environment: ",
                     environment.Error().Message()));
  }
  return std::move(*environment);
}

// Returns true if the given MP tensor buffer is aligned to the given alignment.
bool IsTensorAligned(const Tensor& tensor, size_t alignment) {
  const auto cpu_read_view = tensor.GetCpuReadView();
  const void* ptr = cpu_read_view.buffer<void>();
  return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

// Copies the source MP tensor to the destination MP tensor.
absl::Status CopyMpTensorToMpTensor(const Tensor& src_tensor,
                                    Tensor& dst_tensor) {
  RET_CHECK_EQ(src_tensor.bytes(), dst_tensor.bytes())
      << "Source and destination tensors must have the same size";
  const auto src_tensor_view = src_tensor.GetCpuReadView();
  auto dst_tensor_view = dst_tensor.GetCpuWriteView();
  std::memcpy(dst_tensor_view.buffer<void>(), src_tensor_view.buffer<void>(),
              src_tensor.bytes());
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<InferenceRunnerLiteRt>>
InferenceRunnerLiteRt::Create(
    api2::Packet<TfLiteModelPtr> model_packet,
    const InferenceCalculatorOptions::Delegate::LiteRt& options,
    const InferenceCalculatorOptions::
        InputOutputConfig* /*absl_nullable - not yet supported*/
            input_output_config,
    MemoryManager* memory_manager,
    std::shared_ptr<mediapipe::GlContext> gl_context,
#if defined(__EMSCRIPTEN__)
    WebGpuService* webgpu_service,
#endif  // __EMSCRIPTEN__
#if MEDIAPIPE_METAL_ENABLED
    void* metal_helper,
#endif  // MEDIAPIPE_METAL_ENABLED
    std::optional<litert::Options> litert_options,
    LiteRtSystemHandles system_handles, Packet op_resolver_packet) {
#if MEDIAPIPE_METAL_ENABLED
  // Read everything we need out of the helper here, while the graph that
  // created it (and therefore its GpuResources) is guaranteed to still be
  // alive. The helper must not be retained beyond this function: see the
  // comment on `metal_command_queue_`.
  id<MTLCommandQueue> metal_command_queue = nil;
  id<MTLDevice> metal_device = nil;
  if (metal_helper != nullptr) {
    MPPMetalHelper* helper = (__bridge MPPMetalHelper*)metal_helper;
    metal_command_queue = helper.mtlCommandQueue;
    metal_device = helper.mtlDevice ?: metal_command_queue.device;
  }
#endif  // MEDIAPIPE_METAL_ENABLED
  ABSL_ASSIGN_OR_RETURN(auto environment, InitializeLiteRtEnvironment(
                                              options, gl_context.get(),
#if MEDIAPIPE_METAL_ENABLED
                                              metal_command_queue, metal_device,
#endif  // MEDIAPIPE_METAL_ENABLED
#if defined(__EMSCRIPTEN__)
                                              webgpu_service,
#endif  // __EMSCRIPTEN__
                                              system_handles));

  // LiteRT does not copy the model buffer, so the model packet must outlive
  // the compiled model -- except in the fully-accelerated GPU case, where
  // ClearModelPacket() intentionally drops it after compilation (see below).
  // The buffer is handed to CompiledModel::Create below, which loads and
  // compiles the model through the LiteRT runtime C API function table.
  const auto* model_allocation = (*model_packet)->allocation();
  const litert::BufferRef<uint8_t> model_buffer(model_allocation->base(),
                                                model_allocation->bytes());
  ABSL_ASSIGN_OR_RETURN(litert::HwAcceleratorSet accelerator,
                        GetLiteRtHwAccelerators(options));

  litert::Options jit_compilation_options;
  if (litert_options) {
    jit_compilation_options = *std::move(litert_options);
  } else {
    LITERT_ASSIGN_OR_RETURN(jit_compilation_options, litert::Options::Create());
  }

  LITERT_RETURN_IF_ERROR(
      jit_compilation_options.SetHardwareAccelerators(accelerator).HasValue());

  if (accelerator & litert::HwAccelerators::kCpu) {
    LITERT_ASSIGN_OR_RETURN(auto& cpu_options,
                            jit_compilation_options.GetCpuOptions());
    cpu_options.SetNumThreads(options.cpu().has_num_threads()
                                  ? options.cpu().num_threads()
                                  : GetCpuDefaultNumThreads());
    if (options.cpu().has_xnnpack() && options.cpu().xnnpack().has_flags()) {
      LITERT_RETURN_IF_ERROR(
          cpu_options.SetXNNPackFlags(options.cpu().xnnpack().flags()));
    }
  }
  if (accelerator & litert::HwAccelerators::kGpu) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_options,
                            jit_compilation_options.GetGpuOptions());
    if (options.gpu().has_precision()) {
      switch (options.gpu().precision()) {
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::FP16:
          gpu_options.SetPrecision(litert::GpuOptions::Precision::kFp16);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::FP32:
          gpu_options.SetPrecision(litert::GpuOptions::Precision::kFp32);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            FP16_WITH_FP32_ACCUM:
          gpu_options.SetPrecision(
              litert::GpuOptions::Precision::kFp16WithFp32Accum);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::DEFAULT:
          gpu_options.SetPrecision(litert::GpuOptions::Precision::kDefault);
          break;
        default:
          return absl::InvalidArgumentError("Unsupported GPU precision");
      }
    }
    if (options.gpu().enable_constant_tensors_sharing()) {
      gpu_options.EnableConstantTensorSharing(true);
    }

    if (options.gpu().hint_fully_delegated_to_single_delegate()) {
      gpu_options.SetHintFullyDelegatedToSingleDelegate(true);
    }

    if (options.gpu().has_backend()) {
      switch (options.gpu().backend()) {
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::OPENGL:
          gpu_options.SetBackend(litert::GpuOptions::Backend::kOpenGl);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::OPENCL:
          gpu_options.SetBackend(litert::GpuOptions::Backend::kOpenCl);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::AUTOMATIC:
          gpu_options.SetBackend(litert::GpuOptions::Backend::kAutomatic);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::WEBGPU:
          gpu_options.SetBackend(litert::GpuOptions::Backend::kWebGpu);
          break;
        default:
          return absl::InvalidArgumentError("Unsupported GPU backend");
      }
    }
    if (options.gpu().has_wait_type()) {
      switch (options.gpu().wait_type()) {
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            WAIT_TYPE_PASSIVE:
          gpu_options.SetSyncExecutionModeWaitType(
              litert::GpuOptions::SyncExecutionModeWaitType::kPassive);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            WAIT_TYPE_ACTIVE:
          gpu_options.SetSyncExecutionModeWaitType(
              litert::GpuOptions::SyncExecutionModeWaitType::kActive);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            WAIT_TYPE_DO_NOT_WAIT:
          gpu_options.SetSyncExecutionModeWaitType(
              litert::GpuOptions::SyncExecutionModeWaitType::kDoNotWait);
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            WAIT_TYPE_UNSPECIFIED:
          gpu_options.SetSyncExecutionModeWaitType(
              litert::GpuOptions::SyncExecutionModeWaitType::kDefault);
          break;
      }
    }
    if (options.gpu().has_cache_options()) {
      const auto& cache = options.gpu().cache_options();
      if (cache.has_serialize_program_cache()) {
        LITERT_RETURN_IF_ERROR(gpu_options.SetSerializeProgramCache(
            cache.serialize_program_cache()));
      }
      if (cache.has_serialization_dir()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetSerializationDir(cache.serialization_dir().c_str()));
      }
      if (cache.has_model_cache_key()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetModelCacheKey(cache.model_cache_key().c_str()));
      }
      if (cache.has_cache_only_compiled_programs()) {
#if MEDIAPIPE_METAL_ENABLED
        if (metal_command_queue != nil &&
            cache.cache_only_compiled_programs()) {
          return absl::InvalidArgumentError(
              "cache_only_compiled_programs (kernel caching) is not supported "
              "for Metal backend. Use full model caching "
              "(serialize_program_cache) "
              "instead.");
        }
#endif  // MEDIAPIPE_METAL_ENABLED
        LITERT_RETURN_IF_ERROR(gpu_options.CacheCompiledProgramsOnly(
            cache.cache_only_compiled_programs()));
      }
      if (cache.has_program_cache_fd()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetProgramCacheFd(cache.program_cache_fd()));
      }
      if (cache.has_weight_cache_fd()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetWeightCacheFd(cache.weight_cache_fd()));
      }
      if (cache.has_serialize_external_tensors()) {
        LITERT_RETURN_IF_ERROR(gpu_options.SetSerializeExternalTensors(
            cache.serialize_external_tensors()));
      }
    }
    if (options.gpu().has_enable_infinite_float_capping()) {
      LITERT_RETURN_IF_ERROR(gpu_options.EnableInfiniteFloatCapping(
          options.gpu().enable_infinite_float_capping()));
    }
    if (options.gpu().has_benchmark_mode()) {
      LITERT_RETURN_IF_ERROR(
          gpu_options.EnableBenchmarkMode(options.gpu().benchmark_mode()));
    }
    if (options.gpu().has_allow_src_quantized_fc_conv_ops()) {
      LITERT_RETURN_IF_ERROR(gpu_options.EnableAllowSrcQuantizedFcConvOps(
          options.gpu().allow_src_quantized_fc_conv_ops()));
    }
    if (options.gpu().has_buffer_storage_type()) {
      switch (options.gpu().buffer_storage_type()) {
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            BUFFER_STORAGE_TYPE_UNSPECIFIED:
          LITERT_RETURN_IF_ERROR(gpu_options.SetBufferStorageType(
              litert::GpuOptions::BufferStorageType::kDefault));
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            BUFFER_STORAGE_TYPE_BUFFER:
          LITERT_RETURN_IF_ERROR(gpu_options.SetBufferStorageType(
              litert::GpuOptions::BufferStorageType::kBuffer));
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::
            BUFFER_STORAGE_TYPE_TEXTURE_2D:
          LITERT_RETURN_IF_ERROR(gpu_options.SetBufferStorageType(
              litert::GpuOptions::BufferStorageType::kTexture2D));
          break;
        default:
          return absl::InvalidArgumentError(
              "Unsupported GPU buffer storage type");
      }
    }
    for (const std::string& pattern :
         options.gpu().buffer_storage_tensor_patterns()) {
      LITERT_RETURN_IF_ERROR(
          gpu_options.AddBufferStorageTensorPattern(pattern.c_str()));
    }
    if (options.gpu().has_external_tensors_mode()) {
      LITERT_RETURN_IF_ERROR(gpu_options.EnableExternalTensorsMode(
          options.gpu().external_tensors_mode()));
    }
    for (const std::string& pattern :
         options.gpu().external_tensor_patterns()) {
      LITERT_RETURN_IF_ERROR(
          gpu_options.AddExternalTensorPattern(pattern.c_str()));
    }
    if (options.gpu().has_madvise_original_shared_tensors()) {
      LITERT_RETURN_IF_ERROR(gpu_options.SetMadviseOriginalSharedTensors(
          options.gpu().madvise_original_shared_tensors()));
    }
    if (options.gpu().has_priority()) {
      switch (options.gpu().priority()) {
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::PRIORITY_HIGH:
          LITERT_RETURN_IF_ERROR(
              gpu_options.SetPriority(litert::GpuOptions::Priority::kHigh));
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::PRIORITY_NORMAL:
          LITERT_RETURN_IF_ERROR(
              gpu_options.SetPriority(litert::GpuOptions::Priority::kNormal));
          break;
        case InferenceCalculatorOptions::Delegate::LiteRt::Gpu::PRIORITY_LOW:
          LITERT_RETURN_IF_ERROR(
              gpu_options.SetPriority(litert::GpuOptions::Priority::kLow));
          break;
        default:
          break;
      }
    }
    if (options.gpu().has_convert_weights_on_gpu()) {
      LITERT_RETURN_IF_ERROR(gpu_options.SetConvertWeightsOnGpu(
          options.gpu().convert_weights_on_gpu()));
    }
    if (options.gpu().has_prefer_texture_weights()) {
      LITERT_RETURN_IF_ERROR(gpu_options.SetPreferTextureWeights(
          options.gpu().prefer_texture_weights()));
    }
    if (options.gpu().has_wait_for_weights_conversion_complete()) {
      LITERT_RETURN_IF_ERROR(gpu_options.WaitForWeightsConversionComplete(
          options.gpu().wait_for_weights_conversion_complete()));
    }
    if (options.gpu().has_num_steps_of_command_buffer_preparations()) {
      LITERT_RETURN_IF_ERROR(gpu_options.SetNumStepsOfCommandBufferPreparations(
          options.gpu().num_steps_of_command_buffer_preparations()));
    }
    if (options.gpu().has_opencl()) {
      const auto& opencl = options.gpu().opencl();
      if (opencl.has_hint_waiting_for_completion()) {
        LITERT_RETURN_IF_ERROR(gpu_options.HintWaitingForCompletion(
            opencl.hint_waiting_for_completion()));
      }
      if (opencl.has_kernel_batch_size()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetKernelBatchSize(opencl.kernel_batch_size()));
      }
    }
    if (options.gpu().has_webgpu()) {
      const auto& webgpu = options.gpu().webgpu();
      if (webgpu.has_preferred_device_substr()) {
        LITERT_RETURN_IF_ERROR(gpu_options.SetPreferredDeviceSubstr(
            webgpu.preferred_device_substr().c_str()));
      }
      if (webgpu.has_num_threads_to_upload()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.SetNumThreadsToUpload(webgpu.num_threads_to_upload()));
      }
      if (webgpu.has_num_threads_to_compile()) {
        LITERT_RETURN_IF_ERROR(gpu_options.SetNumThreadsToCompile(
            webgpu.num_threads_to_compile()));
      }
    }
    if (options.gpu().has_vulkan() &&
        options.gpu().vulkan().has_disable_shader_optimization()) {
      LITERT_RETURN_IF_ERROR(gpu_options.DisableShaderOptimization(
          options.gpu().vulkan().disable_shader_optimization()));
    }
    if (options.gpu().has_metal()) {
#ifdef __APPLE__
      const auto& metal = options.gpu().metal();
      if (metal.has_use_argument_buffers()) {
        LITERT_RETURN_IF_ERROR(gpu_options.SetUseMetalArgumentBuffers(
            metal.use_argument_buffers()));
      }
      if (metal.has_enable_residency_set()) {
        LITERT_RETURN_IF_ERROR(
            gpu_options.EnableMetalResidencySet(metal.enable_residency_set()));
      }
#else
      return absl::InvalidArgumentError(
          "LiteRt::Gpu::Metal options are only supported on Apple platforms.");
#endif  // __APPLE__
    }
  }
  if (accelerator & litert::HwAccelerators::kNpu) {
    bool handled_npu_options = false;
#ifndef BUILD_FOR_3P
    if (options.npu().has_darwinn()) {
      handled_npu_options = true;
      const auto& darwinn_proto = options.npu().darwinn();
      LITERT_ASSIGN_OR_RETURN(
          auto& google_tensor_options,
          jit_compilation_options.GetOptions<GoogleTensorOptions>());
      ABSL_ASSIGN_OR_RETURN(
          const std::optional<GoogleTensorOptions::PerformanceMode>
              performance_mode,
          ToLiteRtGoogleTensorPerformanceMode(
              darwinn_proto.performance_mode()));
      // For PERFORMANCE_MODE_DEFAULT (or unset), keeps a mode set in the
      // `litert_options` of direct callers, else uses kBalanced (the default of
      // GetPerformanceMode()).
      google_tensor_options.SetPerformanceMode(performance_mode.value_or(
          google_tensor_options.GetPerformanceMode()));
    }
#endif  // BUILD_FOR_3P
    if (!handled_npu_options && options.npu().has_qualcomm()) {
      LITERT_ASSIGN_OR_RETURN(
          auto& qualcomm_options,
          jit_compilation_options
              .GetOptions<::litert::qualcomm::QualcommOptions>());
      const auto& qualcomm_proto = options.npu().qualcomm();
      if (qualcomm_proto.has_htp_performance_mode()) {
        LITERT_ASSIGN_OR_RETURN(
            auto mode,
            ToLiteRtHtpPerformanceMode(qualcomm_proto.htp_performance_mode()));
        qualcomm_options.SetHtpPerformanceMode(mode);
      }
      if (qualcomm_proto.has_log_level()) {
        LITERT_ASSIGN_OR_RETURN(auto log_level,
                                ToLiteRtLogLevel(qualcomm_proto.log_level()));
        qualcomm_options.SetLogLevel(log_level);
      }
      if (qualcomm_proto.has_htp_pd_session()) {
        LITERT_ASSIGN_OR_RETURN(
            auto htp_pd_session,
            ToLiteRtHtpPdSession(qualcomm_proto.htp_pd_session()));
        qualcomm_options.SetHtpPdSession(htp_pd_session);
      }
    }
  }

  // TODO: Inline into LITERT_ASSIGN_OR_RETURN via
  // ErrorStatusBuilder::SetStatus once available.
  auto compiled_model_or = litert::CompiledModel::Create(
      environment, model_buffer, jit_compilation_options);
  if (!compiled_model_or &&
      compiled_model_or.Error().StatusValue() ==
          litert::Status::kErrorCompilation &&
      !(accelerator & litert::HwAccelerators::kCpu)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Model contains operations or configurations not supported by the ",
        (accelerator & litert::HwAccelerators::kGpu) ? "GPU" : "NPU",
        " delegate: ", compiled_model_or.Error().Message()));
  }
  LITERT_ASSIGN_OR_RETURN(litert::CompiledModel compiled_model,
                          std::move(compiled_model_or));
  LITERT_ASSIGN_OR_RETURN(auto signatures, compiled_model.GetSignatures());
  const int num_signatures = signatures.size();
  RET_CHECK_GT(num_signatures, 0) << "Model must have at least one signature";

  LITERT_ASSIGN_OR_RETURN(bool is_fully_accelerated,
                          compiled_model.IsFullyAccelerated());
  bool release_model_packet = false;
  // Release the model packet if the model is fully accelerated and the
  // accelerator is GPU. This is aiming to reduce the peak memory usage.
  if (is_fully_accelerated && (accelerator & litert::HwAccelerators::kGpu)) {
    release_model_packet = true;
  }
  int signature_index = 0;
  if (num_signatures > 1) {
    // Find the specified signature for models with multiple signatures.
    // If not specified, use the default signature key.
    absl::string_view signature_key =
        options.has_signature_key()
            ? options.signature_key()
            : litert::CompiledModel::DefaultSignatureKey();
    auto signature_itr =
        absl::c_find_if(signatures, [signature_key](const auto& signature) {
          return signature.Key() == signature_key;
        });
    RET_CHECK(signature_itr != signatures.end())
        << "Signature key not found: " << signature_key;
    signature_index = std::distance(signatures.begin(), signature_itr);
  }

  bool run_async = options.run_async();
  bool enable_dynamic_resize = options.enable_dynamic_resize();
  bool use_npu = options.has_npu();

  InputOutputTensorNames input_output_tensor_names =
      CreateInputOutputTensorNames(signatures);

  litert::SimpleSignature signature = std::move(signatures[signature_index]);

  std::unique_ptr<InferenceFeedbackManagerLiteRt> feedback_manager;
  if (input_output_config) {
    // The feedback manager is only using the compiled model during
    // initialization, so it's safe to move it after the feedback manager is
    // created.
    feedback_manager = std::make_unique<InferenceFeedbackManagerLiteRt>();
    ABSL_RETURN_IF_ERROR(feedback_manager->Init(*input_output_config,
                                                input_output_tensor_names,
                                                &compiled_model, signature));
  }

  const size_t num_inputs = signature.InputNames().size();
  const size_t num_outputs = signature.OutputNames().size();

  // Decided once per model: see HasDynamicDimension() for which tensors force
  // the runner onto the runtime-layout path.
  ABSL_ASSIGN_OR_RETURN(const bool has_dynamic_dimension,
                        HasDynamicDimension(signature, enable_dynamic_resize));

  auto runner =
      std::unique_ptr<InferenceRunnerLiteRt>(new InferenceRunnerLiteRt(
          memory_manager,
#if defined(__EMSCRIPTEN__)
          webgpu_service,
#endif  // __EMSCRIPTEN__
          std::move(gl_context), std::move(model_packet),
          std::move(op_resolver_packet),
          std::make_unique<litert::Environment>(std::move(environment)),
          std::make_unique<litert::CompiledModel>(std::move(compiled_model)),
          run_async, enable_dynamic_resize, has_dynamic_dimension, use_npu,
          release_model_packet, signature_index, std::move(signature),
          std::move(input_output_tensor_names), std::move(feedback_manager)
#if MEDIAPIPE_METAL_ENABLED
                                                    ,
          metal_command_queue
#endif  // MEDIAPIPE_METAL_ENABLED
          ));

  runner->managed_input_buffers_.resize(num_inputs);
  runner->managed_output_buffers_.resize(num_outputs);

  std::vector<litert::TensorBufferRequirements> reqs;
  reqs.reserve(num_inputs);
  for (int i = 0; i < num_inputs; ++i) {
    LITERT_ASSIGN_OR_RETURN(
        litert::TensorBufferRequirements req,
        runner->compiled_model_->GetInputBufferRequirements(signature_index, i),
        _ << "Failed to get input buffer requirements for input " << i);
    reqs.push_back(std::move(req));
  }
  runner->cached_input_buffer_requirements_ = std::move(reqs);

  if (release_model_packet) {
    runner->ClearModelPacket();
  }

  return runner;
}

InferenceRunnerLiteRt::InferenceRunnerLiteRt(
    MemoryManager* memory_manager,
#if defined(__EMSCRIPTEN__)
    WebGpuService* webgpu_service,
#endif  // __EMSCRIPTEN__
    std::shared_ptr<mediapipe::GlContext> gl_context,
    api2::Packet<TfLiteModelPtr> model_packet, Packet op_resolver_packet,
    std::unique_ptr<litert::Environment> environment,
    std::unique_ptr<litert::CompiledModel> compiled_model, bool run_async,
    bool enable_dynamic_resize, bool has_dynamic_dimension, bool use_npu,
    bool release_model_packet, int signature_index,
    litert::SimpleSignature signature,
    InputOutputTensorNames input_output_tensor_names,
    std::unique_ptr<InferenceFeedbackManagerLiteRt> feedback_manager
#if MEDIAPIPE_METAL_ENABLED
    ,
    id<MTLCommandQueue> metal_command_queue
#endif  // MEDIAPIPE_METAL_ENABLED
    )
    : memory_manager_(memory_manager),
#if defined(__EMSCRIPTEN__)
      webgpu_service_(webgpu_service),
#endif  // __EMSCRIPTEN__
      gl_context_(std::move(gl_context)),
      model_packet_(std::move(model_packet)),
      op_resolver_packet_(std::move(op_resolver_packet)),
      environment_(std::move(environment)),
      compiled_model_(std::move(compiled_model)),
      run_async_(run_async),
      signature_index_(signature_index),
      signature_(std::move(signature)),
      enable_dynamic_resize_(enable_dynamic_resize),
      use_npu_(use_npu),
      has_dynamic_dimension_(has_dynamic_dimension),
      input_output_tensor_names_(std::move(input_output_tensor_names)),
      feedback_manager_(std::move(feedback_manager)) {
#if MEDIAPIPE_METAL_ENABLED
  if (metal_command_queue != nil) {
    metal_command_queue_ = (__bridge_retained void*)metal_command_queue;
  }
#endif  // MEDIAPIPE_METAL_ENABLED
}

InferenceRunnerLiteRt::~InferenceRunnerLiteRt() {
#if MEDIAPIPE_METAL_ENABLED
  if (metal_command_buffer_) {
    id<MTLCommandBuffer> command_buffer =
        (__bridge_transfer id<MTLCommandBuffer>)metal_command_buffer_;
    (void)command_buffer;
    metal_command_buffer_ = nullptr;
  }
#endif  // MEDIAPIPE_METAL_ENABLED
  absl::Status status = Close();
  if (!status.ok()) {
    ABSL_LOG(DFATAL) << "Failed to shut down InferenceRunnerLiteRt: " << status;
  }
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  if (gl_context_) {
    gl_context_->Run([this]() {
#if MEDIAPIPE_TENSOR_USE_AHWB
      {
        absl::MutexLock lock(&ahwb_buffer_cache_->mutex);
        ahwb_buffer_cache_->entries.clear();
      }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
      managed_input_buffers_.clear();
      managed_output_buffers_.clear();
      feedback_manager_.reset();
      compiled_model_.reset();
      environment_.reset();
    });
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
#if MEDIAPIPE_TENSOR_USE_AHWB
  // Fallback for runners without a GL context (or non-GL builds); a no-op if
  // the cache was already cleared on the GL thread above.
  {
    absl::MutexLock lock(&ahwb_buffer_cache_->mutex);
    ahwb_buffer_cache_->entries.clear();
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
  managed_input_buffers_.clear();
  managed_output_buffers_.clear();
  feedback_manager_.reset();
  compiled_model_.reset();
  environment_.reset();
#if MEDIAPIPE_METAL_ENABLED
  // Released last: `environment_` holds an unretained pointer to this queue.
  if (metal_command_queue_) {
    id<MTLCommandQueue> command_queue =
        (__bridge_transfer id<MTLCommandQueue>)metal_command_queue_;
    (void)command_queue;
    metal_command_queue_ = nullptr;
  }
#endif  // MEDIAPIPE_METAL_ENABLED
}

absl::Status InferenceRunnerLiteRt::Close() { return ReleaseAhwbBufferCache(); }

absl::Status InferenceRunnerLiteRt::ReleaseAhwbBufferCache() {
#if MEDIAPIPE_TENSOR_USE_AHWB
  ABSL_RETURN_IF_ERROR(CleanAsyncRunStates(/*wait_for_all=*/true));
  auto release = [this]() -> absl::Status {
    {
      absl::MutexLock lock(&ahwb_buffer_cache_->mutex);
      ahwb_buffer_cache_->entries.clear();
    }
    return absl::OkStatus();
  };
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  // TensorBuffers may hold GL/CL interop resources, see destructor.
  if (gl_context_) {
    return gl_context_->Run(release);
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  return release();
#else
  return absl::OkStatus();
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
}

// Creates a ranked tensor type for the given input tensor.
absl::StatusOr<litert::RankedTensorType>
InferenceRunnerLiteRt::CreateInputRankedTensorType(
    const litert::RankedTensorType& tensor_type, const Tensor& mp_input_tensor,
    int tensor_index) {
  absl::Span<const int> litert_shape = tensor_type.Layout().Dimensions();

  // Check if dynamic resizing is enabled and the tensor has a dynamic
  // dimension. This mirrors the input condition of HasDynamicDimension(), so
  // `has_dynamic_dimension_` is already true whenever this branch is taken.
  if (enable_dynamic_resize_ && absl::c_linear_search(litert_shape, -1)) {
    // Check if shapes are compatible first (allowing for dynamic dimensions)
    ABSL_RETURN_IF_ERROR(
        AreTensorSpecsCompatible(tensor_type, mp_input_tensor));

    // Shapes are compatible, try resize
    const auto& mp_dims = mp_input_tensor.shape().dims;
    VLOG(1) << "Resizing input tensor " << tensor_index << " from "
            << absl::StrJoin(litert_shape, "x") << " to "
            << absl::StrJoin(mp_dims, "x");

    LITERT_RETURN_IF_ERROR(compiled_model_->ResizeInputTensor(
        signature_index_, tensor_index, mp_dims));

    // Resizing invalidates the previously computed buffer requirements of this
    // input tensor, so refresh the cached entry.
    LITERT_ASSIGN_OR_RETURN(
        litert::TensorBufferRequirements resized_requirements,
        compiled_model_->GetInputBufferRequirements(signature_index_,
                                                    tensor_index),
        _ << "Failed to get input buffer requirements for input "
          << tensor_index);
    cached_input_buffer_requirements_[tensor_index] =
        std::move(resized_requirements);

    return litert::RankedTensorType(
        tensor_type.ElementType(),
        litert::Layout(litert::BuildLayout(mp_dims)));
  } else {
    ABSL_RETURN_IF_ERROR(AreTensorSpecsEqual(tensor_type, mp_input_tensor));
  }
  return tensor_type;
}

// Creates a ranked tensor type for the given output tensor.
absl::StatusOr<litert::RankedTensorType>
InferenceRunnerLiteRt::CreateOutputRankedTensorType(
    const litert::RankedTensorType& model_tensor_type, litert::Layout layout) {
  // Models whose tensors only get their real shape at runtime (dynamic input
  // dims, rank-0 declared outputs; see HasDynamicDimension()) must use the
  // runtime layout reported by the compiled model. Otherwise the declared type
  // is already exact.
  if (!has_dynamic_dimension_) {
    return model_tensor_type;
  }

  return litert::RankedTensorType(model_tensor_type.ElementType(),
                                  std::move(layout));
}

InputOutputTensorNames InferenceRunnerLiteRt::CreateInputOutputTensorNames(
    const std::vector<litert::SimpleSignature>& signatures) {
  InputOutputTensorNames input_output_tensor_names;
  for (const auto& signature : signatures) {
    SignatureInputOutputTensorNames signature_input_output_tensor_names;
    for (const auto& tensor_name : signature.InputNames()) {
      signature_input_output_tensor_names.input_tensor_names.emplace_back(
          tensor_name);
    }
    for (const auto& tensor_name : signature.OutputNames()) {
      signature_input_output_tensor_names.output_tensor_names.emplace_back(
          tensor_name);
    }
    input_output_tensor_names[signature.Key()] =
        std::move(signature_input_output_tensor_names);
  }
  return input_output_tensor_names;
}

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateGlInputTensorBufferFromMpTensor(
    const Tensor& mp_input_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorReadView>&
        mp_input_tensor_views) {
  auto input_tensor_view = mp_input_tensor.GetOpenGlBufferReadView();
  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromGlBuffer(
          *environment_, tensor_type, GL_SHADER_STORAGE_BUFFER,
          input_tensor_view.name(), mp_input_tensor.bytes(), /*offset=*/0));
  mp_input_tensor_views.push_back(std::move(input_tensor_view));
  return litert_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateGlOutputTensorBufferFromMpTensor(
    const Tensor& mp_output_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorWriteView>&
        mp_output_tensor_views) {
  auto output_tensor_view = mp_output_tensor.GetOpenGlBufferWriteView();
  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromGlBuffer(
          *environment_, tensor_type, GL_SHADER_STORAGE_BUFFER,
          output_tensor_view.name(), mp_output_tensor.bytes(), /*offset=*/0));
  mp_output_tensor_views.push_back(std::move(output_tensor_view));
  return litert_buffer;
}
#endif

#if defined(__EMSCRIPTEN__)
absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateWebGpuInputTensorBufferFromMpTensor(
    const Tensor& mp_input_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorReadView>&
        mp_input_tensor_views) {
  auto input_tensor_view =
      mp_input_tensor.GetWebGpuTexture2dReadView(*webgpu_service_);
  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromWebGpuTexture(
          *environment_, tensor_type, input_tensor_view.name().Get(),
          mp_input_tensor.bytes()));
  mp_input_tensor_views.push_back(std::move(input_tensor_view));
  return litert_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateWebGpuOutputTensorBufferFromMpTensor(
    const Tensor& mp_output_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorWriteView>&
        mp_output_tensor_views) {
  auto output_tensor_view =
      mp_output_tensor.GetWebGpuTexture2dWriteView(*webgpu_service_);
  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromWebGpuTexture(
          *environment_, tensor_type, output_tensor_view.name().Get(),
          mp_output_tensor.bytes()));
  mp_output_tensor_views.push_back(std::move(output_tensor_view));
  return litert_buffer;
}
#endif  // defined(__EMSCRIPTEN__)

#if MEDIAPIPE_METAL_ENABLED

id<MTLCommandBuffer> InferenceRunnerLiteRt::GetMetalCommandBuffer() {
  id<MTLCommandBuffer> command_buffer =
      (__bridge id<MTLCommandBuffer>)metal_command_buffer_;
  if (command_buffer) {
    return command_buffer;
  }

  // Create the command buffer from the queue we retained at construction time.
  // Do NOT route this through MPPMetalHelper: this runner may outlive the
  // graph whose GpuResources the helper points at (b/561616000).
  id<MTLCommandQueue> command_queue =
      (__bridge id<MTLCommandQueue>)metal_command_queue_;
  if (command_queue) {
    command_buffer = [command_queue commandBuffer];
    metal_command_buffer_ = (__bridge_retained void*)command_buffer;
  }
  return command_buffer;
}

absl::StatusOr<const Tensor*>
InferenceRunnerLiteRt::ConvertTensorChannelsIfNeeded(
    const Tensor& mp_input_tensor, const litert::RankedTensorType& tensor_type,
    InferenceRunContext& ctx) {
  auto model_dims = tensor_type.Layout().Dimensions();
  const auto& mp_dims = mp_input_tensor.shape().dims;

  int model_h = 1, model_w = 1, model_c = 1, model_n = 1;
  if (model_dims.size() == 4) {
    model_n = model_dims[0];
    model_h = model_dims[1];
    model_w = model_dims[2];
    model_c = model_dims[3];
  } else if (model_dims.size() == 3) {
    model_h = model_dims[0];
    model_w = model_dims[1];
    model_c = model_dims[2];
  }

  int mp_h = 1, mp_w = 1, mp_c = 1, mp_n = 1;
  if (mp_dims.size() == 4) {
    mp_n = mp_dims[0];
    mp_h = mp_dims[1];
    mp_w = mp_dims[2];
    mp_c = mp_dims[3];
  } else if (mp_dims.size() == 3) {
    mp_h = mp_dims[0];
    mp_w = mp_dims[1];
    mp_c = mp_dims[2];
  }

  if (model_c != mp_c && model_h == mp_h && model_w == mp_w) {
    auto converted_tensor = std::make_unique<Tensor>(
        mp_input_tensor.element_type(),
        Tensor::Shape{mp_n, mp_h, mp_w, model_c}, memory_manager_);

    auto src_view = mp_input_tensor.GetCpuReadView();
    auto dst_view = converted_tensor->GetCpuWriteView();

    int num_pixels = mp_n * mp_h * mp_w;
    size_t element_size = mp_input_tensor.element_size();
    size_t pixel_size_src = mp_c * element_size;
    size_t pixel_size_dst = model_c * element_size;
    const uint8_t* src_ptr =
        reinterpret_cast<const uint8_t*>(src_view.buffer<void>());
    uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(dst_view.buffer<void>());

    size_t bytes_to_copy = std::min(mp_c, model_c) * element_size;

    for (int p = 0; p < num_pixels; ++p) {
      // Copy matching channels
      std::memcpy(dst_ptr + p * pixel_size_dst, src_ptr + p * pixel_size_src,
                  bytes_to_copy);

      // Pad with zeros if model expects more channels
      if (model_c > mp_c) {
        std::memset(dst_ptr + p * pixel_size_dst + bytes_to_copy, 0,
                    (model_c - mp_c) * element_size);
      }
    }

    const Tensor* result = converted_tensor.get();
    ctx.temporary_tensors.push_back(std::move(converted_tensor));
    return result;
  }

  return &mp_input_tensor;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateMetalInputTensorBufferFromMpTensor(
    const Tensor& mp_input_tensor, const litert::RankedTensorType& tensor_type,
    InferenceRunContext& ctx) {
  id<MTLCommandBuffer> command_buffer = GetMetalCommandBuffer();
  if (!command_buffer) {
    return absl::InternalError("Failed to create metal command buffer");
  }

  const Tensor* tensor_to_use = &mp_input_tensor;

  auto mtl_input_view =
      MtlBufferView::GetReadView(*tensor_to_use, command_buffer);

  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromMetalBuffer(
          *environment_, tensor_type,
          litert::TensorBufferType::kMetalBufferPacked,
          (__bridge void*)mtl_input_view.buffer(), tensor_to_use->bytes()));

  ctx.active_input_views.push_back(std::move(mtl_input_view));
  return litert_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateMetalOutputTensorBufferFromMpTensor(
    const Tensor& mp_output_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorWriteView>&
        mp_output_tensor_views) {
  id<MTLCommandBuffer> command_buffer = GetMetalCommandBuffer();
  if (!command_buffer) {
    return absl::InternalError("Failed to create metal command buffer");
  }
  auto mtl_output_view =
      MtlBufferView::GetWriteView(mp_output_tensor, command_buffer);

  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromMetalBuffer(
          *environment_, tensor_type,
          litert::TensorBufferType::kMetalBufferPacked,
          (__bridge void*)mtl_output_view.buffer(), mp_output_tensor.bytes()));
  mp_output_tensor_views.push_back(std::move(mtl_output_view));
  return litert_buffer;
}
#endif  // MEDIAPIPE_METAL_ENABLED

#if MEDIAPIPE_TENSOR_USE_AHWB

absl::StatusOr<int> DupFd(int fd) {
  RET_CHECK_GE(fd, 0) << "Invalid fd: " << fd;
  int dup_fd = -1;
  if (dup_fd = dup(fd); dup_fd < 0) {
    return absl::InternalError(
        absl::StrCat("Failed to duplicate fd: ", fd, ": ", strerror(errno)));
  }
  return dup_fd;
}

bool InferenceRunnerLiteRt::IsAhwbTensorBufferInUse(
    LiteRtTensorBuffer handle, const InferenceRunContext& ctx) const {
  auto contains_handle = [handle](const std::vector<litert::TensorBuffer>& v) {
    return absl::c_any_of(
        v, [handle](const auto& buf) { return buf.Get() == handle; });
  };
  if (contains_handle(ctx.litert_inputs) ||
      contains_handle(ctx.litert_outputs)) {
    return true;
  }
  if (run_async_) {
    absl::MutexLock lock(&async_runs_mutex_);
    for (const auto& state : active_async_runs_) {
      if (contains_handle(state.context.litert_inputs) ||
          contains_handle(state.context.litert_outputs)) {
        return true;
      }
    }
  }
  return false;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::GetOrCreateAhwbTensorBuffer(
    const Tensor::AHardwareBufferView& ahwb_view,
    const litert::RankedTensorType& tensor_type,
    const InferenceRunContext& ctx) {
  AHardwareBuffer* ahwb = ahwb_view.handle();
  absl::MutexLock lock(&ahwb_buffer_cache_->mutex);
  auto [it, inserted] = ahwb_buffer_cache_->entries.try_emplace(ahwb);
  if (inserted) {
    ahwb_view.AddHardwareBufferReleaseCallback(
        [weak_cache = std::weak_ptr<AhwbBufferCache>(ahwb_buffer_cache_),
         ahwb]() {
          if (auto cache = weak_cache.lock()) {
            absl::MutexLock lock(&cache->mutex);
            auto node = cache->entries.extract(ahwb);
            (void)node;
          }
        });
  }
  std::vector<litert::TensorBuffer>& cached_buffers = it->second;
  for (auto& candidate : cached_buffers) {
    LITERT_ASSIGN_OR_RETURN(auto cached_type, candidate.TensorType());
    // RankedTensorType::operator== compares element type and layout
    // (dimensions and strides).
    if (cached_type == tensor_type &&
        !IsAhwbTensorBufferInUse(candidate.Get(), ctx)) {
      LITERT_ASSIGN_OR_RETURN(auto duplicated_buffer, candidate.Duplicate());
      return duplicated_buffer;
    }
  }
  LITERT_ASSIGN_OR_RETURN(auto new_buffer, litert::TensorBuffer::CreateFromAhwb(
                                               *environment_, tensor_type, ahwb,
                                               /*ahwb_offset=*/0));
  cached_buffers.push_back(std::move(new_buffer));
  LITERT_ASSIGN_OR_RETURN(auto duplicated_buffer,
                          cached_buffers.back().Duplicate());
  return duplicated_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateAhwbInputTensorBufferFromMpTensor(
    const Tensor& mp_input_tensor, const litert::RankedTensorType& tensor_type,
    InferenceRunContext& ctx) {
  auto input_tensor_view = mp_input_tensor.GetAHardwareBufferReadView();
  ABSL_ASSIGN_OR_RETURN(
      auto litert_buffer,
      GetOrCreateAhwbTensorBuffer(input_tensor_view, tensor_type, ctx));

  const int write_complete_fence_fd =
      input_tensor_view.GetWriteCompleteFenceFd();
  if (write_complete_fence_fd != -1) {
    // If the write complete fence fd is valid, then we need to set it on the
    // LiteRt buffer.
    ABSL_ASSIGN_OR_RETURN(int dup_fd, DupFd(write_complete_fence_fd));
    LITERT_ASSIGN_OR_RETURN(
        auto event, litert::Event::CreateFromSyncFenceFd(*environment_, dup_fd,
                                                         /*owns_fd=*/true));
    LITERT_RETURN_IF_ERROR(litert_buffer.SetEvent(std::move(event)));
  } else if (litert_buffer.HasEvent()) {
    // TensorBuffer::Duplicate() shares the underlying LiteRtTensorBufferT (and
    // its event_ field) with the cached entry, so clear any stale sync event
    // left over from a previous run when no input fence FD is present.
    LITERT_RETURN_IF_ERROR(litert_buffer.ClearEvent());
  }
  ctx.active_input_views.push_back(std::move(input_tensor_view));
  return litert_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateAhwbOutputTensorBufferFromMpTensor(
    const Tensor& mp_output_tensor, const litert::RankedTensorType& tensor_type,
    InferenceRunContext& ctx) {
  auto output_tensor_view = mp_output_tensor.GetAHardwareBufferWriteView();
  ABSL_ASSIGN_OR_RETURN(
      auto output_buffer,
      GetOrCreateAhwbTensorBuffer(output_tensor_view, tensor_type, ctx));
  if (output_buffer.HasEvent()) {
    // TensorBuffer::Duplicate() shares the underlying LiteRtTensorBufferT (and
    // its event_ field) with the cached entry, so clear any stale event left on
    // a pooled AHardwareBuffer from a prior async output or fenced input run.
    LITERT_RETURN_IF_ERROR(output_buffer.ClearEvent());
  }
  ctx.active_output_views.push_back(std::move(output_tensor_view));
  return output_buffer;
}

#endif  // MEDIAPIPE_TENSOR_USE_AHWB

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateCpuInputTensorBufferFromMpTensor(
    const Tensor& tensor, const litert::RankedTensorType& tensor_type,
    size_t alignment,
    std::vector<InferenceRunnerLiteRt::MpTensorReadView>& mp_input_tensor_views,
    std::vector<std::unique_ptr<Tensor>>& mp_aligned_input_tensors) {
  if (IsTensorAligned(tensor, alignment)) {
    // Alignment requirement met, create with zero-copy.
    auto input_tensor_view = tensor.GetCpuReadView();
    const void* input_tensor_data = input_tensor_view.buffer<void>();
    LITERT_ASSIGN_OR_RETURN(
        auto litert_buffer,
        litert::TensorBuffer::CreateFromHostMemory(
            *environment_, tensor_type, const_cast<void*>(input_tensor_data),
            tensor.bytes()));
    mp_input_tensor_views.push_back(std::move(input_tensor_view));
    return litert_buffer;
  }
  // Alignment requirement not met, create a new aligned MP tensor.
  ABSL_LOG_FIRST_N(WARNING, 1)
      << "Input tensor memory is not aligned according to LiteRt's "
         "memory "
         "alignment requirements. Reallocating memory and copying data.";
  ABSL_ASSIGN_OR_RETURN(Tensor aligned_mp_input_tensor,
                        CreateTensorFromLiteRtRankedTensorType(
                            tensor_type, memory_manager_, alignment));
  auto aligned_mp_input_tensor_ptr =
      std::make_unique<Tensor>(std::move(aligned_mp_input_tensor));
  ABSL_RETURN_IF_ERROR(
      CopyMpTensorToMpTensor(tensor, *aligned_mp_input_tensor_ptr));
  auto input_tensor_view = aligned_mp_input_tensor_ptr->GetCpuReadView();
  const void* input_tensor_data = input_tensor_view.buffer<void>();
  LITERT_ASSIGN_OR_RETURN(
      auto litert_buffer,
      litert::TensorBuffer::CreateFromHostMemory(
          *environment_, tensor_type, const_cast<void*>(input_tensor_data),
          aligned_mp_input_tensor_ptr->bytes()));
  mp_aligned_input_tensors.push_back(std::move(aligned_mp_input_tensor_ptr));
  mp_input_tensor_views.push_back(std::move(input_tensor_view));
  return litert_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateCpuOutputTensorBufferFromMpTensor(
    const Tensor& mp_output_tensor, const litert::RankedTensorType& tensor_type,
    std::vector<InferenceRunnerLiteRt::MpTensorWriteView>&
        mp_output_tensor_views) {
  const int output_tensor_size_bytes = mp_output_tensor.bytes();
  auto output_tensor_view = mp_output_tensor.GetCpuWriteView();
  void* output_tensor_data = output_tensor_view.buffer<void>();
  LITERT_ASSIGN_OR_RETURN(auto output_buffer,
                          litert::TensorBuffer::CreateFromHostMemory(
                              *environment_, tensor_type, output_tensor_data,
                              output_tensor_size_bytes));
  if (mp_output_tensor.ready_as_ahwb()) {
    // An AHardwareBuffer is mapped to the CPU only while its view is alive, so
    // keep the view until inference completes.
    mp_output_tensor_views.push_back(std::move(output_tensor_view));
  }
  // Otherwise the tensor's CPU buffer stays valid without the view. Releasing
  // the view here avoids holding the locks of all outputs at once, which
  // records a lock order that downstream calculators may violate. AHWB-backed
  // outputs (e.g. when a downstream calculator reads the tensor as a GPU
  // buffer) still keep their views above and thus still record that order.
  return output_buffer;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateInputTensorBufferFromMpTensor(
    litert::TensorBufferType buffer_type, const Tensor& tensor,
    const litert::RankedTensorType& tensor_type, size_t alignment,
    InferenceRunContext& ctx) {
  switch (buffer_type) {
    case litert::TensorBufferType::kHostMemory:
      return CreateCpuInputTensorBufferFromMpTensor(
          tensor, tensor_type, alignment, ctx.active_input_views,
          ctx.temporary_tensors);
#if MEDIAPIPE_TENSOR_USE_AHWB
    case litert::TensorBufferType::kAhwb:
      return CreateAhwbInputTensorBufferFromMpTensor(tensor, tensor_type, ctx);
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
#if MEDIAPIPE_METAL_ENABLED
    case litert::TensorBufferType::kMetalBufferPacked:
      return CreateMetalInputTensorBufferFromMpTensor(tensor, tensor_type, ctx);
#endif  // MEDIAPIPE_METAL_ENABLED
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    case litert::TensorBufferType::kGlBuffer:
      return CreateGlInputTensorBufferFromMpTensor(tensor, tensor_type,
                                                   ctx.active_input_views);
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#if defined(__EMSCRIPTEN__)
    case litert::TensorBufferType::kWebGpuTexture:
      if (webgpu_service_ != nullptr) {
        return CreateWebGpuInputTensorBufferFromMpTensor(
            tensor, tensor_type, ctx.active_input_views);
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported buffer type to create input tensor: ", buffer_type));
      }
#endif  // defined(__EMSCRIPTEN__)
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported buffer type to create input tensor: ", buffer_type));
  }
}

absl::StatusOr<bool> InferenceRunnerLiteRt::NeedsReallocation(
    const std::optional<litert::TensorBuffer>& managed_buffer,
    size_t buffer_size, const litert::RankedTensorType& tensor_type) const {
  if (!managed_buffer.has_value()) return true;

  LITERT_ASSIGN_OR_RETURN(size_t cache_size, managed_buffer->Size());
  if (cache_size != buffer_size) return true;

  LITERT_ASSIGN_OR_RETURN(auto cached_tensor_type,
                          managed_buffer->TensorType());
  return !absl::c_equal(cached_tensor_type.Layout().Dimensions(),
                        tensor_type.Layout().Dimensions());
}

absl::StatusOr<std::optional<litert::TensorBuffer>>
InferenceRunnerLiteRt::TryGetFeedbackBuffer(
    bool is_input, int tensor_index, absl::string_view tensor_name) const {
  if (!feedback_manager_) {
    return std::nullopt;
  }
  bool is_feedback_tensor =
      is_input ? feedback_manager_->IsFeedbackInputTensorAtIndex(tensor_index)
               : feedback_manager_->IsFeedbackOutputTensorAtIndex(tensor_index);
  if (!is_feedback_tensor) {
    return std::nullopt;
  }
  if (!feedback_manager_->Contains(tensor_name)) {
    return absl::InternalError(absl::StrCat(
        "Feedback tensor buffer not found for tensor: ", tensor_name));
  }
  // TODO: Perform lookups based on tensor index, not name.
  LITERT_ASSIGN_OR_RETURN(
      const litert::TensorBuffer& feedback_buffer,
      feedback_manager_->GetFeedbackTensorBuffer(tensor_name));
  LITERT_ASSIGN_OR_RETURN(litert::TensorBuffer buffer_dup,
                          feedback_buffer.Duplicate());
  return std::move(buffer_dup);
}

absl::Status InferenceRunnerLiteRt::PrepareInputBuffers(
    const litert::SimpleSignature& signature, const TensorSpan& tensor_span,
    InferenceRunContext& ctx) {
  const std::vector<litert::StringView> input_names = signature.InputNames();
  RET_CHECK_EQ(input_names.size(),
               tensor_span.size() + GetNumberOfFeedbackTensors());
  std::vector<std::optional<litert::TensorBuffer>> litert_inputs(
      input_names.size());

  // When feedback tensors are present then the model has more inputs than MP
  // has tensors, so we populate feedback buffers directly and map the remaining
  // signature input indices to their corresponding MP Tensors.
  int mp_tensor_index = 0;
  struct TensorIndexPair {
    const Tensor* tensor;
    int idx;
  };
  std::vector<TensorIndexPair> mp_input_tensors;
  mp_input_tensors.reserve(input_names.size());
  for (int i = 0; i < input_names.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::optional<litert::TensorBuffer> feedback_buffer,
        TryGetFeedbackBuffer(/*is_input=*/true, i, input_names[i]));
    if (feedback_buffer) {
      litert_inputs[i] = std::move(*feedback_buffer);
    } else {
      // We have a MP tensor for this model input tensor.
      mp_input_tensors.push_back(
          {.tensor = &tensor_span[mp_tensor_index++], .idx = i});
    }
  }

  // If two runners run in parallel and acquire input tensor ReadViews in
  // different orders, they may deadlock. See b/575484155 for details. This is
  // because Tensors don't actually acquire read locks, but always full locks.
  // Thus, sort tensors by address to ensure consistent lock acquisition order.
  absl::c_sort(mp_input_tensors,
               [](const TensorIndexPair& a, const TensorIndexPair& b) {
                 return std::less<const Tensor*>{}(a.tensor, b.tensor);
               });

  // Also check if the same tensor is passed multiple times. This would lock
  // the same tensor in multiple places, leading to a deadlock.
  auto adjacent_it = std::adjacent_find(
      mp_input_tensors.begin(), mp_input_tensors.end(),
      [](const TensorIndexPair& a, const TensorIndexPair& b) {
        return a.tensor == b.tensor;
      });
  RET_CHECK(adjacent_it == mp_input_tensors.end())
      << "Tensor '" << input_names[adjacent_it->idx]
      << "' is passed multiple times. This is currently not supported.";

  for (const TensorIndexPair& info : mp_input_tensors) {
    int i = info.idx;
    const Tensor* tensor_to_use = info.tensor;

    LITERT_ASSIGN_OR_RETURN(const litert::RankedTensorType model_tensor_type,
                            signature.InputTensorType(i));
    if (model_tensor_type.ElementType() == litert::ElementType::TfString) {
      ABSL_ASSIGN_OR_RETURN(
          litert_inputs[i],
          CreateStringInputTensorBuffer(*environment_, model_tensor_type,
                                        *tensor_to_use));
      continue;
    }

    ABSL_ASSIGN_OR_RETURN(
        litert::TensorBufferType buffer_type,
        ChooseBestBufferType(cached_input_buffer_requirements_[i],
                             tensor_to_use));

#if MEDIAPIPE_METAL_ENABLED
    if (buffer_type == litert::TensorBufferType::kMetalBufferPacked ||
        tensor_to_use->ready_as_metal_buffer()) {
      ABSL_ASSIGN_OR_RETURN(
          tensor_to_use, ConvertTensorChannelsIfNeeded(*tensor_to_use,
                                                       model_tensor_type, ctx));
    }
#endif  // MEDIAPIPE_METAL_ENABLED

    // Note: CreateInputRankedTensorType() may refresh
    // cached_input_buffer_requirements_[i], so it must be read after this call.
    ABSL_ASSIGN_OR_RETURN(
        const litert::RankedTensorType tensor_type,
        CreateInputRankedTensorType(model_tensor_type, *tensor_to_use, i));

    LITERT_ASSIGN_OR_RETURN(size_t buffer_size,
                            cached_input_buffer_requirements_[i].BufferSize());
    LITERT_ASSIGN_OR_RETURN(size_t req_alignment,
                            cached_input_buffer_requirements_[i].Alignment());
    const size_t alignment =
        std::max<size_t>(LITERT_HOST_MEMORY_BUFFER_ALIGNMENT, req_alignment);
    const bool size_mismatch = (buffer_size != tensor_to_use->bytes());
    if (size_mismatch) {
      // Accelerators (e.g. NPU hardware alignment or GPU vec4/PHWC4 padding)
      // may require the physical buffer to be padded, making it larger than the
      // logical tensor size.
      //
      // If there's a mismatch, we allow the LiteRT buffer to be larger and
      // force managed copying because zero-copy is impossible without a
      // matching padding in MP tensors.
      RET_CHECK_GT(buffer_size, tensor_to_use->bytes())
          << "LiteRt input buffer size is smaller than MP input tensor bytes.";
      ABSL_LOG_FIRST_N(WARNING, 1) << absl::StrCat(
          "LiteRT input buffer size (", buffer_size,
          ") differs from MP input tensor size (", tensor_to_use->bytes(),
          "); forcing managed copy fallback.");
    }

    // Host memory input tensors that don't meet the required alignment can't be
    // wrapped with zero-copy. When only the default host memory alignment is
    // required, copy them into the cached managed buffer (which CreateManaged()
    // allocates with that alignment) instead of allocating a new aligned tensor
    // on every run. Stricter alignments (e.g. page-aligned host buffers for GPU
    // zero-copy) keep the per-run aligned copy in
    // CreateCpuInputTensorBufferFromMpTensor().
    const bool unaligned_host_memory =
        !run_async_ && buffer_type == litert::TensorBufferType::kHostMemory &&
        alignment == LITERT_HOST_MEMORY_BUFFER_ALIGNMENT &&
        !IsTensorAligned(*tensor_to_use, alignment);
    const bool use_managed =
        size_mismatch || unaligned_host_memory ||
        absl::c_linear_search(kLiteRtManagedBufferTypes, buffer_type);
    if (use_managed) {
      ABSL_ASSIGN_OR_RETURN(bool needs_realloc,
                            NeedsReallocation(managed_input_buffers_[i],
                                              buffer_size, tensor_type));
      if (!needs_realloc) {
        LITERT_ASSIGN_OR_RETURN(litert::TensorBufferType cached_buffer_type,
                                managed_input_buffers_[i]->BufferType());
        needs_realloc = (cached_buffer_type != buffer_type);
      }

      if (needs_realloc) {
        LITERT_ASSIGN_OR_RETURN(
            auto litert_buffer,
            litert::TensorBuffer::CreateManaged(*environment_, buffer_type,
                                                tensor_type, buffer_size));
        managed_input_buffers_[i] = std::move(litert_buffer);
      }
      ABSL_RETURN_IF_ERROR(CopyMpTensorToLiteRtBuffer(
          *tensor_to_use, *managed_input_buffers_[i]));
      LITERT_ASSIGN_OR_RETURN(litert_inputs[i],
                              managed_input_buffers_[i]->Duplicate());
    } else {
      ABSL_ASSIGN_OR_RETURN(
          litert_inputs[i],
          CreateInputTensorBufferFromMpTensor(buffer_type, *tensor_to_use,
                                              tensor_type, alignment, ctx));
    }
  }

  ctx.litert_inputs.reserve(input_names.size());
  for (std::optional<litert::TensorBuffer>& input : litert_inputs) {
    RET_CHECK(input.has_value());
    ctx.litert_inputs.push_back(*std::move(input));
  }

  return absl::OkStatus();
}

absl::StatusOr<std::vector<Tensor>>
InferenceRunnerLiteRt::CreateMpOutputTensors(
    const litert::SimpleSignature& signature,
    const std::vector<litert::Layout>& output_tensor_layouts) {
  const std::vector<litert::StringView> output_names = signature.OutputNames();
  std::vector<Tensor> mp_output_tensors;
  mp_output_tensors.reserve(output_names.size());

  RET_CHECK_EQ(output_names.size(), output_tensor_layouts.size());

  for (int i = 0; i < output_names.size(); ++i) {
    if (feedback_manager_ &&
        feedback_manager_->IsFeedbackOutputTensorAtIndex(i)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(const litert::RankedTensorType model_tensor_type,
                            signature.OutputTensorType(i));
    ABSL_ASSIGN_OR_RETURN(const litert::RankedTensorType tensor_type,
                          CreateOutputRankedTensorType(
                              model_tensor_type, output_tensor_layouts[i]));

    // Attach the model's output quantization so that quantized outputs can be
    // dequantized downstream, as with the legacy TFLite runners.
    LITERT_ASSIGN_OR_RETURN(const litert::SimpleTensor& model_tensor,
                            signature.OutputTensor(static_cast<size_t>(i)));
    LITERT_ASSIGN_OR_RETURN(
        const auto output_buffer_requirements,
        compiled_model_->GetOutputBufferRequirements(signature_index_, i),
        _ << "Failed to get output buffer requirements for output " << i);
    LITERT_ASSIGN_OR_RETURN(size_t req_alignment,
                            output_buffer_requirements.Alignment());
    const size_t alignment =
        std::max<size_t>(LITERT_HOST_MEMORY_BUFFER_ALIGNMENT, req_alignment);

    ABSL_ASSIGN_OR_RETURN(Tensor mp_output_tensor,
                          CreateTensorFromLiteRtRankedTensorType(
                              tensor_type, memory_manager_, alignment,
                              GetMpQuantizationParameters(model_tensor)));
    mp_output_tensors.push_back(std::move(mp_output_tensor));
  }
  return mp_output_tensors;
}

absl::StatusOr<litert::TensorBuffer>
InferenceRunnerLiteRt::CreateOutputTensorBufferFromMpTensor(
    litert::TensorBufferType buffer_type, const Tensor& tensor,
    const litert::RankedTensorType& tensor_type, InferenceRunContext& ctx) {
  switch (buffer_type) {
    case litert::TensorBufferType::kHostMemory:
      return CreateCpuOutputTensorBufferFromMpTensor(tensor, tensor_type,
                                                     ctx.active_output_views);
#if MEDIAPIPE_METAL_ENABLED
    case litert::TensorBufferType::kMetalBufferPacked:
      return CreateMetalOutputTensorBufferFromMpTensor(tensor, tensor_type,
                                                       ctx.active_output_views);
#endif  // MEDIAPIPE_METAL_ENABLED
#if MEDIAPIPE_TENSOR_USE_AHWB
    case litert::TensorBufferType::kAhwb:
      return CreateAhwbOutputTensorBufferFromMpTensor(tensor, tensor_type, ctx);
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    case litert::TensorBufferType::kGlBuffer:
      return CreateGlOutputTensorBufferFromMpTensor(tensor, tensor_type,
                                                    ctx.active_output_views);
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#if defined(__EMSCRIPTEN__)
    case litert::TensorBufferType::kWebGpuTexture:
      if (webgpu_service_ != nullptr) {
        return CreateWebGpuOutputTensorBufferFromMpTensor(
            tensor, tensor_type, ctx.active_output_views);
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unsupported buffer type to create output tensor: ", buffer_type));
      }
#endif  // defined(__EMSCRIPTEN__)
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported buffer type to create output tensor: ", buffer_type));
  }
}

absl::Status InferenceRunnerLiteRt::PrepareOutputBuffers(
    const litert::SimpleSignature& signature,
    const std::vector<litert::Layout>& output_tensor_layouts,
    const std::vector<Tensor>& mp_output_tensors, InferenceRunContext& ctx) {
  const std::vector<litert::StringView> output_names = signature.OutputNames();
  ctx.litert_outputs.reserve(output_names.size());

  int mp_output_tensor_index = 0;
  for (int i = 0; i < output_names.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::optional<litert::TensorBuffer> feedback_buffer,
        TryGetFeedbackBuffer(/*is_input=*/false, i, output_names[i]));
    if (feedback_buffer.has_value()) {
      ctx.litert_outputs.push_back(*std::move(feedback_buffer));
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(const litert::RankedTensorType model_tensor_type,
                            signature.OutputTensorType(i));
    ABSL_ASSIGN_OR_RETURN(const litert::RankedTensorType tensor_type,
                          CreateOutputRankedTensorType(
                              model_tensor_type, output_tensor_layouts[i]));

    LITERT_ASSIGN_OR_RETURN(
        const auto output_buffer_requirements,
        compiled_model_->GetOutputBufferRequirements(signature_index_, i),
        _ << "Failed to get output buffer requirements for output " << i);

    LITERT_ASSIGN_OR_RETURN(size_t buffer_size,
                            output_buffer_requirements.BufferSize());
    const int mp_output_tensor_bytes =
        mp_output_tensors[mp_output_tensor_index].bytes();
    const bool size_mismatch = (buffer_size != mp_output_tensor_bytes);
    if (size_mismatch) {
      // Accelerators may require padded output buffers. If they differ from
      // the logical MP tensor size, we allow it but force managed copying.
      RET_CHECK_GT(buffer_size, mp_output_tensor_bytes)
          << "LiteRt output buffer size is smaller than MP output tensor "
             "bytes.";
      ABSL_LOG_FIRST_N(WARNING, 1) << absl::StrCat(
          "LiteRT output buffer size (", buffer_size,
          ") differs from MP output tensor size (", mp_output_tensor_bytes,
          "); forcing managed copy fallback.");
    }

    ABSL_ASSIGN_OR_RETURN(litert::TensorBufferType buffer_type,
                          ChooseBestBufferType(output_buffer_requirements));

    const bool use_managed =
        size_mismatch ||
        absl::c_linear_search(kLiteRtManagedBufferTypes, buffer_type);
    if (use_managed) {
      ABSL_ASSIGN_OR_RETURN(bool needs_realloc,
                            NeedsReallocation(managed_output_buffers_[i],
                                              buffer_size, tensor_type));

      if (needs_realloc) {
        LITERT_ASSIGN_OR_RETURN(
            auto litert_buffer,
            litert::TensorBuffer::CreateManaged(*environment_, buffer_type,
                                                tensor_type, buffer_size));
        managed_output_buffers_[i] = std::move(litert_buffer);
      }
      LITERT_ASSIGN_OR_RETURN(litert::TensorBuffer duplicated_buffer,
                              managed_output_buffers_[i]->Duplicate());
      ctx.litert_outputs.push_back(std::move(duplicated_buffer));
      mp_output_tensor_index++;
    } else {
      ABSL_ASSIGN_OR_RETURN(
          litert::TensorBuffer output_tensor,
          CreateOutputTensorBufferFromMpTensor(
              buffer_type, mp_output_tensors[mp_output_tensor_index++],
              tensor_type, ctx));
      ctx.litert_outputs.push_back(std::move(output_tensor));
    }

    LITERT_ASSIGN_OR_RETURN(const litert::SimpleTensor& output_model_tensor,
                            signature.OutputTensor(static_cast<size_t>(i)));
    for (size_t j = 0; j < ctx.litert_inputs.size(); ++j) {
      LITERT_ASSIGN_OR_RETURN(const litert::SimpleTensor& input_model_tensor,
                              signature.InputTensor(j));
      if (input_model_tensor.TensorIndex() ==
          output_model_tensor.TensorIndex()) {
        // When a model output aliases a model input directly (passthrough
        // tensor with no producing operator), registering the output custom
        // allocation overwrites the input custom allocation on the shared
        // subgraph tensor. Pre-populate the output buffer from the input
        // buffer so both in-graph consumers and the returned output tensor see
        // the input data.
        LITERT_ASSIGN_OR_RETURN(size_t src_bytes,
                                ctx.litert_inputs[j].PackedSize());
        LITERT_ASSIGN_OR_RETURN(size_t dst_bytes,
                                ctx.litert_outputs.back().PackedSize());
        RET_CHECK_EQ(src_bytes, dst_bytes)
            << "Packed size mismatch between aliased input " << j << " ("
            << src_bytes << " bytes) and output " << i << " (" << dst_bytes
            << " bytes).";
        LITERT_ASSIGN_OR_RETURN(
            auto src_lock,
            litert::TensorBufferScopedLock::Create(
                ctx.litert_inputs[j], litert::TensorBuffer::LockMode::kRead));
        LITERT_ASSIGN_OR_RETURN(auto dst_lock,
                                litert::TensorBufferScopedLock::Create(
                                    ctx.litert_outputs.back(),
                                    litert::TensorBuffer::LockMode::kWrite));
        if (src_bytes > 0 && dst_lock.second != src_lock.second) {
          std::memcpy(dst_lock.second, src_lock.second, src_bytes);
        }
        break;
      }
    }
  }
  return absl::OkStatus();
}

#if MEDIAPIPE_TENSOR_USE_AHWB
absl::Status InferenceRunnerLiteRt::CleanAsyncRunStates(bool wait_for_all) {
  absl::MutexLock lock(&async_runs_mutex_);
  int count = 0;
  auto it = active_async_runs_.begin();
  while (it != active_async_runs_.end()) {
    bool is_signaled = true;
    for (const auto& fence : it->async_run_fences) {
      if (fence.Get() >= 0) {
        if (wait_for_all) {
          ABSL_RETURN_IF_ERROR(SyncWait(fence, absl::InfiniteDuration()));
        } else {
          ABSL_ASSIGN_OR_RETURN(bool fence_signaled, IsSignaled(fence));
          if (!fence_signaled) {
            is_signaled = false;
            break;
          }
        }
      }
    }

    if (is_signaled) {
      it = active_async_runs_.erase(it);
    } else {
      ++it;
    }
    count++;
  }
  return absl::OkStatus();
}
#endif  // MEDIAPIPE_TENSOR_USE_AHWB

absl::StatusOr<std::vector<Tensor>> InferenceRunnerLiteRt::Run(
    CalculatorContext* cc, const TensorSpan& tensor_span) {
  // Declare `mp_output_tensors` before `ctx` so `ctx.active_output_views`
  // (which holds locks on `mp_output_tensors`'s `view_mutex_`) is destroyed
  // first on any error return.
  std::vector<Tensor> mp_output_tensors;
  InferenceRunContext ctx;

#if MEDIAPIPE_TENSOR_USE_AHWB
  if (run_async_) {
    ABSL_RETURN_IF_ERROR(CleanAsyncRunStates(/*wait_for_all=*/false));
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB

#if MEDIAPIPE_METAL_ENABLED
  auto cleanup_command_buffer = absl::MakeCleanup([this]() {
    if (metal_command_buffer_) {
      id<MTLCommandBuffer> command_buffer =
          (__bridge_transfer id<MTLCommandBuffer>)metal_command_buffer_;
      (void)command_buffer;
      metal_command_buffer_ = nullptr;
    }
  });
  if (metal_command_buffer_) {
    id<MTLCommandBuffer> command_buffer =
        (__bridge_transfer id<MTLCommandBuffer>)metal_command_buffer_;
    (void)command_buffer;
    metal_command_buffer_ = nullptr;
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  ABSL_RETURN_IF_ERROR(PrepareInputBuffers(signature_, tensor_span, ctx));

#if MEDIAPIPE_METAL_ENABLED
  id<MTLCommandBuffer> input_command_buffer = nil;
  if (metal_command_buffer_) {
    input_command_buffer =
        (__bridge_transfer id<MTLCommandBuffer>)metal_command_buffer_;
    metal_command_buffer_ = nullptr;
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  // CreateOutputRankedTensorType() only uses runtime output layouts when
  // `has_dynamic_dimension_` is true. Skipping GetOutputTensorLayouts() for
  // static-shape models avoids both the per-run layout query and an extra
  // AllocateTensors() pass on the first Run() before I/O buffers are bound.
  std::vector<litert::Layout> output_tensor_layouts;
  if (has_dynamic_dimension_) {
    LITERT_ASSIGN_OR_RETURN(
        output_tensor_layouts,
        compiled_model_->GetOutputTensorLayouts(signature_index_,
                                                /*update_allocation=*/true),
        _ << "Failed to allocate tensors and get output tensor layouts.");
  } else {
    output_tensor_layouts.resize(signature_.OutputNames().size());
  }

  ABSL_ASSIGN_OR_RETURN(
      mp_output_tensors,
      CreateMpOutputTensors(signature_, output_tensor_layouts));

  ABSL_RETURN_IF_ERROR(PrepareOutputBuffers(signature_, output_tensor_layouts,
                                            mp_output_tensors, ctx));

#if MEDIAPIPE_METAL_ENABLED
  id<MTLCommandBuffer> output_command_buffer = nil;
  if (metal_command_buffer_) {
    output_command_buffer =
        (__bridge_transfer id<MTLCommandBuffer>)metal_command_buffer_;
    metal_command_buffer_ = nullptr;
  }

  if (input_command_buffer) {
    [input_command_buffer commit];
    [input_command_buffer waitUntilScheduled];
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  // Execute model.
  if (run_async_) {
#if MEDIAPIPE_TENSOR_USE_AHWB
    // First, free any previously registered buffer handles from finished runs.
    ABSL_RETURN_IF_ERROR(CleanAsyncRunStates(/*wait_for_all=*/false));

    if (GetNumberOfFeedbackTensors() > 0) {
      return absl::InternalError(
          "Async execution with feedback tensors is not supported yet.");
    }
    bool async = true;
    LITERT_RETURN_IF_ERROR(compiled_model_->RunAsync(
        signature_index_, ctx.litert_inputs, ctx.litert_outputs, async));
    if (async) {
      // Create vector of SharedFds from LiteRT output buffer events.
      std::vector<SharedFd> litert_output_buffer_fds;
      litert_output_buffer_fds.reserve(ctx.litert_outputs.size());
      for (auto& output_buffer : ctx.litert_outputs) {
        LITERT_ASSIGN_OR_RETURN(auto output_event, output_buffer.GetEvent());
        LITERT_ASSIGN_OR_RETURN(int fd, output_event.DupFd());
        litert_output_buffer_fds.push_back(SharedFd(UniqueFd(fd)));
      }

      // Synchronize when reading is finished for each MP input buffer.
      // This is done by checking that all LiteRT output buffer events (vector
      // of SharedFds) are signaled.
      for (auto& view : ctx.active_input_views) {
        auto& ahwb_view = std::get<Tensor::AHardwareBufferView>(view);
        ahwb_view.SetReadingFinishedFunc(
            MultipleFdsFinishedFunc(litert_output_buffer_fds));
      }
      // Synchronize when writing is finished for each MP output buffer.
      // This is done by checking each respective LiteRT output buffer's event.
      RET_CHECK_EQ(ctx.litert_outputs.size(), ctx.active_output_views.size());
      for (int i = 0; i < ctx.litert_outputs.size(); ++i) {
        LITERT_ASSIGN_OR_RETURN(auto output_event,
                                ctx.litert_outputs[i].GetEvent());
        auto& ahwb_view =
            std::get<Tensor::AHardwareBufferView>(ctx.active_output_views[i]);
        LITERT_ASSIGN_OR_RETURN(int write_finished_fd, output_event.DupFd());
        LITERT_ASSIGN_OR_RETURN(int write_finished_fd_for_func,
                                output_event.DupFd());
        ahwb_view.SetWritingFinishedFD(
            write_finished_fd,
            FdFinishedFunc(SharedFd(UniqueFd(write_finished_fd_for_func))));
      }
      ctx.active_output_views.clear();
      ctx.active_input_views.clear();

      // Move the context and fences to the async run state and add to the
      // queue.
      AsyncRunState async_state;
      async_state.context = std::move(ctx);
      async_state.async_run_fences = std::move(litert_output_buffer_fds);
      {
        absl::MutexLock lock(&async_runs_mutex_);
        active_async_runs_.push_back(std::move(async_state));
      }
    } else {
      ABSL_LOG_FIRST_N(WARNING, 1)
          << "LiteRT async execution requested, but backend fell back to "
             "synchronous execution.";
      ctx.active_output_views.clear();
      ctx.active_input_views.clear();

      ABSL_RETURN_IF_ERROR(CopyLiteRtManagedOutputBuffersToMpTensors(
          ctx.litert_outputs, mp_output_tensors));
    }
#else
    return absl::InternalError("LiteRT requires AHWB support to run async");
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
  } else {
    LITERT_RETURN_IF_ERROR(compiled_model_->Run(
        signature_index_, ctx.litert_inputs, ctx.litert_outputs));

#if MEDIAPIPE_METAL_ENABLED
    if (output_command_buffer) {
      [output_command_buffer commit];
      // The below call is found (manual testing) to resolve flickering issues
      // for some use cases where multiple Metal calculators are involved. See
      // b/302372363.
      [output_command_buffer waitUntilScheduled];
    }
#endif  // MEDIAPIPE_METAL_ENABLED

    ctx.active_output_views.clear();
    ctx.active_input_views.clear();

    ABSL_RETURN_IF_ERROR(CopyLiteRtManagedOutputBuffersToMpTensors(
        ctx.litert_outputs, mp_output_tensors));
  }
  return std::move(mp_output_tensors);
}

absl::Status InferenceRunnerLiteRt::CopyLiteRtManagedOutputBuffersToMpTensors(
    std::vector<litert::TensorBuffer>& output_buffers,
    std::vector<Tensor>& mp_output_tensors) {
  RET_CHECK_EQ(output_buffers.size(),
               mp_output_tensors.size() + GetNumberOfFeedbackTensors());
  int mp_output_tensor_index = 0;
  for (int i = 0; i < output_buffers.size(); ++i) {
    if (feedback_manager_ &&
        feedback_manager_->IsFeedbackOutputTensorAtIndex(i)) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(
        size_t litert_size, output_buffers[i].Size(),
        _ << "Failed to get output buffer size for output " << i);
    LITERT_ASSIGN_OR_RETURN(
        auto buffer_type, output_buffers[i].BufferType(),
        _ << "Failed to get output buffer type for output " << i);

    // If there was a physical/logical size mismatch, we must force copying the
    // output back to the logical MP tensor.
    const bool size_mismatch =
        (litert_size != mp_output_tensors[mp_output_tensor_index].bytes());
    if (size_mismatch ||
        absl::c_linear_search(kLiteRtManagedBufferTypes, buffer_type)) {
      ABSL_RETURN_IF_ERROR(CopyLiteRtBufferToMpTensor(
          output_buffers[i], mp_output_tensors[mp_output_tensor_index]));
    }
    mp_output_tensor_index++;
  }
  return absl::OkStatus();
}

}  // namespace mediapipe
