/* Copyright 2023 The MediaPipe Authors.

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

#include "mediapipe/tasks/c/core/base_options_converter.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "mediapipe/tasks/c/core/base_options.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/core/host_environment.h"

namespace mediapipe::tasks::c::core {
namespace {

mediapipe::tasks::core::BaseOptions::Delegate CppConvertToDelegate(
    const MpDelegate& in) {
  switch (in) {
    case MP_DELEGATE_DEFAULT:
    case MP_DELEGATE_CPU:
      return mediapipe::tasks::core::BaseOptions::Delegate::CPU;
    case MP_DELEGATE_GPU:
      return mediapipe::tasks::core::BaseOptions::Delegate::GPU;
    case MP_DELEGATE_EDGETPU_NNAPI:
      return mediapipe::tasks::core::BaseOptions::Delegate::EDGETPU_NNAPI;
    case MP_DELEGATE_NPU:
      return mediapipe::tasks::core::BaseOptions::Delegate::NPU;
  }
  return mediapipe::tasks::core::BaseOptions::Delegate::CPU;
}

mediapipe::tasks::core::HostEnvironment CppConvertToHostEnvironment(
    const MpHostEnvironment& in) {
  switch (in) {
    case MP_HOST_ENVIRONMENT_ANDROID:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_ANDROID;
    case MP_HOST_ENVIRONMENT_IOS:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_IOS;
    case MP_HOST_ENVIRONMENT_PYTHON:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_PYTHON;
    case MP_HOST_ENVIRONMENT_WEB:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_WEB;
    case MP_HOST_ENVIRONMENT_FLUTTER:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_FLUTTER;
    case MP_HOST_ENVIRONMENT_FLUTTER_WEB:
      return mediapipe::tasks::core::HostEnvironment::
          HOST_ENVIRONMENT_FLUTTER_WEB;
    default:
      return mediapipe::tasks::core::HostEnvironment::HOST_ENVIRONMENT_UNKNOWN;
  }
}

mediapipe::tasks::core::HostSystem CppConvertToHostSystem(
    const MpHostSystem& in) {
  switch (in) {
    case MP_HOST_SYSTEM_LINUX:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_LINUX;
    case MP_HOST_SYSTEM_MAC:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_MAC;
    case MP_HOST_SYSTEM_WINDOWS:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_WINDOWS;
    case MP_HOST_SYSTEM_IOS:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_IOS;
    case MP_HOST_SYSTEM_ANDROID:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_ANDROID;
    default:
      return mediapipe::tasks::core::HostSystem::HOST_SYSTEM_UNKNOWN;
  }
}

mediapipe::tasks::core::BaseOptions::GpuOptions::Backend CppConvertToGpuBackend(
    const MpGpuBackend& in) {
  switch (in) {
    case MP_GPU_BACKEND_OPENGL:
      return mediapipe::tasks::core::BaseOptions::GpuOptions::Backend::OPENGL;
    case MP_GPU_BACKEND_OPENCL:
      return mediapipe::tasks::core::BaseOptions::GpuOptions::Backend::OPENCL;
    case MP_GPU_BACKEND_WEBGPU:
      return mediapipe::tasks::core::BaseOptions::GpuOptions::Backend::WEBGPU;
    case MP_GPU_BACKEND_DEFAULT:
    default:
      return mediapipe::tasks::core::BaseOptions::GpuOptions::Backend::
          AUTOMATIC;
  }
}

}  // namespace

void CppConvertToBaseOptions(const MpBaseOptions& in,
                             mediapipe::tasks::core::BaseOptions* out) {
  out->model_asset_buffer =
      in.model_asset_buffer
          ? std::make_unique<std::string>(
                in.model_asset_buffer,
                in.model_asset_buffer + in.model_asset_buffer_count)
          : nullptr;
  out->model_asset_path =
      in.model_asset_path ? std::string(in.model_asset_path) : "";
  out->delegate = CppConvertToDelegate(in.delegate);
  out->host_environment = CppConvertToHostEnvironment(in.host_environment);
  out->host_system = CppConvertToHostSystem(in.host_system);
  out->host_version = in.host_version ? std::string(in.host_version) : "";
  out->ca_bundle_path = in.ca_bundle_path ? std::string(in.ca_bundle_path) : "";
  out->app_id = in.app_id ? std::string(in.app_id) : "";
  out->app_version = in.app_version ? std::string(in.app_version) : "";
  out->model_asset_descriptor_meta.fd =
      in.file_descriptor != 0 ? in.file_descriptor : -1;

  if ((in.delegate == MP_DELEGATE_DEFAULT || in.delegate == MP_DELEGATE_CPU) &&
      (in.cpu_num_threads > 0 || in.cpu_use_xnnpack)) {
    mediapipe::tasks::core::BaseOptions::CpuOptions cpu_options;
    cpu_options.num_threads = in.cpu_num_threads > 0 ? in.cpu_num_threads : -1;
    cpu_options.use_xnnpack = in.cpu_use_xnnpack;
    out->delegate_options = std::move(cpu_options);
  }

  if (in.delegate == MP_DELEGATE_GPU &&
      ((in.gpu_cached_kernel_path != nullptr &&
        in.gpu_cached_kernel_path[0] != '\0') ||
       (in.gpu_serialized_model_dir != nullptr &&
        in.gpu_serialized_model_dir[0] != '\0') ||
       (in.gpu_model_token != nullptr && in.gpu_model_token[0] != '\0') ||
       in.gpu_backend != MP_GPU_BACKEND_DEFAULT)) {
    mediapipe::tasks::core::BaseOptions::GpuOptions gpu_options;
    if (in.gpu_cached_kernel_path != nullptr) {
      gpu_options.cached_kernel_path = in.gpu_cached_kernel_path;
    }
    if (in.gpu_serialized_model_dir != nullptr) {
      gpu_options.serialized_model_dir = in.gpu_serialized_model_dir;
    }
    if (in.gpu_model_token != nullptr) {
      gpu_options.model_token = in.gpu_model_token;
    }
    gpu_options.backend = CppConvertToGpuBackend(in.gpu_backend);
    out->delegate_options = std::move(gpu_options);
  }

  if (in.delegate == MP_DELEGATE_NPU &&
      in.npu_dispatch_library_dir != nullptr &&
      in.npu_dispatch_library_dir[0] != '\0') {
    mediapipe::tasks::core::BaseOptions::NpuOptions npu_options;
    npu_options.dispatch_library_directory = in.npu_dispatch_library_dir;
    out->delegate_options = std::move(npu_options);
  }

  // Don't load GPU service unless delegate is GPU.
  out->disable_default_service = (in.delegate != MP_DELEGATE_GPU);
}

MpHostEnvironment ToMpHostEnvironment(int host_environment) {
  switch (host_environment) {
    case MP_HOST_ENVIRONMENT_UNKNOWN:
      return MP_HOST_ENVIRONMENT_UNKNOWN;
    case MP_HOST_ENVIRONMENT_ANDROID:
      return MP_HOST_ENVIRONMENT_ANDROID;
    case MP_HOST_ENVIRONMENT_IOS:
      return MP_HOST_ENVIRONMENT_IOS;
    case MP_HOST_ENVIRONMENT_PYTHON:
      return MP_HOST_ENVIRONMENT_PYTHON;
    case MP_HOST_ENVIRONMENT_WEB:
      return MP_HOST_ENVIRONMENT_WEB;
    case MP_HOST_ENVIRONMENT_FLUTTER:
      return MP_HOST_ENVIRONMENT_FLUTTER;
    case MP_HOST_ENVIRONMENT_FLUTTER_WEB:
      return MP_HOST_ENVIRONMENT_FLUTTER_WEB;
    default:
      ABSL_LOG(DFATAL) << "Unknown MpHostEnvironment int value: "
                       << host_environment;
      return MP_HOST_ENVIRONMENT_UNKNOWN;
  }
}

MpHostSystem ToMpHostSystem(int host_system) {
  switch (host_system) {
    case MP_HOST_SYSTEM_UNKNOWN:
      return MP_HOST_SYSTEM_UNKNOWN;
    case MP_HOST_SYSTEM_LINUX:
      return MP_HOST_SYSTEM_LINUX;
    case MP_HOST_SYSTEM_MAC:
      return MP_HOST_SYSTEM_MAC;
    case MP_HOST_SYSTEM_WINDOWS:
      return MP_HOST_SYSTEM_WINDOWS;
    case MP_HOST_SYSTEM_IOS:
      return MP_HOST_SYSTEM_IOS;
    case MP_HOST_SYSTEM_ANDROID:
      return MP_HOST_SYSTEM_ANDROID;
    default:
      ABSL_LOG(DFATAL) << "Unknown MpHostSystem int value: " << host_system;
      return MP_HOST_SYSTEM_UNKNOWN;
  }
}

}  // namespace mediapipe::tasks::c::core
