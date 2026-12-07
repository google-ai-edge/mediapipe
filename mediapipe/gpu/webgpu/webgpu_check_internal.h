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

#ifndef MEDIAPIPE_GPU_WEBGPU_WEBGPU_CHECK_INTERNAL_H_
#define MEDIAPIPE_GPU_WEBGPU_WEBGPU_CHECK_INTERNAL_H_

namespace mediapipe::internal {

// Updates native WebGPU availability state. Intended only for
// WebGpuDeviceRegistration; no-op under __EMSCRIPTEN__ (where
// IsWebGpuAvailable() inspects Module['preinitializedWebGPUDevice']).
// Thread-safe.
void SetWebGpuAvailable(bool available);

}  // namespace mediapipe::internal

#endif  // MEDIAPIPE_GPU_WEBGPU_WEBGPU_CHECK_INTERNAL_H_
