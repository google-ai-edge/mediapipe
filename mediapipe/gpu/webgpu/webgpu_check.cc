#include "mediapipe/gpu/webgpu/webgpu_check.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/em_asm.h>
#else
#include <atomic>
#endif  // __EMSCRIPTEN__

#include "mediapipe/gpu/webgpu/webgpu_check_internal.h"

namespace mediapipe {
namespace internal {
#ifndef __EMSCRIPTEN__
extern std::atomic<bool> webgpu_available;
std::atomic<bool> webgpu_available{false};
#endif  // __EMSCRIPTEN__
}  // namespace internal

bool IsWebGpuAvailable() {
#ifdef __EMSCRIPTEN__
  bool webgpu_device_available = [] {
    return EM_ASM_INT({ return !!Module['preinitializedWebGPUDevice']; });
  }();
  return webgpu_device_available;
#else
  return internal::webgpu_available.load();
#endif  // __EMSCRIPTEN__
}

namespace internal {
void SetWebGpuAvailable(bool available) {
#ifndef __EMSCRIPTEN__
  webgpu_available.store(available);
#endif  // __EMSCRIPTEN__
}
}  // namespace internal

}  // namespace mediapipe
