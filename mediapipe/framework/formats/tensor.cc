// Copyright 2020 The MediaPipe Authors.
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

#include "mediapipe/framework/formats/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

#include "absl/log/absl_check.h"         // from @com_google_absl
#include "absl/log/absl_log.h"           // from @com_google_absl
#include "absl/status/status.h"          // from @com_google_absl
#include "absl/status/status_macros.h"   // from @com_google_absl
#include "absl/strings/str_cat.h"        // from @com_google_absl
#include "absl/strings/string_view.h"    // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/port.h"
#include "mediapipe/framework/port/aligned_malloc_and_free.h"  // IWYU pragma: keep
#include "mediapipe/framework/port/ret_check.h"
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
#include "mediapipe/gpu/gl_base.h"
#include "mediapipe/gpu/gl_context.h"
#include "mediapipe/gpu/gpu_buffer_format.h"
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
#include "mediapipe/framework/formats/hardware_buffer.h"
#endif  // MEDIAPIPE_TENSOR_USE_AHWB

#if MEDIAPIPE_METAL_ENABLED
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <unistd.h>

#include "mediapipe/framework/formats/tensor_mtl_buffer_view.h"
#else
#include <cstdlib>
#endif  // MEDIAPIPE_METAL_ENABLED

#if MEDIAPIPE_USE_WEBGPU
#include "mediapipe/gpu/webgpu/webgpu_utils.h"
#endif  // MEDIAPIPE_USE_WEBGPU

namespace mediapipe {

namespace {
// Extra bytes allocated after CPU / virtual-memory tensor buffers. Matches
// XNNPACK's XNN_EXTRA_BYTES, the number of bytes its kernels may read past the
// end of a tensor.
constexpr size_t kCpuBufferPaddingBytes = 16;
}  // namespace

// Zero and negative values are not checked here.
bool IsPowerOfTwo(int v) { return (v & (v - 1)) == 0; }

int BhwcBatchFromShape(const Tensor::Shape& shape) {
  if (shape.dims.empty()) {
    return 1;
  }
  return shape.dims[0];
}

int BhwcHeightFromShape(const Tensor::Shape& shape) {
  return shape.dims.size() < 4 ? 1 : shape.dims[shape.dims.size() - 3];
}

int BhwcWidthFromShape(const Tensor::Shape& shape) {
  return shape.dims.size() < 3 ? 1 : shape.dims[shape.dims.size() - 2];
}

int BhwcDepthFromShape(const Tensor::Shape& shape) {
  return shape.dims.size() < 2 ? 1 : shape.dims[shape.dims.size() - 1];
}

// TODO: Match channels count and padding for Texture2D:
// 1) support 1/2/4 channels texture for 1/2/3-4 depth.
// 2) Allocate cpu_buffer_ with padded amount of memory
// 3) pad/"unpad" the bitmap after transfer CPU <-> GPU

#if MEDIAPIPE_METAL_ENABLED
// No ODR violation here because this file compiled just once per project.
struct MtlResources {
  id<MTLCommandBuffer> command_buffer = nil;
  id<MTLDevice> device = nil;
  id<MTLBuffer> metal_buffer = nil;
};
namespace {
// MTLBuffer can use existing properly aligned and allocated CPU memory.
size_t AlignToPageSize(size_t size) {
  auto page_size = getpagesize();
  return (size + page_size - 1) / page_size * page_size;
}

size_t PaddedVirtualMemorySize(int num_bytes) {
  ABSL_CHECK_GE(num_bytes, 0) << "Tensor byte size must be non-negative.";
  const size_t size = static_cast<size_t>(num_bytes);
  const size_t page_size = static_cast<size_t>(getpagesize());
  ABSL_CHECK_LE(size, std::numeric_limits<size_t>::max() -
                          kCpuBufferPaddingBytes - (page_size - 1))
      << "Tensor padded virtual memory size overflows size_t.";
  return AlignToPageSize(size + kCpuBufferPaddingBytes);
}

void* AllocateVirtualMemory(size_t size) {
  if (size == 0) {
    return nullptr;
  }
  const size_t aligned_size = AlignToPageSize(size);
  ABSL_LOG_IF(FATAL, aligned_size < size)
      << "Tensor virtual memory size overflow.";
  // Use mmap/munmap instead of vm_allocate/vm_deallocate so ThreadSanitizer
  // on Darwin tracks virtual memory reuse across threads.
  void* data = mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ABSL_PCHECK(data != MAP_FAILED)
      << "Can't allocate virtual memory for Tensor.";
  return data;
}

void DeallocateVirtualMemory(void* pointer, size_t size) {
  if (pointer != nullptr && size > 0) {
    ABSL_PCHECK(munmap(pointer, size) == 0)
        << "Can't deallocate virtual memory for Tensor.";
  }
}
}  // namespace

void MtlBufferView::AllocateMtlBuffer(const Tensor& tensor,
                                      id<MTLDevice> device) {
  tensor.mtl_resources_->device = device;
  const size_t padded_size = PaddedVirtualMemorySize(tensor.bytes());
  if (!tensor.cpu_buffer_) {
    // It also means that the metal buffer is not allocated yet.
    tensor.cpu_buffer_ = AllocateVirtualMemory(padded_size);
  }
  if (!tensor.mtl_resources_->metal_buffer) {
    tensor.mtl_resources_->metal_buffer = [tensor.mtl_resources_->device
        newBufferWithBytesNoCopy:tensor.cpu_buffer_
                          length:padded_size
                         options:MTLResourceStorageModeShared |
                                 MTLResourceCPUCacheModeDefaultCache
                     deallocator:^(void* pointer, NSUInteger length) {
                       DeallocateVirtualMemory(pointer, length);
                     }];
  }
}

MtlBufferView MtlBufferView::GetReadView(const Tensor& tensor,
                                         id<MTLCommandBuffer> command_buffer) {
  ABSL_LOG_IF(FATAL, tensor.valid_ == Tensor::kValidNone)
      << "Tensor must be written prior to read from.";
  ABSL_LOG_IF(
      FATAL, !(tensor.valid_ & (Tensor::kValidCpu | Tensor::kValidMetalBuffer)))
      << "Tensor conversion between different GPU backing formats is not "
         "supported yet.";
  auto lock(std::make_unique<absl::MutexLock>(&tensor.view_mutex_));
  tensor.valid_ |= Tensor::kValidMetalBuffer;
  AllocateMtlBuffer(tensor, [command_buffer device]);
  return {tensor.mtl_resources_->metal_buffer, std::move(lock)};
}

MtlBufferView MtlBufferView::GetWriteView(const Tensor& tensor,
                                          id<MTLCommandBuffer> command_buffer) {
  // Don't overwrite command buffer at which the metal buffer has been written
  // so we can wait until completed.
  tensor.mtl_resources_->command_buffer = command_buffer;
  return GetWriteView(tensor, [command_buffer device]);
}

MtlBufferView MtlBufferView::GetWriteView(const Tensor& tensor,
                                          id<MTLDevice> device) {
  auto lock(std::make_unique<absl::MutexLock>(&tensor.view_mutex_));
  tensor.valid_ = Tensor::kValidMetalBuffer;
  AllocateMtlBuffer(tensor, device);
  return {tensor.mtl_resources_->metal_buffer, std::move(lock)};
}
#else
struct MtlResources {};
#endif  // MEDIAPIPE_METAL_ENABLED

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
namespace {

// int8 uses two's complement in normalized RGBA8.
bool IsByteTexture(Tensor::ElementType element_type) {
  return element_type == Tensor::ElementType::kUInt8 ||
         element_type == Tensor::ElementType::kInt8;
}

GLenum GlTexturePixelType(Tensor::ElementType element_type) {
  return IsByteTexture(element_type) ? GL_UNSIGNED_BYTE : GL_FLOAT;
}

}  // namespace

bool Tensor::NeedsHalfFloatRenderTarget() const {
  static bool has_color_buffer_float =
      gl_context_->HasGlExtension("WEBGL_color_buffer_float") ||
      gl_context_->HasGlExtension("EXT_color_buffer_float");
  if (!has_color_buffer_float) {
    static bool has_color_buffer_half_float =
        gl_context_->HasGlExtension("EXT_color_buffer_half_float");
    ABSL_LOG_IF(FATAL, !has_color_buffer_half_float)
        << "EXT_color_buffer_half_float or WEBGL_color_buffer_float "
        << "required on web to use MP tensor";
    return true;
  }
  return false;
}

Tensor::OpenGlTexture2dView Tensor::GetOpenGlTexture2dReadView() const {
  ABSL_LOG_IF(FATAL, valid_ == kValidNone)
      << "Tensor must be written prior to read from.";
  ABSL_LOG_IF(FATAL, !(valid_ & (kValidCpu | kValidOpenGlTexture2d)))
      << "Tensor conversion between different GPU backing formats is not "
         "supported yet.";
  auto lock = std::make_unique<absl::MutexLock>(&view_mutex_);
  AllocateOpenGlTexture2d();
  if (!(valid_ & kValidOpenGlTexture2d)) {
    const int padded_size =
        texture_height_ * texture_width_ * 4 * element_size();
    auto temp_buffer = std::make_unique<uint8_t[]>(padded_size);
    uint8_t* dest_buffer = temp_buffer.get();
    CpuBufferHandle<const void> cpu_buffer_handle = AcquireCpuBufferHandle();
    const uint8_t* src_buffer = cpu_buffer_handle.buffer<const uint8_t>();
    const int num_elements = BhwcWidthFromShape(shape_) *
                             BhwcHeightFromShape(shape_) *
                             BhwcBatchFromShape(shape_);
    const int actual_depth_size = BhwcDepthFromShape(shape_) * element_size();
    const int padded_depth_size =
        (BhwcDepthFromShape(shape_) + 3) / 4 * 4 * element_size();
    for (int e = 0; e < num_elements; e++) {
      std::memcpy(dest_buffer, src_buffer, actual_depth_size);
      src_buffer += actual_depth_size;
      dest_buffer += padded_depth_size;
    }
    // Transfer from CPU memory into GPU memory.
    glBindTexture(GL_TEXTURE_2D, opengl_texture2d_);
    // Set alignment for the proper value (default) to avoid address sanitizer
    // error "out of boundary reading".
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    const GLenum pixel_type = GlTexturePixelType(element_type_);
#ifdef __EMSCRIPTEN__
    // Under WebGL1, format must match in order to use glTexSubImage2D, so if we
    // have a half-float texture, then uploading from GL_FLOAT here would fail.
    // We change the texture's data type to float here to accommodate.
    // Furthermore, for a full-image replacement operation, glTexImage2D is
    // expected to be more performant than glTexSubImage2D. Note that for WebGL2
    // we cannot use glTexImage2D, because we allocate using glTexStorage2D in
    // that case, which is incompatible.
    if (gl_context_->GetGlVersion() == mediapipe::GlVersion::kGLES2) {
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, texture_width_, texture_height_,
                   0, GL_RGBA, pixel_type, temp_buffer.get());
      texture_is_half_float_ = false;
    } else
#endif  // __EMSCRIPTEN__
    {
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, texture_width_, texture_height_,
                      GL_RGBA, pixel_type, temp_buffer.get());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    valid_ |= kValidOpenGlTexture2d;
  }
  return {opengl_texture2d_, std::move(lock)};
}

Tensor::OpenGlTexture2dView Tensor::GetOpenGlTexture2dWriteView() const {
  auto lock = std::make_unique<absl::MutexLock>(&view_mutex_);
  AllocateOpenGlTexture2d();
#ifdef __EMSCRIPTEN__
  // On web, we may have to change type from float to half-float
  if (!IsByteTexture(element_type_) && !texture_is_half_float_ &&
      NeedsHalfFloatRenderTarget()) {
    glBindTexture(GL_TEXTURE_2D, opengl_texture2d_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, texture_width_, texture_height_, 0,
                 GL_RGBA, GL_HALF_FLOAT_OES, /*data=*/nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    texture_is_half_float_ = true;
  }
#endif
  valid_ = kValidOpenGlTexture2d;
  return {opengl_texture2d_, std::move(lock)};
}

Tensor::OpenGlTexture2dView::Layout
Tensor::OpenGlTexture2dView::GetLayoutDimensions(const Tensor::Shape& shape,
                                                 int* width, int* height) {
  static int max_size = 0;
  if (max_size == 0) {
    int max_texture_size;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
    int max_renderbuffer_size;
    glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &max_renderbuffer_size);
    int max_viewport_dims[2];
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, max_viewport_dims);
    max_size = std::min(std::min(max_texture_size, max_renderbuffer_size),
                        std::min(max_viewport_dims[0], max_viewport_dims[1]));
  }
  const int num_slices = (BhwcDepthFromShape(shape) + 3) / 4;
  const int num_elements = BhwcBatchFromShape(shape) *
                           BhwcHeightFromShape(shape) *
                           BhwcWidthFromShape(shape);
  const int num_pixels = num_slices * num_elements;
  int w = BhwcWidthFromShape(shape) * num_slices;
  if (w <= max_size) {
    int h = (num_pixels + w - 1) / w;
    if (h <= max_size) {
      *width = w;
      *height = h;
      return Tensor::OpenGlTexture2dView::Layout::kAligned;
    }
  }
  // The best performance of a compute shader can be achieved with textures'
  // width multiple of 256. Making minimum fixed width of 256 waste memory for
  // small tensors. The optimal balance memory-vs-performance is power of 2.
  // The texture width and height are chosen to be closer to square.
  float power = std::log2(std::sqrt(static_cast<float>(num_pixels)));
  w = 1 << static_cast<int>(power);
  int h = (num_pixels + w - 1) / w;
  ABSL_LOG_IF(FATAL, w > max_size || h > max_size)
      << "The tensor can't fit into OpenGL Texture2D View.";
  *width = w;
  *height = h;
  return Tensor::OpenGlTexture2dView::Layout::kLinearized;
}

void Tensor::AllocateOpenGlTexture2d() const {
  if (opengl_texture2d_ == GL_INVALID_INDEX) {
    gl_context_ = mediapipe::GlContext::GetCurrent();
    ABSL_LOG_IF(FATAL, !gl_context_) << "GlContext is not bound to the thread.";
    glGenTextures(1, &opengl_texture2d_);
    glBindTexture(GL_TEXTURE_2D, opengl_texture2d_);
    // Texture2D represents a buffer with computable data so should be fetched
    // but not sampled - can affect performance. Also on GLES2.0 sampling is not
    // supported from floating point textures.
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    OpenGlTexture2dView::GetLayoutDimensions(shape_, &texture_width_,
                                             &texture_height_);
    const bool byte_texture = IsByteTexture(element_type_);
    if (gl_context_->GetGlVersion() != mediapipe::GlVersion::kGLES2) {
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
      glTexStorage2D(GL_TEXTURE_2D, 1, byte_texture ? GL_RGBA8 : GL_RGBA32F,
                     texture_width_, texture_height_);
    } else {
      // GLES2.0 supports only clamp addressing mode for NPOT textures.
      // If any of dimensions is NPOT then both addressing modes are clamp.
      if (!IsPowerOfTwo(texture_width_) || !IsPowerOfTwo(texture_height_)) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      }
      GLenum type = GL_UNSIGNED_BYTE;
      if (!byte_texture) {
        // We assume all contexts will have the same extensions, so we only
        // check once for OES_texture_float extension, to save time.
        static bool has_oes_extension =
            gl_context_->HasGlExtension("OES_texture_float");
        ABSL_LOG_IF(FATAL, !has_oes_extension)
            << "OES_texture_float extension required in order to use MP tensor "
            << "with GLES 2.0";
        // Allocate the image data; note that it's no longer RGBA32F, so will
        // be lower precision.
        type = GL_FLOAT;
        // On web, we might need to change type to half-float (e.g. for iOS-
        // Safari) in order to have a valid framebuffer. See b/194442743 for
        // more details.
#ifdef __EMSCRIPTEN__
        if (NeedsHalfFloatRenderTarget()) {
          type = GL_HALF_FLOAT_OES;
          texture_is_half_float_ = true;
        }
#endif  // __EMSCRIPTEN
      }
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, texture_width_, texture_height_,
                   0, GL_RGBA, type, /*data=*/nullptr);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    glGenFramebuffers(1, &frame_buffer_);
  }
}
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
Tensor::OpenGlBufferView Tensor::GetOpenGlBufferReadView() const {
  ABSL_LOG_IF(FATAL, valid_ == kValidNone)
      << "Tensor must be written prior to read from.";
  ABSL_LOG_IF(FATAL, !(valid_ & (kValidCpu |
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
                                 kValidAHardwareBuffer |
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
                                 kValidOpenGlBuffer)))
      << "Tensor conversion between different GPU backing formats is not "
         "supported yet.";
  auto lock(std::make_unique<absl::MutexLock>(&view_mutex_));
  AllocateOpenGlBuffer();
  if (!(valid_ & kValidOpenGlBuffer)) {
    // If the call succeeds then AHWB -> SSBO are synchronized so any usage of
    // the SSBO is correct after this call.
    if (!InsertAhwbToSsboFence()) {
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, opengl_buffer_);
      void* ptr =
          glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, bytes(),
                           GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_WRITE_BIT);
      ABSL_CHECK(ptr) << "glMapBufferRange failed: " << glGetError();
      CpuBufferHandle<const void> cpu_buffer_handle = AcquireCpuBufferHandle();
      std::memcpy(ptr, cpu_buffer_handle.buffer<const void>(), bytes());
      glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

      if (prefer_ahwb_) {
        // Next time Tensor is written, AHWB will be used.
        MarkAhwbUsage();
      }
    }
    valid_ |= kValidOpenGlBuffer;
  }

  return {/*is_write_view=*/false, opengl_buffer_, std::move(lock),
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
          // ssbo_read_ is passed to be populated on OpenGlBufferView
          // destruction in order to perform delayed resources releasing (see
          // tensor_ahwb.cc/DelayedReleaser) only when AHWB is in use.
          //
          // Not passing for the case when AHWB is not in use to avoid creation
          // of unnecessary sync object and memory leak.
          ready_as_ahwb() ? &ssbo_read_ : nullptr,
#else
          nullptr,
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
          gl_context_.get(), &gl_write_read_sync_};
}

Tensor::OpenGlBufferView Tensor::GetOpenGlBufferWriteView(
    uint64_t source_location_hash) const {
  auto lock(std::make_unique<absl::MutexLock>(&view_mutex_));
  TrackAhwbUsage(source_location_hash);
  if ((valid_ & kValidOpenGlBuffer) && gl_context_ != nullptr &&
      !gl_context_->IsCurrent() && GlContext::IsAnyContextCurrent()) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Tensor::GetOpenGlBufferWriteView is not executed on the same GL "
           "context where GL buffer was created. Note that Tensor has "
           "limited synchronization support when sharing OpenGl objects "
           "between multiple OpenGL contexts.";
  }
  AllocateOpenGlBuffer();
  if (valid_ != 0) {
    ABSL_LOG_FIRST_N(ERROR, 1)
        << "Tensors are designed for single writes. Multiple writes to a "
           "Tensor instance are not supported and may lead to undefined "
           "behavior due to lack of synchronization.";
  }
  valid_ = kValidOpenGlBuffer;
  absl::AnyInvocable<void()> on_write_completed = nullptr;
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
  // When the OpenGL buffer (`opengl_buffer_`) is backed by an external Android
  // AHardwareBuffer (`ready_as_ahwb()` == true) mapped via
  // glBufferStorageExternalEXT, compute shader writes on native mobile GPU
  // drivers (e.g., Qualcomm Adreno) reside in GPU caches (GMEM/L2). Create a
  // native EGL fence (`EGL_SYNC_NATIVE_FENCE_ANDROID`) as soon as the write
  // view closes so these writes are flushed to external system memory before
  // subsequent CPU, GPU, or AHWB reads, without capturing commands queued by
  // later frames on a shared GL context.
  if (ready_as_ahwb()) {
    on_write_completed = [this]() { CreateEglSyncAndFd(); };
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
  return {
      /*is_write_view=*/true, opengl_buffer_,
      std::move(lock),
      /*ssbo_read=*/nullptr,  gl_context_.get(),
      &gl_write_read_sync_,   std::move(on_write_completed)};
}

void Tensor::AllocateOpenGlBuffer() const {
  if (opengl_buffer_ == GL_INVALID_INDEX) {
    if (gl_context_ == nullptr) {
      gl_context_ = mediapipe::GlContext::GetCurrent();
    }
    ABSL_LOG_IF(FATAL, !gl_context_) << "GlContext is not bound to the thread.";
    if (!use_ahwb_ || !AllocateAhwbMapToSsbo()) {
      glGenBuffers(1, &opengl_buffer_);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, opengl_buffer_);
      glBufferData(GL_SHADER_STORAGE_BUFFER, bytes(), NULL, GL_STREAM_COPY);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }
  }
}
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31

Tensor& Tensor::operator=(Tensor&& src) {
  if (this != &src) {
    ABSL_CHECK_OK(Invalidate());
    Move(&src);
  }
  return *this;
}

Tensor::Tensor(Tensor&& src) { Move(&src); }
Tensor::~Tensor() { ABSL_CHECK_OK(Invalidate()); }

void Tensor::Move(Tensor* src) {
  valid_ = src->valid_;
  src->valid_ = kValidNone;
  shape_ = src->shape();
  quantization_parameters_ = src->quantization_parameters();
  memory_alignment_ = src->memory_alignment_;
  element_type_ = src->element_type();
  src->element_type_ = ElementType::kNone;  // Mark as invalidated.
  cpu_buffer_ = std::exchange(src->cpu_buffer_, nullptr);
  ahwb_tracking_key_ = src->ahwb_tracking_key_;
  mtl_resources_ = std::move(src->mtl_resources_);
  MoveAhwbStuff(src);

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  gl_context_ = std::move(src->gl_context_);
  frame_buffer_ = src->frame_buffer_;
  src->frame_buffer_ = GL_INVALID_INDEX;
  opengl_texture2d_ = src->opengl_texture2d_;
  src->opengl_texture2d_ = GL_INVALID_INDEX;
  texture_width_ = src->texture_width_;
  texture_height_ = src->texture_height_;
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  opengl_buffer_ = src->opengl_buffer_;
  src->opengl_buffer_ = GL_INVALID_INDEX;
  gl_write_read_sync_ = std::move(src->gl_write_read_sync_);
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30

#if MEDIAPIPE_USE_WEBGPU
  webgpu_texture2d_ = std::move(src->webgpu_texture2d_);
  webgpu_device_ = std::move(src->webgpu_device_);
  webgpu_instance_ = std::move(src->webgpu_instance_);
#endif  // MEDIAPIPE_USE_WEBGPU
}

Tensor::Tensor(ElementType element_type, const Shape& shape,
               MemoryManager* memory_manager, int memory_alignment)
    : element_type_(element_type),
      shape_(shape),
      memory_alignment_(memory_alignment),
      mtl_resources_(std::make_unique<MtlResources>()) {
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
  if (memory_manager) {
    hardware_buffer_pool_ = memory_manager->GetAndroidHardwareBufferPool();
    prefer_ahwb_ = memory_manager->PreferAhwb();
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
}
Tensor::Tensor(ElementType element_type, const Shape& shape,
               const QuantizationParameters& quantization_parameters,
               MemoryManager* memory_manager, int memory_alignment)
    : element_type_(element_type),
      shape_(shape),
      quantization_parameters_(quantization_parameters),
      memory_alignment_(memory_alignment),
      mtl_resources_(std::make_unique<MtlResources>()) {
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
  if (memory_manager) {
    hardware_buffer_pool_ = memory_manager->GetAndroidHardwareBufferPool();
    prefer_ahwb_ = memory_manager->PreferAhwb();
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
}

#if MEDIAPIPE_METAL_ENABLED
absl::Status Tensor::Invalidate() {
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  GLuint cleanup_gl_tex = GL_INVALID_INDEX;
  GLuint cleanup_gl_fb = GL_INVALID_INDEX;
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  {
    absl::MutexLock lock(&view_mutex_);
    // If memory is allocated and not owned by the metal buffer.
    // TODO: Re-design cpu buffer memory management.
    if (cpu_buffer_ && !mtl_resources_->metal_buffer) {
      DeallocateVirtualMemory(cpu_buffer_, PaddedVirtualMemorySize(bytes()));
    }
    cpu_buffer_ = nullptr;
    // This becomes NULL if the tensor is moved.
    if (mtl_resources_) {
      mtl_resources_->metal_buffer = nil;
      mtl_resources_->command_buffer = nil;
      mtl_resources_->device = nil;
    }
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
    // Don't need to wait for the resource to be deleted because if will be
    // released on last reference deletion inside the OpenGL driver.
    std::swap(cleanup_gl_tex, opengl_texture2d_);
    std::swap(cleanup_gl_fb, frame_buffer_);
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  }
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  // Do not hold the view mutex while invoking GlContext::RunWithoutWaiting,
  // since that method may acquire the context's own lock.
  if (cleanup_gl_tex != GL_INVALID_INDEX || cleanup_gl_fb != GL_INVALID_INDEX) {
    gl_context_->RunWithoutWaiting([cleanup_gl_tex, cleanup_gl_fb]() {
      glDeleteTextures(1, &cleanup_gl_tex);
      glDeleteFramebuffers(1, &cleanup_gl_fb);
    });
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  return absl::OkStatus();
}

#else

absl::Status Tensor::Invalidate() {
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  GLuint cleanup_gl_tex = GL_INVALID_INDEX;
  GLuint cleanup_gl_fb = GL_INVALID_INDEX;
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  GLuint cleanup_gl_buf = GL_INVALID_INDEX;
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  {
    absl::MutexLock lock(view_mutex_);
    ABSL_RETURN_IF_ERROR(ReleaseAhwbStuff());

    // Don't need to wait for the resource to be deleted because if will be
    // released on last reference deletion inside the OpenGL driver.
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
    std::swap(cleanup_gl_tex, opengl_texture2d_);
    std::swap(cleanup_gl_fb, frame_buffer_);
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    std::swap(cleanup_gl_buf, opengl_buffer_);
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  }
  // Do not hold the view mutex while invoking GlContext::RunWithoutWaiting,
  // since that method may acquire the context's own lock.
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  if (cleanup_gl_tex != GL_INVALID_INDEX || cleanup_gl_fb != GL_INVALID_INDEX ||
      cleanup_gl_buf != GL_INVALID_INDEX) {
    gl_context_->RunWithoutWaiting(
        [cleanup_gl_tex, cleanup_gl_fb, cleanup_gl_buf]() {
          glDeleteTextures(1, &cleanup_gl_tex);
          glDeleteFramebuffers(1, &cleanup_gl_fb);
          glDeleteBuffers(1, &cleanup_gl_buf);
        });
  }
#elif MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
  if (cleanup_gl_tex != GL_INVALID_INDEX || cleanup_gl_fb != GL_INVALID_INDEX) {
    gl_context_->RunWithoutWaiting([cleanup_gl_tex, cleanup_gl_fb]() {
      glDeleteTextures(1, &cleanup_gl_tex);
      glDeleteFramebuffers(1, &cleanup_gl_fb);
    });
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31

#if MEDIAPIPE_USE_WEBGPU
  if (webgpu_texture2d_) webgpu_texture2d_.Destroy();
#endif  // MEDIAPIPE_USE_WEBGPU
  FreeCpuBuffer();
  return absl::OkStatus();
}
#endif  // MEDIAPIPE_METAL_ENABLED

absl::Status Tensor::ReadBackGpuToCpu() const {
  // GPU-to-CPU synchronization and read-back.
#if MEDIAPIPE_METAL_ENABLED
  if (valid_ & kValidMetalBuffer) {
    ABSL_LOG_IF(FATAL, !mtl_resources_->command_buffer)
        << "Metal -> CPU synchronization "
           "requires MTLCommandBuffer to be set.";
    if (mtl_resources_->command_buffer) {
      [mtl_resources_->command_buffer waitUntilCompleted];
    }
    return absl::OkStatus();
  }
#endif  // MEDIAPIPE_METAL_ENABLED

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  // TODO: we cannot just grab the GL context's lock while holding
  // the view mutex here.
  if (valid_ & kValidOpenGlBuffer) {
    gl_context_->Run([this]() {
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, opengl_buffer_);
      const void* ptr = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, bytes(),
                                         GL_MAP_READ_BIT);
      std::memcpy(cpu_buffer_, ptr, bytes());
      glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    });

    if (prefer_ahwb_) {
      // Next time Tensor is written, AHWB will be used.
      MarkAhwbUsage();
    }
    return absl::OkStatus();
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  // Transfer data from texture if not transferred from SSBO/MTLBuffer
  // yet.
  if (valid_ & kValidOpenGlTexture2d) {
    gl_context_->Run([this]() {
      const int padded_size =
          texture_height_ * texture_width_ * 4 * element_size();
      auto temp_buffer = std::make_unique<uint8_t[]>(padded_size);
      uint8_t* buffer = temp_buffer.get();

      glBindFramebuffer(GL_FRAMEBUFFER, frame_buffer_);
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, opengl_texture2d_, 0);
      glPixelStorei(GL_PACK_ALIGNMENT, 4);
      glReadPixels(0, 0, texture_width_, texture_height_, GL_RGBA,
                   GlTexturePixelType(element_type_), buffer);
      uint8_t* dest_buffer = reinterpret_cast<uint8_t*>(cpu_buffer_);
      const int actual_depth_size = BhwcDepthFromShape(shape_) * element_size();
      const int num_slices = (BhwcDepthFromShape(shape_) + 3) / 4;
      const int padded_depth_size = num_slices * 4 * element_size();
      const int num_elements = BhwcWidthFromShape(shape_) *
                               BhwcHeightFromShape(shape_) *
                               BhwcBatchFromShape(shape_);
      for (int e = 0; e < num_elements; e++) {
        std::memcpy(dest_buffer, buffer, actual_depth_size);
        dest_buffer += actual_depth_size;
        buffer += padded_depth_size;
      }
    });
    return absl::OkStatus();
  }
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_30
#if MEDIAPIPE_USE_WEBGPU
  if (valid_ & kValidWebGpuTexture2d) {
    const int width = BhwcWidthFromShape(shape_);
    const int height = BhwcHeightFromShape(shape_);
    const int depth = BhwcDepthFromShape(shape_);
    // CPU data layout may not match texture data layout.
    ABSL_ASSIGN_OR_RETURN(
        const int padded_depth,
        WebGpuTextureFormatDepth(webgpu_texture2d_.GetFormat()));

    // imageCopyBuffer.bytesPerRow must be a multiple of 256
    int bytes_per_row =
        (width * padded_depth * element_size() + 255) / 256 * 256;
    const wgpu::Queue& queue = webgpu_device_.GetQueue();

    const int buffer_size = height * bytes_per_row;
    std::vector<uint8_t> buffer_data(buffer_size);

    RET_CHECK_OK(GetTexture2dData(webgpu_instance_, webgpu_device_, queue,
                                  webgpu_texture2d_, width, height,
                                  bytes_per_row, buffer_data.data()));

    uint8_t* src_buffer = buffer_data.data();
    uint8_t* dst_buffer = reinterpret_cast<uint8_t*>(cpu_buffer_);
    const int actual_depth_size = depth * element_size();
    const int padded_depth_size = padded_depth * element_size();
    for (int r = 0; r < height; r++) {
      uint8_t const* row = src_buffer;

      for (int e = 0; e < width; e++) {
        for (int i = 0; i < actual_depth_size; i++) {
          dst_buffer[i] = row[i];
        }
        dst_buffer += actual_depth_size;
        row += padded_depth_size;
      }
      src_buffer += bytes_per_row;
    }

    return absl::OkStatus();
  }
#endif  // MEDIAPIPE_USE_WEBGPU

  return absl::FailedPreconditionError(absl::StrCat(
      "Failed to read back data from GPU to CPU. Valid formats: ", valid_));
}

Tensor::CpuBufferHandle<const void> Tensor::AcquireCpuBufferHandle() const {
  ABSL_LOG_IF(FATAL, valid_ == kValidNone)
      << "Tensor must be written prior to read from.";
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
  if (__builtin_available(android 26, *)) {
    void* ptr = MapAhwbToCpuRead();
    if (ptr) {
      valid_ |= kValidCpu;
      return CpuBufferHandle<const void>(ptr, [ahwb = ahwb_.get()] {
        ABSL_CHECK_OK(ahwb->Unlock()) << "Unlock failed.";
      });
    }
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB

  ABSL_CHECK_OK(AllocateCpuBuffer()) << "AllocateCpuBuffer failed.";
  if (!(valid_ & kValidCpu)) {
    ABSL_CHECK_OK(ReadBackGpuToCpu()) << "ReadBackGpuToCpu failed.";
    valid_ |= kValidCpu;
  }
  return CpuBufferHandle<const void>(cpu_buffer_, nullptr);
}

Tensor::CpuReadView Tensor::GetCpuReadView() const {
  auto lock = std::make_unique<absl::MutexLock>(&view_mutex_);
  view_mutex_.AssertHeld();
  return AcquireCpuBufferHandle().ToCpuView(std::move(lock));
}

Tensor::CpuWriteView Tensor::GetCpuWriteView(
    uint64_t source_location_hash) const {
  auto lock = std::make_unique<absl::MutexLock>(&view_mutex_);
  TrackAhwbUsage(source_location_hash);
  ABSL_CHECK_OK(AllocateCpuBuffer()) << "AllocateCpuBuffer failed.";
  if (valid_ != 0) {
    ABSL_LOG_FIRST_N(ERROR, 1)
        << "Tensors are designed for single writes. Multiple writes to a "
           "Tensor instance are not supported and may lead to undefined "
           "behavior due to lack of synchronization.";
  }
  valid_ = kValidCpu;
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
  if (__builtin_available(android 26, *)) {
    void* ptr = MapAhwbToCpuWrite();
    if (ptr) {
      return {ptr, std::move(lock),
              [ahwb = ahwb_.get(),
               write_complete_fence_fd = &write_complete_fence_fd_] {
                auto fence_fd_status = ahwb->UnlockAsync();
                ABSL_CHECK_OK(fence_fd_status) << "Unlock failed.";
                if (write_complete_fence_fd->IsValid()) {
                  ABSL_LOG(DFATAL) << "Write complete fence FD is already set.";
                }
                *write_complete_fence_fd = UniqueFd(fence_fd_status.value());
              }};
    }
  }
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
  return {cpu_buffer_, std::move(lock)};
}

absl::Status Tensor::AllocateCpuBuffer() const {
  if (!cpu_buffer_) {
#ifdef MEDIAPIPE_TENSOR_USE_AHWB
    if (use_ahwb_ && AllocateAHardwareBuffer().ok()) return absl::OkStatus();
#endif  // MEDIAPIPE_TENSOR_USE_AHWB
#if MEDIAPIPE_METAL_ENABLED
    // AllocateVirtualMemory allocates zero-filled virtual memory aligned to
    // the page size, padded by kCpuBufferPaddingBytes so page-multiple tensors
    // still have trailing bytes for XNNPACK vectorized reads.
    cpu_buffer_ = AllocateVirtualMemory(PaddedVirtualMemorySize(bytes()));
#else
    // The buffer may be handed to an inference runtime without a copy. XNNPACK
    // kernels may read up to kCpuBufferPaddingBytes past the end of a tensor,
    // so over-allocate and zero the padding. bytes() is unchanged.
    const int num_bytes = bytes();
    RET_CHECK_GE(num_bytes, 0) << "Tensor byte size must be non-negative.";
    const size_t data_bytes = static_cast<size_t>(num_bytes);
    const size_t padded_bytes = data_bytes + kCpuBufferPaddingBytes;
    if (memory_alignment_ > 0) {
      // TODO b/339271330 - Investigate how aligned memory performs in
      // MP WebAssembly targets.
      // TfLite custom allocation requires at least memory_alignment_ bytes.
      cpu_buffer_ = aligned_malloc(
          std::max(static_cast<size_t>(memory_alignment_), padded_bytes),
          memory_alignment_);
    } else {
      cpu_buffer_ = malloc(padded_bytes);
    }
    RET_CHECK(cpu_buffer_) << "Failed to allocate CPU buffer.";
    std::memset(static_cast<uint8_t*>(cpu_buffer_) + data_bytes, 0,
                kCpuBufferPaddingBytes);
#endif  // MEDIAPIPE_METAL_ENABLED
  }
  return absl::OkStatus();
}

void Tensor::FreeCpuBuffer() const {
  if (cpu_buffer_ == nullptr) {
    return;
  }
#if MEDIAPIPE_METAL_ENABLED
  free(cpu_buffer_);
#else
  if (memory_alignment_ > 0) {
    aligned_free(cpu_buffer_);
  } else {
    free(cpu_buffer_);
  }
#endif  // MEDIAPIPE_METAL_ENABLED
  cpu_buffer_ = nullptr;
}

absl::string_view Tensor::ElementTypeName(Tensor::ElementType element_type) {
  switch (element_type) {
    case Tensor::ElementType::kNone:
      return "None";
    case Tensor::ElementType::kFloat16:
      return "Float16";
    case Tensor::ElementType::kFloat32:
      return "Float32";
    case Tensor::ElementType::kUInt8:
      return "UInt8";
    case Tensor::ElementType::kInt8:
      return "Int8";
    case Tensor::ElementType::kInt32:
      return "Int32";
    case Tensor::ElementType::kInt64:
      return "Int64";
    case Tensor::ElementType::kChar:
      return "Char";
    case Tensor::ElementType::kBool:
      return "Bool";
    default:
      return "Unknown";
  }
}

}  // namespace mediapipe
