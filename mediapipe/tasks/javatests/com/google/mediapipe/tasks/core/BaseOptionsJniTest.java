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

package com.google.mediapipe.tasks.core;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.mediapipe.framework.MediaPipeException;
import java.nio.ByteBuffer;
import org.junit.Test;

/** Host-JVM unit tests for {@code base_options_jni}. */
public final class BaseOptionsJniTest {

  // Values from mediapipe/tasks/c/core/base_options.h.
  private static final int MP_DELEGATE_DEFAULT = 0;
  private static final int MP_DELEGATE_CPU = 1;
  private static final int MP_DELEGATE_GPU = 2;
  private static final int MP_DELEGATE_EDGETPU_NNAPI = 3;
  private static final int MP_DELEGATE_EDGETPU_DARWINN = 4;
  private static final int MP_DELEGATE_NPU = 5;

  private static final int MP_HOST_ENVIRONMENT_ANDROID = 1;
  private static final int MP_HOST_SYSTEM_ANDROID = 5;

  private static final int MP_GPU_BACKEND_DEFAULT = 0;
  private static final int MP_GPU_BACKEND_OPENGL = 1;
  private static final int MP_GPU_BACKEND_OPENCL = 2;
  private static final int MP_GPU_BACKEND_WEBGPU = 3;

  @Test
  public void createBaseOptions_populatesAllFieldsAndDestroys() {
    long handle =
        nativeCreateBaseOptions(
            /* modelFd= */ 42,
            /* modelPath= */ "models/classifier.task",
            /* modelBuffer= */ null,
            MP_DELEGATE_GPU,
            /* appId= */ "com.example.app",
            /* appVersion= */ "1.2.3",
            MP_HOST_ENVIRONMENT_ANDROID,
            MP_HOST_SYSTEM_ANDROID,
            /* npuDispatchLibraryDir= */ "/data/local/npu",
            /* cpuNumThreads= */ 4,
            /* cpuUseXnnpack= */ true,
            /* gpuCachedKernelPath= */ "/cache/kernel.bin",
            /* gpuSerializedModelDir= */ "/cache/serialized",
            /* gpuModelToken= */ "model-token-1",
            MP_GPU_BACKEND_OPENCL,
            /* litertRuntimeHandle= */ 0x12345678L,
            /* litertGpuAcceleratorHandle= */ 0x87654321L,
            /* litertRuntimeContext= */ 0x11223344L);
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeHasBaseOptions(handle)).isTrue();
      assertThat(nativeGetFileDescriptor(handle)).isEqualTo(42);
      assertThat(nativeGetModelAssetPath(handle)).isEqualTo("models/classifier.task");
      assertThat(nativeGetModelAssetBuffer(handle)).isNull();
      assertThat(nativeGetDelegate(handle)).isEqualTo(MP_DELEGATE_GPU);
      assertThat(nativeGetHostEnvironment(handle)).isEqualTo(MP_HOST_ENVIRONMENT_ANDROID);
      assertThat(nativeGetHostSystem(handle)).isEqualTo(MP_HOST_SYSTEM_ANDROID);
      assertThat(nativeGetAppId(handle)).isEqualTo("com.example.app");
      assertThat(nativeGetAppVersion(handle)).isEqualTo("1.2.3");
      assertThat(nativeGetNpuDispatchLibraryDir(handle)).isEqualTo("/data/local/npu");
      assertThat(nativeGetCpuNumThreads(handle)).isEqualTo(4);
      assertThat(nativeGetCpuUseXnnpack(handle)).isTrue();
      assertThat(nativeGetGpuCachedKernelPath(handle)).isEqualTo("/cache/kernel.bin");
      assertThat(nativeGetGpuSerializedModelDir(handle)).isEqualTo("/cache/serialized");
      assertThat(nativeGetGpuModelToken(handle)).isEqualTo("model-token-1");
      assertThat(nativeGetGpuBackend(handle)).isEqualTo(MP_GPU_BACKEND_OPENCL);
      assertThat(nativeGetLiteRtRuntimeHandle(handle)).isEqualTo(0x12345678L);
      assertThat(nativeGetLiteRtGpuAcceleratorHandle(handle)).isEqualTo(0x87654321L);
      assertThat(nativeGetLiteRtRuntimeContext(handle)).isEqualTo(0x11223344L);
      nativeConvertToCppBaseOptions(handle);
    } finally {
      nativeDestroyBaseOptions(handle);
    }
  }

  @Test
  public void createBaseOptions_nullAndEmptyOptionalStringsLeaveNullPointers() {
    long nullStringsHandle =
        nativeCreateBaseOptions(
            /* modelFd= */ -1,
            /* modelPath= */ null,
            /* modelBuffer= */ null,
            MP_DELEGATE_CPU,
            /* appId= */ null,
            /* appVersion= */ null,
            MP_HOST_ENVIRONMENT_ANDROID,
            MP_HOST_SYSTEM_ANDROID,
            /* npuDispatchLibraryDir= */ null,
            /* cpuNumThreads= */ -1,
            /* cpuUseXnnpack= */ false,
            /* gpuCachedKernelPath= */ null,
            /* gpuSerializedModelDir= */ null,
            /* gpuModelToken= */ null,
            MP_GPU_BACKEND_DEFAULT,
            /* litertRuntimeHandle= */ 0L,
            /* litertGpuAcceleratorHandle= */ 0L,
            /* litertRuntimeContext= */ 0L);
    assertThat(nullStringsHandle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetModelAssetPath(nullStringsHandle)).isNull();
      assertThat(nativeGetAppId(nullStringsHandle)).isNull();
      assertThat(nativeGetAppVersion(nullStringsHandle)).isNull();
      assertThat(nativeGetNpuDispatchLibraryDir(nullStringsHandle)).isNull();
      assertThat(nativeGetGpuCachedKernelPath(nullStringsHandle)).isNull();
      assertThat(nativeGetGpuSerializedModelDir(nullStringsHandle)).isNull();
      assertThat(nativeGetGpuModelToken(nullStringsHandle)).isNull();
    } finally {
      nativeDestroyBaseOptions(nullStringsHandle);
    }

    long emptyStringsHandle =
        nativeCreateBaseOptions(
            /* modelFd= */ -1,
            /* modelPath= */ "",
            /* modelBuffer= */ null,
            MP_DELEGATE_CPU,
            /* appId= */ "",
            /* appVersion= */ "",
            MP_HOST_ENVIRONMENT_ANDROID,
            MP_HOST_SYSTEM_ANDROID,
            /* npuDispatchLibraryDir= */ "",
            /* cpuNumThreads= */ -1,
            /* cpuUseXnnpack= */ false,
            /* gpuCachedKernelPath= */ "",
            /* gpuSerializedModelDir= */ "",
            /* gpuModelToken= */ "",
            MP_GPU_BACKEND_DEFAULT,
            /* litertRuntimeHandle= */ 0L,
            /* litertGpuAcceleratorHandle= */ 0L,
            /* litertRuntimeContext= */ 0L);
    assertThat(emptyStringsHandle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetModelAssetPath(emptyStringsHandle)).isNull();
      assertThat(nativeGetAppId(emptyStringsHandle)).isEmpty();
      assertThat(nativeGetAppVersion(emptyStringsHandle)).isEmpty();
      assertThat(nativeGetNpuDispatchLibraryDir(emptyStringsHandle)).isNull();
      assertThat(nativeGetGpuCachedKernelPath(emptyStringsHandle)).isNull();
      assertThat(nativeGetGpuSerializedModelDir(emptyStringsHandle)).isNull();
      assertThat(nativeGetGpuModelToken(emptyStringsHandle)).isNull();
    } finally {
      nativeDestroyBaseOptions(emptyStringsHandle);
    }
  }

  @Test
  public void toBaseOptionsAndDestroy_handleZeroSafely() {
    assertThat(nativeHasBaseOptions(0L)).isFalse();
    nativeDestroyBaseOptions(0L);
  }

  @Test
  public void createBaseOptions_fullDirectByteBufferExposesExactBytes() {
    byte[] expected = new byte[] {10, 20, 30, 40, 50};
    ByteBuffer buffer = ByteBuffer.allocateDirect(expected.length);
    buffer.put(expected);
    buffer.rewind();

    long handle = createBaseOptionsWithBuffer(buffer);
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetModelAssetBuffer(handle)).isEqualTo(expected);
    } finally {
      nativeDestroyBaseOptions(handle);
    }
  }

  @Test
  public void createBaseOptions_positionedAndBoundedDirectByteBufferHonorsPositionAndLimit() {
    ByteBuffer buffer = ByteBuffer.allocateDirect(16);
    for (int i = 0; i < 16; i++) {
      buffer.put((byte) i);
    }
    buffer.position(3);
    buffer.limit(10);

    long handle = createBaseOptionsWithBuffer(buffer);
    assertThat(handle).isNotEqualTo(0L);
    try {
      // Mutating position/limit after creation must not alter the captured slice bounds.
      buffer.position(0);
      buffer.limit(16);
      assertThat(nativeGetModelAssetBuffer(handle)).isEqualTo(new byte[] {3, 4, 5, 6, 7, 8, 9});
    } finally {
      nativeDestroyBaseOptions(handle);
    }
  }

  @Test
  public void createBaseOptions_slicedDirectByteBufferHonorsSlicePositionAndLimit() {
    ByteBuffer buffer = ByteBuffer.allocateDirect(16);
    for (int i = 0; i < 16; i++) {
      buffer.put((byte) i);
    }
    buffer.position(2);
    buffer.limit(14);
    ByteBuffer slice = buffer.slice();
    slice.position(3);
    slice.limit(8);

    long handle = createBaseOptionsWithBuffer(slice);
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetModelAssetBuffer(handle)).isEqualTo(new byte[] {5, 6, 7, 8, 9});
    } finally {
      nativeDestroyBaseOptions(handle);
    }
  }

  @Test
  public void createBaseOptions_directByteBufferRemainsValidAfterJavaReferenceReleased() {
    long handle = createBaseOptionsWithTemporaryDirectBuffer();
    assertThat(handle).isNotEqualTo(0L);
    try {
      System.gc();
      assertThat(nativeGetModelAssetBuffer(handle)).isEqualTo(new byte[] {1, 2, 3, 4});
    } finally {
      nativeDestroyBaseOptions(handle);
    }
  }

  @Test
  public void createBaseOptions_nonDirectByteBufferThrowsInvalidArgument() {
    MediaPipeException allocatedThrown =
        assertThrows(
            MediaPipeException.class, () -> createBaseOptionsWithBuffer(ByteBuffer.allocate(8)));
    assertThat(allocatedThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException wrappedThrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithBuffer(ByteBuffer.wrap(new byte[] {1, 2, 3})));
    assertThat(wrappedThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void createBaseOptions_emptyOrExhaustedDirectByteBufferThrowsInvalidArgument() {
    MediaPipeException zeroCapacityThrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithBuffer(ByteBuffer.allocateDirect(0)));
    assertThat(zeroCapacityThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    ByteBuffer exhaustedAtEnd = ByteBuffer.allocateDirect(8);
    exhaustedAtEnd.position(8);
    MediaPipeException atEndThrown =
        assertThrows(MediaPipeException.class, () -> createBaseOptionsWithBuffer(exhaustedAtEnd));
    assertThat(atEndThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    ByteBuffer zeroRemainingWindow = ByteBuffer.allocateDirect(8);
    zeroRemainingWindow.position(4);
    zeroRemainingWindow.limit(4);
    MediaPipeException zeroWindowThrown =
        assertThrows(
            MediaPipeException.class, () -> createBaseOptionsWithBuffer(zeroRemainingWindow));
    assertThat(zeroWindowThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void createBaseOptions_nonByteBufferObjectThrowsInvalidArgument() {
    MediaPipeException objectThrown =
        assertThrows(MediaPipeException.class, () -> createBaseOptionsWithBuffer(new Object()));
    assertThat(objectThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException intBufferThrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithBuffer(ByteBuffer.allocateDirect(16).asIntBuffer()));
    assertThat(intBufferThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void createBaseOptions_allValidDelegatesAndGpuBackendsConvertCleanly() {
    int[] delegates = {
      MP_DELEGATE_DEFAULT,
      MP_DELEGATE_CPU,
      MP_DELEGATE_GPU,
      MP_DELEGATE_EDGETPU_NNAPI,
      MP_DELEGATE_EDGETPU_DARWINN,
      MP_DELEGATE_NPU,
    };
    for (int delegate : delegates) {
      long handle = createBaseOptionsWithDelegateAndBackend(null, delegate, MP_GPU_BACKEND_DEFAULT);
      assertThat(handle).isNotEqualTo(0L);
      try {
        assertThat(nativeGetDelegate(handle)).isEqualTo(delegate);
        nativeConvertToCppBaseOptions(handle);
      } finally {
        nativeDestroyBaseOptions(handle);
      }
    }

    int[] gpuBackends = {
      MP_GPU_BACKEND_DEFAULT, MP_GPU_BACKEND_OPENGL, MP_GPU_BACKEND_OPENCL, MP_GPU_BACKEND_WEBGPU,
    };
    for (int gpuBackend : gpuBackends) {
      long handle = createBaseOptionsWithDelegateAndBackend(null, MP_DELEGATE_GPU, gpuBackend);
      assertThat(handle).isNotEqualTo(0L);
      try {
        assertThat(nativeGetGpuBackend(handle)).isEqualTo(gpuBackend);
        nativeConvertToCppBaseOptions(handle);
      } finally {
        nativeDestroyBaseOptions(handle);
      }
    }
  }

  @Test
  public void createBaseOptions_invalidDelegateThrowsInvalidArgument() {
    MediaPipeException negativeThrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithDelegateAndBackend(null, -1, MP_GPU_BACKEND_DEFAULT));
    assertThat(negativeThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException unknownThrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithDelegateAndBackend(null, 99, MP_GPU_BACKEND_DEFAULT));
    assertThat(unknownThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void createBaseOptions_invalidGpuBackendThrowsAndCleansUpBufferGlobalRef() {
    ByteBuffer buffer = ByteBuffer.allocateDirect(4);
    buffer.put(new byte[] {1, 2, 3, 4});
    buffer.rewind();

    MediaPipeException thrown =
        assertThrows(
            MediaPipeException.class,
            () -> createBaseOptionsWithDelegateAndBackend(buffer, MP_DELEGATE_GPU, 99));
    assertThat(thrown.getStatusCode()).isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void createBaseOptions_preservesPreExistingPendingException() {
    ByteBuffer buffer = ByteBuffer.allocateDirect(4);
    IllegalStateException thrown =
        assertThrows(
            IllegalStateException.class,
            () -> nativeCreateBaseOptionsWithPendingException("model.tflite", buffer, "token"));
    assertThat(thrown).hasMessageThat().isEqualTo("pre-existing exception");
  }

  @Test
  public void initializeAssetManager_returnsFalseOnHostJvmAndNullContext() {
    assertThat(nativeInitializeAssetManager(null, null)).isFalse();
    assertThat(nativeInitializeAssetManager(new Object(), "/tmp/cache")).isFalse();
  }

  @Test
  public void getLiteRtSystemRuntimeHandles_returnsZeroesOnHostJvmAndGuardsPendingException() {
    assertThat(nativeGetLiteRtSystemRuntimeHandles(null, false)).isEqualTo(new long[] {0L, 0L, 0L});
    assertThat(nativeGetLiteRtSystemRuntimeHandles(new Object(), true))
        .isEqualTo(new long[] {0L, 0L, 0L});

    IllegalStateException thrown =
        assertThrows(
            IllegalStateException.class,
            () -> nativeGetLiteRtSystemRuntimeHandlesWithPendingException(new Object(), true));
    assertThat(thrown).hasMessageThat().isEqualTo("pre-existing exception");
  }

  private static long createBaseOptionsWithTemporaryDirectBuffer() {
    ByteBuffer buffer = ByteBuffer.allocateDirect(4);
    buffer.put(new byte[] {1, 2, 3, 4});
    buffer.rewind();
    return createBaseOptionsWithBuffer(buffer);
  }

  private static long createBaseOptionsWithBuffer(Object modelBuffer) {
    return createBaseOptionsWithDelegateAndBackend(
        modelBuffer, MP_DELEGATE_CPU, MP_GPU_BACKEND_DEFAULT);
  }

  private static long createBaseOptionsWithDelegateAndBackend(
      Object modelBuffer, int delegate, int gpuBackend) {
    return nativeCreateBaseOptions(
        /* modelFd= */ -1,
        /* modelPath= */ null,
        modelBuffer,
        delegate,
        /* appId= */ null,
        /* appVersion= */ null,
        MP_HOST_ENVIRONMENT_ANDROID,
        MP_HOST_SYSTEM_ANDROID,
        /* npuDispatchLibraryDir= */ null,
        /* cpuNumThreads= */ -1,
        /* cpuUseXnnpack= */ false,
        /* gpuCachedKernelPath= */ null,
        /* gpuSerializedModelDir= */ null,
        /* gpuModelToken= */ null,
        gpuBackend,
        /* litertRuntimeHandle= */ 0L,
        /* litertGpuAcceleratorHandle= */ 0L,
        /* litertRuntimeContext= */ 0L);
  }

  private static native long nativeCreateBaseOptions(
      int modelFd,
      String modelPath,
      Object modelBuffer,
      int delegate,
      String appId,
      String appVersion,
      int hostEnvironment,
      int hostSystem,
      String npuDispatchLibraryDir,
      int cpuNumThreads,
      boolean cpuUseXnnpack,
      String gpuCachedKernelPath,
      String gpuSerializedModelDir,
      String gpuModelToken,
      int gpuBackend,
      long litertRuntimeHandle,
      long litertGpuAcceleratorHandle,
      long litertRuntimeContext);

  private static native long nativeCreateBaseOptionsWithPendingException(
      String modelPath, Object modelBuffer, String gpuModelToken);

  private static native void nativeDestroyBaseOptions(long handle);

  private static native boolean nativeHasBaseOptions(long handle);

  private static native int nativeGetFileDescriptor(long handle);

  private static native String nativeGetModelAssetPath(long handle);

  private static native byte[] nativeGetModelAssetBuffer(long handle);

  private static native int nativeGetDelegate(long handle);

  private static native int nativeGetHostEnvironment(long handle);

  private static native int nativeGetHostSystem(long handle);

  private static native String nativeGetAppId(long handle);

  private static native String nativeGetAppVersion(long handle);

  private static native String nativeGetNpuDispatchLibraryDir(long handle);

  private static native int nativeGetCpuNumThreads(long handle);

  private static native boolean nativeGetCpuUseXnnpack(long handle);

  private static native String nativeGetGpuCachedKernelPath(long handle);

  private static native String nativeGetGpuSerializedModelDir(long handle);

  private static native String nativeGetGpuModelToken(long handle);

  private static native int nativeGetGpuBackend(long handle);

  private static native long nativeGetLiteRtRuntimeHandle(long handle);

  private static native long nativeGetLiteRtGpuAcceleratorHandle(long handle);

  private static native long nativeGetLiteRtRuntimeContext(long handle);

  private static native void nativeConvertToCppBaseOptions(long handle);

  private static native boolean nativeInitializeAssetManager(Object context, String cacheDirPath);

  private static native long[] nativeGetLiteRtSystemRuntimeHandles(
      Object systemRuntimeHandle, boolean requireGpuAccelerator);

  private static native long[] nativeGetLiteRtSystemRuntimeHandlesWithPendingException(
      Object systemRuntimeHandle, boolean requireGpuAccelerator);
}
