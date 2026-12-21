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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.mediapipe.framework.MediaPipeException;
import java.util.AbstractList;
import java.util.AbstractMap;
import java.util.AbstractSet;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Host-JVM unit tests for {@code jni_util} and {@code jni_utils}. */
@RunWith(JUnit4.class)
public final class JniUtilsTest {

  private static final int MP_OK = 0;
  private static final int MP_INVALID_ARGUMENT = 3;
  private static final int MP_INTERNAL = 13;

  @Test
  public void jStringToStdString_handlesNullEmptyAndText() {
    assertThat(nativeJStringToStdString(null)).isEmpty();
    assertThat(nativeJStringToStdString("")).isEmpty();
    assertThat(nativeJStringToStdString("mediapipe")).isEqualTo("mediapipe");
  }

  @Test
  public void javaListToStdStringVector_handlesNullEmptyValuesAndNullElements() {
    assertThat(nativeJavaListToStdStringVector(null)).isEmpty();
    assertThat(nativeJavaListToStdStringVector(Collections.emptyList())).isEmpty();
    assertThat(nativeJavaListToStdStringVector(Arrays.asList("a", null, "b")))
        .asList()
        .containsExactly("a", "", "b")
        .inOrder();
  }

  @Test
  public void javaListToStdStringVector_propagatesExceptionFromListGet() {
    List<String> throwingList =
        new AbstractList<String>() {
          @Override
          public String get(int index) {
            throw new IllegalStateException("boom");
          }

          @Override
          public int size() {
            return 1;
          }
        };
    IllegalStateException e =
        assertThrows(
            IllegalStateException.class, () -> nativeJavaListToStdStringVector(throwingList));
    assertThat(e).hasMessageThat().isEqualTo("boom");
  }

  @Test
  public void javaListToStdStringVector_rejectsNonListAndNonStringElements() {
    assertThrows(
        ClassCastException.class, () -> nativeJavaListToStdStringVector("not a list"));
    assertThrows(
        ClassCastException.class,
        () -> nativeJavaListToStdStringVector(Arrays.<Object>asList("a", 42)));
  }

  @Test
  public void javaListToStdStringVector_handlesHugeVirtualListSizeWithoutOom() {
    List<String> hugeThrowingList =
        new AbstractList<String>() {
          @Override
          public String get(int index) {
            throw new IllegalStateException("virtual list boom");
          }

          @Override
          public int size() {
            return Integer.MAX_VALUE;
          }
        };
    IllegalStateException e =
        assertThrows(
            IllegalStateException.class,
            () -> nativeJavaListToStdStringVector(hugeThrowingList));
    assertThat(e).hasMessageThat().isEqualTo("virtual list boom");
  }

  @Test
  public void jMapToAbslStringMap_handlesNullEmptyAndEntries() {
    assertThat(nativeJMapToAbslStringMap(null)).isEmpty();
    assertThat(nativeJMapToAbslStringMap(Collections.emptyMap())).isEmpty();

    Map<String, String> input = new HashMap<>();
    input.put("k1", "v1");
    input.put("k2", null);
    String[] flat = nativeJMapToAbslStringMap(input);
    Map<String, String> roundTripped = new HashMap<>();
    for (int i = 0; i < flat.length; i += 2) {
      roundTripped.put(flat[i], flat[i + 1]);
    }
    assertThat(roundTripped).containsExactly("k1", "v1", "k2", "");
  }

  @Test
  public void jMapToAbslStringMap_propagatesExceptionFromEntrySet() {
    Map<String, String> throwingMap =
        new AbstractMap<String, String>() {
          @Override
          public Set<Entry<String, String>> entrySet() {
            throw new IllegalStateException("map boom");
          }
        };
    IllegalStateException e =
        assertThrows(IllegalStateException.class, () -> nativeJMapToAbslStringMap(throwingMap));
    assertThat(e).hasMessageThat().isEqualTo("map boom");
  }

  @Test
  public void jMapToAbslStringMap_rejectsNonMapNonEntryAndNonStringKeysOrValues() {
    assertThrows(ClassCastException.class, () -> nativeJMapToAbslStringMap("not a map"));

    Map<Object, Object> nonStringKey = new HashMap<>();
    nonStringKey.put(123, "v");
    assertThrows(ClassCastException.class, () -> nativeJMapToAbslStringMap(nonStringKey));

    Map<Object, Object> nonStringValue = new HashMap<>();
    nonStringValue.put("k", 456);
    assertThrows(ClassCastException.class, () -> nativeJMapToAbslStringMap(nonStringValue));

    // Intentionally raw Map/Set/Iterator to exercise JNI runtime type checks against non-Map.Entry
    // elements.
    @SuppressWarnings("rawtypes")
    Map badEntryMap =
        new AbstractMap() {
          @Override
          public Set entrySet() {
            return new AbstractSet() {
              @Override
              public Iterator iterator() {
                return Collections.<Object>singletonList("not a Map.Entry").iterator();
              }

              @Override
              public int size() {
                return 1;
              }
            };
          }
        };
    assertThrows(ClassCastException.class, () -> nativeJMapToAbslStringMap(badEntryMap));
  }

  @Test
  public void newJavaString_handlesStandardUtf8SupplementaryAndInvalidBytes() {
    assertThat(nativeNewJavaStringFromBytes(new byte[0])).isEmpty();
    assertThat(nativeNewJavaStringFromBytes("ascii".getBytes(UTF_8))).isEqualTo("ascii");
    assertThat(nativeNewJavaStringFromBytes("a\0b".getBytes(UTF_8))).isEqualTo("a\0b");
    assertThat(nativeNewJavaStringFromBytes("café".getBytes(UTF_8))).isEqualTo("café");
    assertThat(nativeNewJavaStringFromBytes("日本語".getBytes(UTF_8))).isEqualTo("日本語");
    // 4-byte UTF-8 sequences (emoji + CJK Extension B) become UTF-16 surrogate pairs.
    String supplementary = "😀𠀋";
    assertThat(nativeNewJavaStringFromBytes(supplementary.getBytes(UTF_8)))
        .isEqualTo(supplementary);

    // Invalid UTF-8 sequences are decoded identically to new String(bytes, UTF_8)
    // (replacing invalid bytes with U+FFFD rather than aborting JNI).
    byte[][] invalidInputs = {
      new byte[] {(byte) 0xC0, (byte) 0x80}, // overlong NUL
      new byte[] {(byte) 0xE2, (byte) 0x82}, // truncated 3-byte sequence
      new byte[] {(byte) 0x80}, // stray continuation byte
      new byte[] {(byte) 0xED, (byte) 0xA0, (byte) 0x80}, // encoded UTF-16 surrogate
      new byte[] {(byte) 0xF4, (byte) 0x90, (byte) 0x80, (byte) 0x80}, // > U+10FFFF
    };
    for (byte[] bytes : invalidInputs) {
      String decoded = nativeNewJavaStringFromBytes(bytes);
      assertThat(decoded).isEqualTo(new String(bytes, UTF_8));
      assertThat(decoded).contains("\uFFFD");
    }
  }

  @Test
  public void newJavaPrimitiveArrays_roundTripEmptyAndPopulated() {
    assertThat(nativeNewJavaBooleanArray(new boolean[0])).isEmpty();
    assertThat(nativeNewJavaBooleanArray(new boolean[] {true, false, true}))
        .asList()
        .containsExactly(true, false, true)
        .inOrder();

    assertThat(nativeNewJavaByteArray(new byte[0])).isEmpty();
    assertThat(nativeNewJavaByteArray(new byte[] {-128, 0, 127}))
        .isEqualTo(new byte[] {-128, 0, 127});

    assertThat(nativeNewJavaIntArray(new int[0])).isEmpty();
    assertThat(nativeNewJavaIntArray(new int[] {-1, 0, 42}))
        .asList()
        .containsExactly(-1, 0, 42)
        .inOrder();

    assertThat(nativeNewJavaFloatArray(new float[0])).isEmpty();
    assertThat(nativeNewJavaFloatArray(new float[] {-1.5f, 0.0f, 3.25f}))
        .usingExactEquality()
        .containsExactly(-1.5f, 0.0f, 3.25f)
        .inOrder();
  }

  @Test
  public void newJavaStringArray_preservesNullsAndDecodesStandardUtf8() {
    assertThat(nativeNewEmptyJavaStringArray()).isEmpty();
    assertThat(nativeNewJavaStringArrayWithNullsAndUtf8())
        .asList()
        .containsExactly("hello", null, "café", "😀", "\uFFFD\uFFFD")
        .inOrder();
  }

  @Test
  public void throwIfError_handlesOkAndErrorStatuses() {
    assertThat(nativeThrowIfError(MP_OK, null)).isFalse();
    assertThat(nativeThrowIfError(MP_OK, "unused error message")).isFalse();

    MediaPipeException withMsg =
        assertThrows(
            MediaPipeException.class,
            () -> nativeThrowIfError(MP_INVALID_ARGUMENT, "bad input"));
    assertThat(withMsg.getStatusCode()).isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
    assertThat(withMsg).hasMessageThat().contains("bad input");

    MediaPipeException withoutMsg =
        assertThrows(
            MediaPipeException.class, () -> nativeThrowIfError(MP_INTERNAL, null));
    assertThat(withoutMsg.getStatusCode()).isEqualTo(MediaPipeException.StatusCode.INTERNAL);
    assertThat(withoutMsg).hasMessageThat().contains("MediaPipe C API error");
  }

  @Test
  public void resultCallback_initRejectsNullAndInvalidObjects() {
    MediaPipeException nullException =
        assertThrows(MediaPipeException.class, () -> nativeCreateResultCallback(null));
    assertThat(nullException.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    Object invalidCallback = new Object();
    assertThrows(NoSuchMethodError.class, () -> nativeCreateResultCallback(invalidCallback));
  }

  @Test
  public void resultCallback_invokesResultAndErrorOnCallingAndBackgroundThreads() {
    AtomicLong gotResult = new AtomicLong();
    AtomicLong gotImage = new AtomicLong();
    AtomicLong gotTimestamp = new AtomicLong();
    AtomicInteger gotStatus = new AtomicInteger();
    AtomicReference<String> gotErrorMsg = new AtomicReference<>();

    NativeResultCallback callback =
        new NativeResultCallback() {
          @Override
          public void onResult(long nativeResult, long nativeImage, long timestampMs) {
            gotResult.set(nativeResult);
            gotImage.set(nativeImage);
            gotTimestamp.set(timestampMs);
          }

          @Override
          public void onError(int status, String message) {
            gotStatus.set(status);
            gotErrorMsg.set(message);
          }
        };

    long handle = nativeCreateResultCallback(callback);
    assertThat(handle).isNotEqualTo(0L);
    try {
      nativeInvokeResult(handle, 0x1111L, 0x2222L, 123L, /* onBackgroundThread= */ false);
      assertThat(gotResult.get()).isEqualTo(0x1111L);
      assertThat(gotImage.get()).isEqualTo(0x2222L);
      assertThat(gotTimestamp.get()).isEqualTo(123L);

      nativeInvokeResult(handle, 0x3333L, 0L, 456L, /* onBackgroundThread= */ true);
      assertThat(gotResult.get()).isEqualTo(0x3333L);
      assertThat(gotImage.get()).isEqualTo(0L);
      assertThat(gotTimestamp.get()).isEqualTo(456L);

      nativeInvokeError(
          handle, MP_INVALID_ARGUMENT, "fail 😀".getBytes(UTF_8), /* onBackgroundThread= */ false);
      assertThat(gotStatus.get()).isEqualTo(MP_INVALID_ARGUMENT);
      assertThat(gotErrorMsg.get()).isEqualTo("fail 😀");

      nativeInvokeError(handle, MP_INTERNAL, null, /* onBackgroundThread= */ true);
      assertThat(gotStatus.get()).isEqualTo(MP_INTERNAL);
      assertThat(gotErrorMsg.get()).isEmpty();

      nativeResetResultCallback(handle, /* passNullEnv= */ false);
      gotResult.set(0L);
      gotStatus.set(0);
      nativeInvokeResult(handle, 0x9999L, 0x8888L, 789L, /* onBackgroundThread= */ false);
      nativeInvokeError(
          handle, MP_INTERNAL, "ignored".getBytes(UTF_8), /* onBackgroundThread= */ false);
      assertThat(gotResult.get()).isEqualTo(0L);
      assertThat(gotStatus.get()).isEqualTo(0);
    } finally {
      nativeDestroyResultCallback(handle);
    }
  }

  @Test
  public void resultCallback_resetWithNullEnvReleasesCallback() {
    AtomicInteger callCount = new AtomicInteger();
    NativeResultCallback callback =
        new NativeResultCallback() {
          @Override
          public void onResult(long nativeResult, long nativeImage, long timestampMs) {
            callCount.incrementAndGet();
          }

          @Override
          public void onError(int status, String message) {
            callCount.incrementAndGet();
          }
        };

    long handle = nativeCreateResultCallback(callback);
    assertThat(handle).isNotEqualTo(0L);
    try {
      nativeResetResultCallback(handle, /* passNullEnv= */ true);
      nativeInvokeResult(handle, 1L, 2L, 3L, /* onBackgroundThread= */ false);
      nativeInvokeError(
          handle, MP_INTERNAL, "ignored".getBytes(UTF_8), /* onBackgroundThread= */ false);
      assertThat(callCount.get()).isEqualTo(0);
    } finally {
      nativeDestroyResultCallback(handle);
    }
  }

  @Test
  public void resultCallback_clearsUncheckedExceptionsInCallback() {
    AtomicInteger callCount = new AtomicInteger();
    NativeResultCallback throwingCallback =
        new NativeResultCallback() {
          @Override
          public void onResult(long nativeResult, long nativeImage, long timestampMs) {
            callCount.incrementAndGet();
            throw new RuntimeException("result callback error");
          }

          @Override
          public void onError(int status, String message) {
            callCount.incrementAndGet();
            throw new RuntimeException("error callback error");
          }
        };

    long handle = nativeCreateResultCallback(throwingCallback);
    assertThat(handle).isNotEqualTo(0L);
    try {
      nativeInvokeResult(handle, 1L, 2L, 3L, /* onBackgroundThread= */ false);
      nativeInvokeError(
          handle, MP_INTERNAL, "err".getBytes(UTF_8), /* onBackgroundThread= */ false);
      assertThat(callCount.get()).isEqualTo(2);
    } finally {
      nativeDestroyResultCallback(handle);
    }
  }

  private static native String nativeJStringToStdString(String str);

  private static native String[] nativeJavaListToStdStringVector(Object list);

  private static native String[] nativeJMapToAbslStringMap(Object map);

  private static native String nativeNewJavaStringFromBytes(byte[] utf8Bytes);

  private static native boolean[] nativeNewJavaBooleanArray(boolean[] input);

  private static native byte[] nativeNewJavaByteArray(byte[] input);

  private static native int[] nativeNewJavaIntArray(int[] input);

  private static native float[] nativeNewJavaFloatArray(float[] input);

  private static native String[] nativeNewJavaStringArrayWithNullsAndUtf8();

  private static native String[] nativeNewEmptyJavaStringArray();

  private static native boolean nativeThrowIfError(int status, String message);

  private static native long nativeCreateResultCallback(Object callback);

  private static native void nativeInvokeResult(
      long handle,
      long nativeResult,
      long nativeImage,
      long timestampMs,
      boolean onBackgroundThread);

  private static native void nativeInvokeError(
      long handle, int status, byte[] messageBytes, boolean onBackgroundThread);

  private static native void nativeResetResultCallback(long handle, boolean passNullEnv);

  private static native void nativeDestroyResultCallback(long handle);
}
