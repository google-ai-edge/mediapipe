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

package com.google.mediapipe.tasks.components.processors;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.junit.Test;

/** Host-JVM unit tests for {@code classifier_options_jni}. */
public final class ClassifierOptionsJniTest {

  @Test
  public void createClassifierOptions_populatesAllFieldsAndDestroys() {
    long handle =
        nativeCreateClassifierOptions(
            "en-US",
            /* maxResults= */ 5,
            /* scoreThreshold= */ 0.35f,
            Arrays.asList("cat", "dog"),
            Collections.singletonList("bird"));
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetLocale(handle)).isEqualTo("en-US");
      assertThat(nativeGetMaxResults(handle)).isEqualTo(5);
      assertThat(nativeGetScoreThreshold(handle)).isEqualTo(0.35f);
      assertThat(nativeGetAllowlist(handle)).asList().containsExactly("cat", "dog").inOrder();
      assertThat(nativeGetDenylist(handle)).asList().containsExactly("bird").inOrder();
    } finally {
      nativeDestroyClassifierOptions(handle);
    }
  }

  @Test
  public void createClassifierOptions_nullAndEmptyListsSetNullPointers() {
    long handle =
        nativeCreateClassifierOptions(
            /* locale= */ null,
            /* maxResults= */ -1,
            /* scoreThreshold= */ 0.0f,
            Collections.emptyList(),
            /* denylist= */ null);
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetLocale(handle)).isNull();
      assertThat(nativeGetMaxResults(handle)).isEqualTo(-1);
      assertThat(nativeGetScoreThreshold(handle)).isEqualTo(0.0f);
      assertThat(nativeGetAllowlist(handle)).isNull();
      assertThat(nativeGetDenylist(handle)).isNull();
    } finally {
      nativeDestroyClassifierOptions(handle);
    }
  }

  @Test
  public void toClassifierOptionsAndDestroy_handleZeroSafely() {
    assertThat(nativeGetLocale(0L)).isNull();
    assertThat(nativeGetMaxResults(0L)).isEqualTo(-1);
    assertThat(nativeGetScoreThreshold(0L)).isEqualTo(0.0f);
    assertThat(nativeGetAllowlist(0L)).isNull();
    assertThat(nativeGetDenylist(0L)).isNull();
    nativeDestroyClassifierOptions(0L);
  }

  @Test
  public void defaultConstructedAndFailedReset_keepDefaultMaxResults() {
    long handle = nativeCreateDefaultScopedClassifierOptions();
    assertThat(handle).isNotEqualTo(0L);
    try {
      assertThat(nativeGetLocale(handle)).isNull();
      assertThat(nativeGetMaxResults(handle)).isEqualTo(-1);
      assertThat(nativeGetScoreThreshold(handle)).isEqualTo(0.0f);
      assertThat(nativeGetAllowlist(handle)).isNull();
      assertThat(nativeGetDenylist(handle)).isNull();

      List<String> denylist = Collections.singletonList("x");
      assertThrows(
          ClassCastException.class,
          () ->
              nativeResetClassifierOptions(
                  handle, "en", /* maxResults= */ 5, 0.5f, /* allowlist= */ "bad", denylist));
      assertThat(nativeGetLocale(handle)).isNull();
      assertThat(nativeGetMaxResults(handle)).isEqualTo(-1);
      assertThat(nativeGetScoreThreshold(handle)).isEqualTo(0.0f);
      assertThat(nativeGetAllowlist(handle)).isNull();
      assertThat(nativeGetDenylist(handle)).isNull();
    } finally {
      nativeDestroyClassifierOptions(handle);
    }
  }

  @Test
  public void setClassifierOptions_replacesPreviousStateAndHandlesNullOut() {
    // Passing a null ScopedClassifierOptions* is a safe no-op.
    nativeResetClassifierOptions(
        0L, "fr", 2, 0.5f, Collections.singletonList("a"), Collections.singletonList("b"));

    long handle =
        nativeCreateClassifierOptions(
            "en",
            /* maxResults= */ 3,
            /* scoreThreshold= */ 0.25f,
            Arrays.asList("old_allow_1", "old_allow_2"),
            Arrays.asList("old_deny_1", "old_deny_2"));
    assertThat(handle).isNotEqualTo(0L);
    try {
      nativeResetClassifierOptions(
          handle,
          /* locale= */ null,
          /* maxResults= */ 1,
          /* scoreThreshold= */ 0.9f,
          Collections.singletonList("new_allow"),
          Collections.emptyList());

      assertThat(nativeGetLocale(handle)).isNull();
      assertThat(nativeGetMaxResults(handle)).isEqualTo(1);
      assertThat(nativeGetScoreThreshold(handle)).isEqualTo(0.9f);
      assertThat(nativeGetAllowlist(handle)).asList().containsExactly("new_allow").inOrder();
      assertThat(nativeGetDenylist(handle)).isNull();
    } finally {
      nativeDestroyClassifierOptions(handle);
    }
  }

  @Test
  public void createClassifierOptions_invalidListTypesThrowWithoutLeakingOrAborting() {
    List<String> denylist = Collections.singletonList("x");
    assertThrows(
        ClassCastException.class,
        () ->
            nativeCreateClassifierOptions("en", 3, 0.5f, /* allowlist= */ "not-a-list", denylist));

    List<Object> mixedAllowlist = Arrays.asList("ok", 123);
    assertThrows(
        ClassCastException.class,
        () -> nativeCreateClassifierOptions("en", 3, 0.5f, mixedAllowlist, denylist));

    List<String> allowlist = Collections.singletonList("ok");
    assertThrows(
        ClassCastException.class,
        () -> nativeCreateClassifierOptions("en", 3, 0.5f, allowlist, /* denylist= */ 42));
  }

  @Test
  public void createClassifierOptions_preservesPreExistingPendingException() {
    List<String> allowlist = Collections.singletonList("a");
    List<String> denylist = Collections.singletonList("b");
    IllegalStateException thrown =
        assertThrows(
            IllegalStateException.class,
            () -> nativeCreateWithPendingException("en", allowlist, denylist));
    assertThat(thrown).hasMessageThat().isEqualTo("pre-existing exception");
  }

  private static native long nativeCreateClassifierOptions(
      String locale, int maxResults, float scoreThreshold, Object allowlist, Object denylist);

  private static native long nativeCreateWithPendingException(
      String locale, Object allowlist, Object denylist);

  private static native void nativeResetClassifierOptions(
      long handle,
      String locale,
      int maxResults,
      float scoreThreshold,
      Object allowlist,
      Object denylist);

  private static native long nativeCreateDefaultScopedClassifierOptions();

  private static native void nativeDestroyClassifierOptions(long handle);

  private static native String nativeGetLocale(long handle);

  private static native int nativeGetMaxResults(long handle);

  private static native float nativeGetScoreThreshold(long handle);

  private static native String[] nativeGetAllowlist(long handle);

  private static native String[] nativeGetDenylist(long handle);
}
