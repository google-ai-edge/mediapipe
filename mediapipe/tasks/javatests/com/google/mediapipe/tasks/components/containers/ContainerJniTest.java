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

package com.google.mediapipe.tasks.components.containers;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.mediapipe.framework.MediaPipeException;
import org.junit.Test;

/** Host-JVM unit tests for {@code components/containers/jni}. */
public final class ContainerJniTest {

  private static final String CAT_EMOJI = "\uD83D\uDC31";
  private static final String EYE_EMOJI = "\uD83D\uDC41";
  private static final String CHEESE_EMOJI = "\uD83E\uDDC0";

  @Test
  public void categories_readsPopulatedAndEmptyValues() {
    long holder = nativeCreateSampleCategories();
    try {
      long ptr = nativeGetCategoriesPtr(holder);
      assertThat(nativeCategoriesIndex(ptr)).isEqualTo(new int[] {1, 4});
      assertThat(nativeCategoriesScore(ptr))
          .usingExactEquality()
          .containsExactly(0.75f, 0.25f)
          .inOrder();
      assertThat(nativeCategoriesCategoryName(ptr))
          .asList()
          .containsExactly("cat", "dog")
          .inOrder();
      assertThat(nativeCategoriesDisplayName(ptr))
          .asList()
          .containsExactly("Cat " + CAT_EMOJI, null)
          .inOrder();
    } finally {
      nativeDestroySampleCategories(holder);
    }

    assertThat(nativeEmptyCategoriesIndex()).isEmpty();
  }

  @Test
  public void categories_nullHandleOrNullArrayThrowsInvalidArgument() {
    MediaPipeException nullHandleThrown =
        assertThrows(MediaPipeException.class, () -> nativeCategoriesIndex(0L));
    assertThat(nullHandleThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException malformedThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeMalformedCategoriesIndex);
    assertThat(malformedThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void classificationResult_readsMultiHeadAndTimestamps() {
    long holder = nativeCreateSampleClassification(/* hasTs= */ true, /* ts= */ 12345L);
    try {
      long ptr = nativeGetClassificationPtr(holder);
      assertThat(nativeClassificationHeadIndex(ptr)).isEqualTo(new int[] {0, 1, 2});
      assertThat(nativeClassificationHeadName(ptr))
          .asList()
          .containsExactly("head_zero", null, null)
          .inOrder();
      assertThat(nativeClassificationCategoriesCount(ptr)).isEqualTo(new int[] {2, 0, 1});
      assertThat(nativeClassificationCategoryIndex(ptr)).isEqualTo(new int[] {10, 11, 20});
      assertThat(nativeClassificationCategoryScore(ptr))
          .usingExactEquality()
          .containsExactly(0.9f, 0.1f, 0.8f)
          .inOrder();
      assertThat(nativeClassificationCategoryName(ptr))
          .asList()
          .containsExactly("apple", "banana", "cherry")
          .inOrder();
      assertThat(nativeClassificationCategoryDisplayName(ptr))
          .asList()
          .containsExactly("Apple", null, null)
          .inOrder();
      assertThat(nativeClassificationHasTimestampMs(ptr)).isTrue();
      assertThat(nativeClassificationTimestampMs(ptr)).isEqualTo(12345L);
    } finally {
      nativeDestroySampleClassification(holder);
    }

    long noTsHolder = nativeCreateSampleClassification(/* hasTs= */ false, /* ts= */ 999L);
    try {
      long ptr = nativeGetClassificationPtr(noTsHolder);
      assertThat(nativeClassificationHasTimestampMs(ptr)).isFalse();
    } finally {
      nativeDestroySampleClassification(noTsHolder);
    }
  }

  @Test
  public void classificationResult_nullHandleOrNullInnerArraysHandledSafely() {
    assertThat(nativeClassificationHasTimestampMs(0L)).isFalse();
    assertThat(nativeClassificationTimestampMs(0L)).isEqualTo(0L);

    MediaPipeException nullHandleThrown =
        assertThrows(MediaPipeException.class, () -> nativeClassificationHeadIndex(0L));
    assertThat(nullHandleThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullHeadsThrown =
        assertThrows(
            MediaPipeException.class, ContainerJniTest::nativeMalformedClassificationNullHeads);
    assertThat(nullHeadsThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullCategoriesThrown =
        assertThrows(
            MediaPipeException.class,
            ContainerJniTest::nativeMalformedClassificationNullCategories);
    assertThat(nullCategoriesThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException overflowCategoriesThrown =
        assertThrows(
            MediaPipeException.class, ContainerJniTest::nativeOverflowClassificationCategories);
    assertThat(overflowCategoriesThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void detectionResult_readsCategoriesBoundingBoxesAndKeypoints() {
    long holder = nativeCreateSampleDetection();
    try {
      long ptr = nativeGetDetectionPtr(holder);
      assertThat(nativeDetectionCategoriesCount(ptr)).isEqualTo(new int[] {1, 1});
      assertThat(nativeDetectionCategoryIndex(ptr)).isEqualTo(new int[] {1, 2});
      assertThat(nativeDetectionCategoryScore(ptr))
          .usingExactEquality()
          .containsExactly(0.95f, 0.6f)
          .inOrder();
      assertThat(nativeDetectionCategoryName(ptr))
          .asList()
          .containsExactly("person", "face")
          .inOrder();
      assertThat(nativeDetectionCategoryDisplayName(ptr))
          .asList()
          .containsExactly("Person", null)
          .inOrder();
      // Bounding boxes are returned as [left, top, right, bottom] per detection.
      assertThat(nativeDetectionBoundingBox(ptr))
          .isEqualTo(new int[] {10, 20, 30, 40, 50, 60, 70, 80});
      assertThat(nativeDetectionKeypointsCount(ptr)).isEqualTo(new int[] {2, 0});
      assertThat(nativeDetectionKeypointX(ptr))
          .usingExactEquality()
          .containsExactly(0.25f, 0.75f)
          .inOrder();
      assertThat(nativeDetectionKeypointY(ptr))
          .usingExactEquality()
          .containsExactly(0.5f, 0.5f)
          .inOrder();
      assertThat(nativeDetectionKeypointLabel(ptr))
          .asList()
          .containsExactly("eye " + EYE_EMOJI, null)
          .inOrder();
      assertThat(nativeDetectionKeypointScore(ptr))
          .usingExactEquality()
          .containsExactly(0.9f, 0.0f)
          .inOrder();
      assertThat(nativeDetectionKeypointHasScore(ptr)).isEqualTo(new boolean[] {true, false});
    } finally {
      nativeDestroySampleDetection(holder);
    }
  }

  @Test
  public void detectionResult_invalidHandlesAndOverflowThrowInvalidArgument() {
    MediaPipeException nullHandleThrown =
        assertThrows(MediaPipeException.class, () -> nativeDetectionBoundingBox(0L));
    assertThat(nullHandleThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullArrayThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeMalformedDetectionNullArray);
    assertThat(nullArrayThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullKeypointsThrown =
        assertThrows(
            MediaPipeException.class, ContainerJniTest::nativeMalformedDetectionNullKeypointsRead);
    assertThat(nullKeypointsThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException overflowThrown =
        assertThrows(
            MediaPipeException.class, ContainerJniTest::nativeOverflowDetectionBoundingBox);
    assertThat(overflowThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException overflowCategoriesThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeOverflowDetectionCategories);
    assertThat(overflowCategoriesThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException overflowKeypointsThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeOverflowDetectionKeypoints);
    assertThat(overflowKeypointsThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void embeddingResult_readsFloatQuantizedSupplementaryUtf8HeadNameAndTimestamps() {
    long holder = nativeCreateSampleEmbedding(/* hasTs= */ true, /* ts= */ 5678L);
    try {
      long ptr = nativeGetEmbeddingPtr(holder);
      assertThat(nativeEmbeddingsCount(ptr)).isEqualTo(2);
      assertThat(nativeEmbeddingFloat(ptr, 0))
          .usingExactEquality()
          .containsExactly(0.5f, -1.25f, 2.0f)
          .inOrder();
      assertThat(nativeEmbeddingQuantized(ptr, 0)).isEmpty();
      assertThat(nativeEmbeddingHeadIndex(ptr, 0)).isEqualTo(0);
      assertThat(nativeEmbeddingHeadName(ptr, 0)).isEqualTo("text_" + CHEESE_EMOJI);

      assertThat(nativeEmbeddingFloat(ptr, 1)).isEmpty();
      assertThat(nativeEmbeddingQuantized(ptr, 1)).isEqualTo(new byte[] {12, -7});
      assertThat(nativeEmbeddingHeadIndex(ptr, 1)).isEqualTo(1);
      assertThat(nativeEmbeddingHeadName(ptr, 1)).isNull();

      assertThat(nativeEmbeddingHasTimestampMs(ptr)).isTrue();
      assertThat(nativeEmbeddingTimestampMs(ptr)).isEqualTo(5678L);
    } finally {
      nativeDestroySampleEmbedding(holder);
    }
  }

  @Test
  public void embeddingResult_nullHandleMalformedArrayAndOutOfBoundsIndexHandledSafely() {
    assertThat(nativeEmbeddingHeadIndex(0L, 0)).isEqualTo(-1);
    assertThat(nativeEmbeddingHasTimestampMs(0L)).isFalse();
    assertThat(nativeEmbeddingTimestampMs(0L)).isEqualTo(0L);

    MediaPipeException nullCountThrown =
        assertThrows(MediaPipeException.class, () -> nativeEmbeddingsCount(0L));
    assertThat(nullCountThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException malformedCountThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeMalformedEmbeddingCount);
    assertThat(malformedCountThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException overflowCountThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeOverflowEmbeddingCount);
    assertThat(overflowCountThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullHandleThrown =
        assertThrows(MediaPipeException.class, () -> nativeEmbeddingFloat(0L, 0));
    assertThat(nullHandleThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException malformedThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeMalformedEmbeddingFloat);
    assertThat(malformedThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    long holder = nativeCreateSampleEmbedding(/* hasTs= */ false, /* ts= */ 0L);
    try {
      long ptr = nativeGetEmbeddingPtr(holder);
      assertThat(nativeEmbeddingHeadIndex(ptr, -1)).isEqualTo(-1);
      assertThat(nativeEmbeddingHeadIndex(ptr, 2)).isEqualTo(-1);

      MediaPipeException negFloatThrown =
          assertThrows(MediaPipeException.class, () -> nativeEmbeddingFloat(ptr, -1));
      assertThat(negFloatThrown.getStatusCode())
          .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

      MediaPipeException oobQuantThrown =
          assertThrows(MediaPipeException.class, () -> nativeEmbeddingQuantized(ptr, 2));
      assertThat(oobQuantThrown.getStatusCode())
          .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

      MediaPipeException oobNameThrown =
          assertThrows(MediaPipeException.class, () -> nativeEmbeddingHeadName(ptr, 2));
      assertThat(oobNameThrown.getStatusCode())
          .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
    } finally {
      nativeDestroySampleEmbedding(holder);
    }
  }

  @Test
  public void landmarks_readsWorldAndNormalizedLandmarksAndRejectsInvalidHandles() {
    long worldHolder = nativeCreateSampleLandmarks();
    try {
      long ptr = nativeGetLandmarksPtr(worldHolder);
      assertThat(nativeLandmarksX(ptr)).usingExactEquality().containsExactly(1.0f, -1.5f).inOrder();
      assertThat(nativeLandmarksY(ptr)).usingExactEquality().containsExactly(2.0f, 0.5f).inOrder();
      assertThat(nativeLandmarksZ(ptr)).usingExactEquality().containsExactly(3.0f, 2.5f).inOrder();
      assertThat(nativeLandmarksHasVisibility(ptr)).isEqualTo(new boolean[] {true, false});
      assertThat(nativeLandmarksVisibility(ptr))
          .usingExactEquality()
          .containsExactly(0.8f, 0.0f)
          .inOrder();
      assertThat(nativeLandmarksHasPresence(ptr)).isEqualTo(new boolean[] {false, true});
      assertThat(nativeLandmarksPresence(ptr))
          .usingExactEquality()
          .containsExactly(0.0f, 0.9f)
          .inOrder();
    } finally {
      nativeDestroySampleLandmarks(worldHolder);
    }

    long normHolder = nativeCreateSampleNormalizedLandmarks();
    try {
      long ptr = nativeGetNormalizedLandmarksPtr(normHolder);
      assertThat(nativeNormalizedLandmarksX(ptr))
          .usingExactEquality()
          .containsExactly(0.1f, 0.4f)
          .inOrder();
      assertThat(nativeNormalizedLandmarksY(ptr))
          .usingExactEquality()
          .containsExactly(0.2f, 0.5f)
          .inOrder();
      assertThat(nativeNormalizedLandmarksZ(ptr))
          .usingExactEquality()
          .containsExactly(0.3f, 0.6f)
          .inOrder();
      assertThat(nativeNormalizedLandmarksHasVisibility(ptr))
          .isEqualTo(new boolean[] {true, false});
      assertThat(nativeNormalizedLandmarksVisibility(ptr))
          .usingExactEquality()
          .containsExactly(0.7f, 0.0f)
          .inOrder();
      assertThat(nativeNormalizedLandmarksHasPresence(ptr)).isEqualTo(new boolean[] {true, false});
      assertThat(nativeNormalizedLandmarksPresence(ptr))
          .usingExactEquality()
          .containsExactly(0.6f, 0.0f)
          .inOrder();
    } finally {
      nativeDestroySampleNormalizedLandmarks(normHolder);
    }

    MediaPipeException nullWorldThrown =
        assertThrows(MediaPipeException.class, () -> nativeLandmarksX(0L));
    assertThat(nullWorldThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException nullNormThrown =
        assertThrows(MediaPipeException.class, () -> nativeNormalizedLandmarksHasPresence(0L));
    assertThat(nullNormThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    MediaPipeException malformedThrown =
        assertThrows(MediaPipeException.class, ContainerJniTest::nativeMalformedLandmarksX);
    assertThat(malformedThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  @Test
  public void matrix_readsValidAndEmptyAndRejectsNullDataOrOverflow() {
    float[] expected = new float[] {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    assertThat(nativeCreateMatrixData(2, 3, expected))
        .usingExactEquality()
        .containsExactly(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
        .inOrder();
    assertThat(nativeCreateMatrixData(0, 3, null)).isEmpty();
    assertThat(nativeCreateMatrixData(3, 0, null)).isEmpty();

    MediaPipeException nullDataThrown =
        assertThrows(MediaPipeException.class, () -> nativeCreateMatrixData(2, 2, null));
    assertThat(nullDataThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    // 0x10000 * 0x10001 overflows 32-bit unsigned multiplication (wraps to 0x10000).
    MediaPipeException wrapOverflowThrown =
        assertThrows(
            MediaPipeException.class, () -> nativeCreateOverflowMatrixData(0x10000, 0x10001));
    assertThat(wrapOverflowThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);

    // 0x10000 * 0x8000 = 2^31 exceeds jsize max (INT32_MAX).
    MediaPipeException jsizeOverflowThrown =
        assertThrows(
            MediaPipeException.class, () -> nativeCreateOverflowMatrixData(0x10000, 0x8000));
    assertThat(jsizeOverflowThrown.getStatusCode())
        .isEqualTo(MediaPipeException.StatusCode.INVALID_ARGUMENT);
  }

  private static native long nativeCreateSampleCategories();

  private static native void nativeDestroySampleCategories(long holder);

  private static native long nativeGetCategoriesPtr(long holder);

  private static native int[] nativeCategoriesIndex(long nativeCategories);

  private static native float[] nativeCategoriesScore(long nativeCategories);

  private static native String[] nativeCategoriesCategoryName(long nativeCategories);

  private static native String[] nativeCategoriesDisplayName(long nativeCategories);

  private static native int[] nativeEmptyCategoriesIndex();

  private static native int[] nativeMalformedCategoriesIndex();

  private static native long nativeCreateSampleClassification(boolean hasTs, long ts);

  private static native void nativeDestroySampleClassification(long holder);

  private static native long nativeGetClassificationPtr(long holder);

  private static native int[] nativeClassificationHeadIndex(long nativeResult);

  private static native String[] nativeClassificationHeadName(long nativeResult);

  private static native int[] nativeClassificationCategoriesCount(long nativeResult);

  private static native int[] nativeClassificationCategoryIndex(long nativeResult);

  private static native float[] nativeClassificationCategoryScore(long nativeResult);

  private static native String[] nativeClassificationCategoryName(long nativeResult);

  private static native String[] nativeClassificationCategoryDisplayName(long nativeResult);

  private static native boolean nativeClassificationHasTimestampMs(long nativeResult);

  private static native long nativeClassificationTimestampMs(long nativeResult);

  private static native int[] nativeMalformedClassificationNullHeads();

  private static native int[] nativeMalformedClassificationNullCategories();

  private static native int[] nativeOverflowClassificationCategories();

  private static native long nativeCreateSampleDetection();

  private static native void nativeDestroySampleDetection(long holder);

  private static native long nativeGetDetectionPtr(long holder);

  private static native int[] nativeDetectionCategoriesCount(long nativeResult);

  private static native int[] nativeDetectionCategoryIndex(long nativeResult);

  private static native float[] nativeDetectionCategoryScore(long nativeResult);

  private static native String[] nativeDetectionCategoryName(long nativeResult);

  private static native String[] nativeDetectionCategoryDisplayName(long nativeResult);

  private static native int[] nativeDetectionBoundingBox(long nativeResult);

  private static native int[] nativeDetectionKeypointsCount(long nativeResult);

  private static native float[] nativeDetectionKeypointX(long nativeResult);

  private static native float[] nativeDetectionKeypointY(long nativeResult);

  private static native String[] nativeDetectionKeypointLabel(long nativeResult);

  private static native float[] nativeDetectionKeypointScore(long nativeResult);

  private static native boolean[] nativeDetectionKeypointHasScore(long nativeResult);

  private static native int[] nativeMalformedDetectionNullArray();

  private static native float[] nativeMalformedDetectionNullKeypointsRead();

  private static native int[] nativeOverflowDetectionBoundingBox();

  private static native int[] nativeOverflowDetectionCategories();

  private static native float[] nativeOverflowDetectionKeypoints();

  private static native long nativeCreateSampleEmbedding(boolean hasTs, long ts);

  private static native void nativeDestroySampleEmbedding(long holder);

  private static native long nativeGetEmbeddingPtr(long holder);

  private static native int nativeEmbeddingsCount(long nativeResult);

  private static native float[] nativeEmbeddingFloat(long nativeResult, int index);

  private static native byte[] nativeEmbeddingQuantized(long nativeResult, int index);

  private static native int nativeEmbeddingHeadIndex(long nativeResult, int index);

  private static native String nativeEmbeddingHeadName(long nativeResult, int index);

  private static native boolean nativeEmbeddingHasTimestampMs(long nativeResult);

  private static native long nativeEmbeddingTimestampMs(long nativeResult);

  private static native int nativeMalformedEmbeddingCount();

  private static native int nativeOverflowEmbeddingCount();

  private static native float[] nativeMalformedEmbeddingFloat();

  private static native long nativeCreateSampleLandmarks();

  private static native void nativeDestroySampleLandmarks(long holder);

  private static native long nativeGetLandmarksPtr(long holder);

  private static native long nativeCreateSampleNormalizedLandmarks();

  private static native void nativeDestroySampleNormalizedLandmarks(long holder);

  private static native long nativeGetNormalizedLandmarksPtr(long holder);

  private static native float[] nativeLandmarksX(long nativeLandmarks);

  private static native float[] nativeLandmarksY(long nativeLandmarks);

  private static native float[] nativeLandmarksZ(long nativeLandmarks);

  private static native boolean[] nativeLandmarksHasVisibility(long nativeLandmarks);

  private static native float[] nativeLandmarksVisibility(long nativeLandmarks);

  private static native boolean[] nativeLandmarksHasPresence(long nativeLandmarks);

  private static native float[] nativeLandmarksPresence(long nativeLandmarks);

  private static native float[] nativeNormalizedLandmarksX(long nativeLandmarks);

  private static native float[] nativeNormalizedLandmarksY(long nativeLandmarks);

  private static native float[] nativeNormalizedLandmarksZ(long nativeLandmarks);

  private static native boolean[] nativeNormalizedLandmarksHasVisibility(long nativeLandmarks);

  private static native float[] nativeNormalizedLandmarksVisibility(long nativeLandmarks);

  private static native boolean[] nativeNormalizedLandmarksHasPresence(long nativeLandmarks);

  private static native float[] nativeNormalizedLandmarksPresence(long nativeLandmarks);

  private static native float[] nativeMalformedLandmarksX();

  private static native float[] nativeCreateMatrixData(int rows, int cols, float[] values);

  private static native float[] nativeCreateOverflowMatrixData(int rows, int cols);
}
