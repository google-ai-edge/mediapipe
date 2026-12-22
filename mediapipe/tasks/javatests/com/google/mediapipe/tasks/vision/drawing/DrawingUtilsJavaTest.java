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

package com.google.mediapipe.tasks.vision.drawing;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.RectF;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.mediapipe.framework.image.ByteBufferImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.Connection;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Collections;
import java.util.Optional;
import org.junit.Test;
import org.junit.runner.RunWith;

/// Verifies `@JvmOverloads` ergonomics for Java callers of [DrawingUtils] APIs.
@RunWith(AndroidJUnit4.class)
public final class DrawingUtilsJavaTest {

  @Test
  public void drawingUtils_jvmOverloadsWorkFromJava() {
    Bitmap target = Bitmap.createBitmap(10, 10, Bitmap.Config.ARGB_8888);
    target.eraseColor(Color.BLACK);
    Canvas canvas = new Canvas(target);

    MPImage alphaMask =
        new ByteBufferImageBuilder(
                ByteBuffer.wrap(new byte[] {(byte) 255}), 1, 1, MPImage.IMAGE_FORMAT_ALPHA)
            .build();
    ByteBuffer floatBuf = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder());
    floatBuf.asFloatBuffer().put(1.0f);
    MPImage floatMask =
        new ByteBufferImageBuilder(floatBuf, 1, 1, MPImage.IMAGE_FORMAT_VEC32F1).build();
    MPImage rgbaMask =
        new ByteBufferImageBuilder(
                ByteBuffer.wrap(new byte[] {(byte) 255, 0, 0, (byte) 255}),
                1,
                1,
                MPImage.IMAGE_FORMAT_RGBA)
            .build();

    DrawingSpec defaultSpec = new DrawingSpec();
    DrawingSpec colorSpec = new DrawingSpec(Color.GREEN);
    NormalizedLandmark lm =
        NormalizedLandmark.create(0.5f, 0.5f, 0f, Optional.of(1f), Optional.of(1f));

    try (DrawingUtils utils = new DrawingUtils()) {
      utils.drawOverlayMask(canvas, rgbaMask);
      assertThat(target.getPixel(5, 5)).isEqualTo(Color.RED);

      utils.drawMask(canvas, alphaMask, MaskStyle.OVERLAY, Color.BLUE);
      assertThat(target.getPixel(5, 5)).isEqualTo(Color.BLUE);

      utils.drawCategoryMask(canvas, alphaMask, Collections.singletonMap(255, Color.GREEN));
      assertThat(target.getPixel(5, 5)).isEqualTo(Color.GREEN);

      utils.drawConfidenceMask(canvas, floatMask, Color.WHITE);
      assertThat(target.getPixel(5, 5)).isEqualTo(Color.WHITE);

      utils.drawLandmarks(canvas, Collections.singletonList(lm));
      utils.drawLandmarks(canvas, Collections.singletonList(lm), colorSpec);
      utils.drawConnectors(
          canvas,
          Collections.singletonList(lm),
          Collections.singletonList(Connection.create(0, 0)));
      utils.drawBoundingBox(canvas, new RectF(1f, 1f, 8f, 8f));
      utils.drawBoundingBox(canvas, new RectF(1f, 1f, 8f, 8f), defaultSpec);
    }
  }

  @Test
  public void glMaskOverlayRenderer_jvmOverloadsWorkFromJava() {
    GlMaskOverlayRenderer renderer = new GlMaskOverlayRenderer();
    RectF uvRect = new RectF(0f, 0f, 1f, 1f);
    assertThrows(IllegalStateException.class, () -> renderer.render(1));
    assertThrows(IllegalStateException.class, () -> renderer.render(1, uvRect, 2, 16, 16));
  }
}
