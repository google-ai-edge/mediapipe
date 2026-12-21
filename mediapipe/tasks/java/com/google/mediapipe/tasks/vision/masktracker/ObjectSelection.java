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

package com.google.mediapipe.tasks.vision.masktracker;

import android.graphics.RectF;
import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableList;
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Selects an object to track with positive/negative points and/or a bounding box.
 *
 * <p>At least one of {@link #positivePoints()}, {@link #negativePoints()}, or {@link #box()} must
 * be set. At most 8 points total are supported; a box counts as 2 points. Coordinates are
 * normalized to [0, 1] with the origin at the top-left corner. {@link NormalizedKeypoint#label()}
 * and {@link NormalizedKeypoint#score()} are ignored.
 */
@AutoValue
public abstract class ObjectSelection {
  private static final int MAX_POINTS = 8;

  public abstract ImmutableList<NormalizedKeypoint> positivePoints();

  public abstract ImmutableList<NormalizedKeypoint> negativePoints();

  abstract Optional<RectF> rawBox();

  public Optional<RectF> box() {
    return rawBox().map(RectF::new);
  }

  /** Creates a selection with a single positive point on the object. */
  public static ObjectSelection ofPositivePoint(float x, float y) {
    return builder().setPositivePoints(ImmutableList.of(NormalizedKeypoint.create(x, y))).build();
  }

  /** Creates a selection with a bounding box around the object. */
  public static ObjectSelection ofBox(RectF box) {
    return builder().setBox(box).build();
  }

  /** Creates a new builder for {@link ObjectSelection}. */
  public static Builder builder() {
    return new AutoValue_ObjectSelection.Builder()
        .setPositivePoints(ImmutableList.of())
        .setNegativePoints(ImmutableList.of());
  }

  /** Builder for {@link ObjectSelection}. */
  @AutoValue.Builder
  public abstract static class Builder {

    /** Sets points on the object to include in normalized coordinates. */
    public abstract Builder setPositivePoints(List<NormalizedKeypoint> points);

    /** Sets points outside the object to exclude in normalized coordinates. */
    public abstract Builder setNegativePoints(List<NormalizedKeypoint> points);

    abstract Builder setRawBox(Optional<RectF> box);

    /** Sets a bounding box around the object in normalized coordinates. */
    public Builder setBox(RectF box) {
      Objects.requireNonNull(box, "box must not be null");
      return setRawBox(Optional.of(new RectF(box)));
    }

    abstract ObjectSelection autoBuild();

    /**
     * Validates and builds the selection.
     *
     * @throws IllegalArgumentException if the selection is empty or has more than 8 points (a box
     *     counts as 2 points).
     */
    public final ObjectSelection build() {
      ObjectSelection selection = autoBuild();
      int numPoints =
          selection.positivePoints().size()
              + selection.negativePoints().size()
              + (selection.rawBox().isPresent() ? 2 : 0);
      if (numPoints == 0) {
        throw new IllegalArgumentException("A selection must contain at least one point or a box.");
      }
      if (numPoints > MAX_POINTS) {
        throw new IllegalArgumentException(
            "At most " + MAX_POINTS + " points are supported (a box counts as 2).");
      }
      return selection;
    }
  }
}
