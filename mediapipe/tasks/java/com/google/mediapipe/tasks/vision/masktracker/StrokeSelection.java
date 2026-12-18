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

import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableList;
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint;
import java.util.List;

/**
 * Selects an object to track with positive and/or negative strokes drawn on the image.
 *
 * <p>At least one stroke must contain a point. {@link MaskTracker#addObject(int, StrokeSelection)}
 * always requires at least one positive stroke with a point; negative-only selections are only
 * accepted by {@link MaskTracker#updateObject(int, StrokeSelection)} on models with stroke inputs.
 * Coordinates are normalized to [0, 1] with the origin at the top-left corner; {@link
 * NormalizedKeypoint#label()} and {@link NormalizedKeypoint#score()} are ignored.
 *
 * <p>Only models with stroke inputs use the strokes as drawn (see {@link
 * MaskTracker#supportsStrokes()}). Other models, including EdgeTAM, emulate strokes with up to 8
 * points sampled along the positive strokes, and ignore negative strokes.
 */
@AutoValue
public abstract class StrokeSelection {

  /** A single stroke drawn on the image: the polyline through {@link #points()}, or a dot. */
  @AutoValue
  public abstract static class Stroke {
    public abstract ImmutableList<NormalizedKeypoint> points();

    public static Stroke create(List<NormalizedKeypoint> points) {
      return new AutoValue_StrokeSelection_Stroke(ImmutableList.copyOf(points));
    }
  }

  /** Strokes that lie on the object. */
  public abstract ImmutableList<Stroke> positiveStrokes();

  /** Strokes that lie on the background. */
  public abstract ImmutableList<Stroke> negativeStrokes();

  /** Creates a selection with a single positive stroke. */
  public static StrokeSelection ofPositiveStroke(List<NormalizedKeypoint> points) {
    return builder().setPositiveStrokes(ImmutableList.of(Stroke.create(points))).build();
  }

  /** Creates a new builder for {@link StrokeSelection}. */
  public static Builder builder() {
    return new AutoValue_StrokeSelection.Builder()
        .setPositiveStrokes(ImmutableList.of())
        .setNegativeStrokes(ImmutableList.of());
  }

  /** Builder for {@link StrokeSelection}. */
  @AutoValue.Builder
  public abstract static class Builder {

    /** Sets strokes that lie on the object. */
    public abstract Builder setPositiveStrokes(List<Stroke> strokes);

    /** Sets strokes that lie on the background. */
    public abstract Builder setNegativeStrokes(List<Stroke> strokes);

    abstract StrokeSelection autoBuild();

    /**
     * Validates and builds the selection.
     *
     * @throws IllegalArgumentException if no stroke contains a point.
     */
    public final StrokeSelection build() {
      StrokeSelection selection = autoBuild();
      boolean hasPoint = false;
      for (Stroke stroke : selection.positiveStrokes()) {
        if (!stroke.points().isEmpty()) {
          hasPoint = true;
          break;
        }
      }
      if (!hasPoint) {
        for (Stroke stroke : selection.negativeStrokes()) {
          if (!stroke.points().isEmpty()) {
            hasPoint = true;
            break;
          }
        }
      }
      if (!hasPoint) {
        throw new IllegalArgumentException(
            "A stroke selection must contain at least one stroke with a point.");
      }
      return selection;
    }
  }
}
