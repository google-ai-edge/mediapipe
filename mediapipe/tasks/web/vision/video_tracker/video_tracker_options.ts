/**
 * Copyright 2026 The MediaPipe Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {NormalizedKeypoint} from '../../../../tasks/web/components/containers/keypoint';
import {RectF} from '../../../../tasks/web/components/containers/rect';
import {TaskRunnerOptions} from '../../../../tasks/web/core/task_runner_options';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';

export type {NormalizedKeypoint, RectF, WasmFileset};

/** Output mask type for VideoTracker. */
export type VideoTrackerMaskType = 'NONE' | 'OBJECT_MASKS' | 'CATEGORY_MASK';

/** Supported video frame input types for `VideoTracker.trackForVideo()`. */
export type VideoTrackerImageSource =
  | HTMLVideoElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | ImageBitmap
  | ImageData;

/**
 * An RGBA color with components in [0.0, 1.0] (`[r, g, b, a]`), used for
 * `VideoTrackerOptions.maskColors`.
 */
export type VideoTrackerMaskColor = readonly [number, number, number, number];

/**
 * Selects an object to track with positive/negative points and/or a box.
 * At least one of `positivePoints`, `negativePoints`, or `box` must be set.
 * At most 8 points in total are supported, and a box counts as 2 points.
 * `NormalizedKeypoint.label` and `NormalizedKeypoint.score` are ignored.
 */
export declare interface ObjectSelection {
  readonly positivePoints?: readonly NormalizedKeypoint[];
  readonly negativePoints?: readonly NormalizedKeypoint[];
  readonly box?: RectF;
}

/**
 * A stroke drawn on the image: the line through `points`, or a dot if there is
 * a single point. `NormalizedKeypoint.label` and `NormalizedKeypoint.score`
 * are ignored.
 */
export declare interface VideoTrackerStroke {
  readonly points: readonly NormalizedKeypoint[];
}

/**
 * Selects an object to track with strokes, e.g. drawn by the user on the
 * image. At least one stroke must have a point.
 *
 * Only models with stroke inputs use the strokes as drawn (see
 * `VideoTracker.supportsStrokes()`). Other models, including EdgeTAM, emulate
 * strokes with up to 8 points sampled along the positive strokes. For them,
 * negative strokes have no effect, and a selection without a positive stroke
 * is rejected.
 */
export declare interface StrokeSelection {
  /** Strokes that lie on the object. */
  readonly positiveStrokes?: readonly VideoTrackerStroke[];
  /** Strokes that lie on the background. */
  readonly negativeStrokes?: readonly VideoTrackerStroke[];
}

/** A single tracked object in a video frame. */
export declare interface TrackedObject {
  readonly id: number;
  readonly score: number;
  readonly iouPrediction: number;
  readonly boundingBox: RectF;
  /**
   * Opaque RGBA mask when maskType is OBJECT_MASKS: white where the object
   * is, black elsewhere. The masks of different objects do not overlap.
   */
  readonly mask?: ImageData;
}

/** Tracking result returned by `VideoTracker.trackForVideo()`. */
export declare interface VideoTrackerResult {
  readonly objects: readonly TrackedObject[];
  /**
   * Color-coded RGBA mask of all objects when maskType is CATEGORY_MASK. The
   * background is opaque black.
   */
  readonly categoryMask?: ImageData;
  readonly timestampMs: number;
}

/** Options for the GPU delegate of VideoTracker. */
export declare interface VideoTrackerGpuOptions {
  /**
   * Optional WebGPU device for the GPU delegate. The caller keeps ownership.
   * By default, the tracker creates a device on a hardware GPU.
   */
  readonly device?: GPUDevice;
}

/**
 * Options for configuring the MediaPipe VideoTracker Web task.
 *
 * `baseOptions` must have the model, a `.task` bundle or an `.xpak` model
 * package, as `modelAssetPath` or `modelAssetBuffer`.
 * `baseOptions.delegate` defaults to 'GPU' (WebGPU).
 */
export declare interface VideoTrackerOptions extends TaskRunnerOptions {
  /** Options for the GPU delegate. Ignored with the CPU delegate. */
  readonly gpuOptions?: VideoTrackerGpuOptions;
  /** Output mask type. Defaults to 'OBJECT_MASKS'. */
  readonly maskType?: VideoTrackerMaskType;
  /**
   * Per-object colors of the 'CATEGORY_MASK' mask. The colors repeat if there
   * are fewer of them than tracked objects. Defaults to white, red, green,
   * blue, yellow, cyan, and magenta. Ignored for other mask types.
   */
  readonly maskColors?: readonly VideoTrackerMaskColor[];
  /** Whether to track an ROI around tracked objects. Defaults to true. */
  readonly enableRoiTracking?: boolean;
}
