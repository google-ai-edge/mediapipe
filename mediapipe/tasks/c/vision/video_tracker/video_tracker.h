/* Copyright 2026 The MediaPipe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef MEDIAPIPE_TASKS_C_VISION_VIDEO_TRACKER_VIDEO_TRACKER_H_
#define MEDIAPIPE_TASKS_C_VISION_VIDEO_TRACKER_VIDEO_TRACKER_H_

#include <stdbool.h>
#include <stdint.h>

#include "mediapipe/tasks/c/components/containers/keypoint.h"
#include "mediapipe/tasks/c/components/containers/rect.h"
#include "mediapipe/tasks/c/core/base_options.h"
#include "mediapipe/tasks/c/core/common.h"
#include "mediapipe/tasks/c/core/mp_status.h"
#include "mediapipe/tasks/c/vision/core/image.h"

#ifdef __cplusplus
extern "C" {
#endif

// C API for the VideoTracker task.

typedef struct MpVideoTrackerInternal* MpVideoTrackerPtr;

// Output mask type.
enum MpVideoTrackerMaskType {
  // No masks, only per-object metadata (`MpVideoTrackerResult::masks_count`
  // is 0).
  MP_VIDEO_TRACKER_MASK_TYPE_NONE = 0,
  // One binary RGBA8 mask per tracked object (255 = object, R channel).
  // `masks[i]` corresponds to `objects[i]`.
  MP_VIDEO_TRACKER_MASK_TYPE_OBJECT_MASKS = 1,
  // A single color-coded RGBA8 mask for all objects in `masks[0]` (empty when
  // no objects are tracked). Background pixels are opaque black (0, 0, 0, 255);
  // object colors come from `MpVideoTrackerOptions::mask_colors`, or default
  // to cycling through white, red, green, blue, yellow, cyan, and magenta.
  MP_VIDEO_TRACKER_MASK_TYPE_CATEGORY_MASK = 2,
  // Packs up to 4 binary masks into the R, G, B, A channels of each RGBA8
  // image, outputting `(objects_count + 3) / 4` images in `masks` (channel
  // `i % 4` of `masks[i / 4]` corresponds to `objects[i]`).
  MP_VIDEO_TRACKER_MASK_TYPE_PACKED_BINARY_MASKS = 3,
  // Advanced: raw low-res mask logits from the mask decoder as one VEC32F1
  // (single-channel float32) image per tracked object in `masks` (`masks[i]`
  // corresponds to `objects[i]`). Logits are relative to
  // `MpVideoTrackerResult::prev_roi`, not `roi`.
  MP_VIDEO_TRACKER_MASK_TYPE_RAW_LOGITS = 4,
};

// RGBA color with components in [0.0, 1.0], used for
// `MpVideoTrackerOptions::mask_colors`.
struct MpVideoTrackerMaskColor {
  float r;
  float g;
  float b;
  float a;
};

// Metadata for a single tracked object.
struct MpVideoTrackerTrackedObject {
  // The id passed to `MpVideoTrackerAddObject()`,
  // `MpVideoTrackerAddObjectFromMask()` or
  // `MpVideoTrackerAddObjectFromStrokes()`.
  int id;
  // Object score logit. Higher is better; negative means the object is lost.
  float score;
  // Predicted IoU of the mask, in [0, 1].
  float iou_prediction;
  // Bounding box in normalized coordinates (origin top-left). All zeros
  // (`{0, 0, 0, 0}`) when the object is lost or not yet decoded.
  struct MpRectF bounding_box;
};

struct MpVideoTrackerResult {
  // Metadata for each tracked object.
  struct MpVideoTrackerTrackedObject* objects;
  uint32_t objects_count;
  // Output masks in the format configured by `MpVideoTrackerOptions::mask_type`
  // (empty when `mask_type` is `MP_VIDEO_TRACKER_MASK_TYPE_NONE` or when no
  // objects are tracked).
  MpImagePtr* masks;
  uint32_t masks_count;
  // Region of interest used for tracking the next frame, in normalized
  // coordinates (origin top-left).
  struct MpRectF roi;
  // Region of interest used to process this frame, in normalized coordinates
  // (origin top-left). `MP_VIDEO_TRACKER_MASK_TYPE_RAW_LOGITS` masks are
  // relative to `prev_roi`.
  struct MpRectF prev_roi;
  // Timestamp of the frame the result belongs to, in milliseconds.
  int64_t timestamp_ms;
};

// Selects an object to track with positive/negative points and/or a box.
// At least one of `positive_points`, `negative_points`, or `box` must be
// set. At most 8 points total are supported; a box counts as 2 points.
// `MpNormalizedKeypoint::label`, `score`, and `has_score` are ignored.
struct MpVideoTrackerObjectSelection {
  // Points on the object in normalized coordinates (may be null if
  // `positive_points_count` is 0).
  const struct MpNormalizedKeypoint* positive_points;
  uint32_t positive_points_count;
  // Points outside the object in normalized coordinates (may be null if
  // `negative_points_count` is 0).
  const struct MpNormalizedKeypoint* negative_points;
  uint32_t negative_points_count;
  // Box around the object in normalized coordinates (if `has_box` is true).
  bool has_box;
  struct MpRectF box;
};

// A stroke drawn on the image: the line through `points`, or a dot if there is
// a single point. Points are in normalized coordinates (origin top-left).
// `MpNormalizedKeypoint::label`, `score`, and `has_score` are ignored.
struct MpVideoTrackerStroke {
  // May be null if `points_count` is 0. A stroke without points is ignored.
  const struct MpNormalizedKeypoint* points;
  uint32_t points_count;
};

// Selects an object to track with strokes, e.g. drawn by the user on the
// image. At least one stroke must have a point.
//
// CAVEAT: only models with stroke inputs use the strokes as drawn (see
// `MpVideoTrackerSupportsStrokes()`). Other models, including EdgeTAM, emulate
// strokes with up to 8 points sampled along the positive strokes:
// - The sampled points can select a part of an object where a continuous
//   stroke would select the whole object.
// - Negative strokes have no effect, so they cannot remove a part of a
//   selection, and a selection without a positive stroke is rejected.
struct MpVideoTrackerStrokeSelection {
  // Strokes that lie on the object (may be null if `positive_strokes_count`
  // is 0).
  const struct MpVideoTrackerStroke* positive_strokes;
  uint32_t positive_strokes_count;
  // Strokes that lie on the background (may be null if
  // `negative_strokes_count` is 0).
  const struct MpVideoTrackerStroke* negative_strokes;
  uint32_t negative_strokes_count;
};

// LIVE_STREAM result callback. `user_data` is the `result_callback_user_data`
// pointer passed in `MpVideoTrackerOptions`. When `status != kMpOk`,
// `error_msg` holds a human-readable error message (valid only for the
// lifetime of the callback; do not pass it to `MpErrorFree()`) and `result` is
// null. `result` and `image` are only valid for the lifetime of the callback.
// Called on an internal thread; must not call `MpVideoTrackerClose()`.
typedef void (*MpVideoTrackerResultCallback)(
    void* user_data, MpStatus status, const char* error_msg,
    const struct MpVideoTrackerResult* result, MpImagePtr image,
    int64_t timestamp_ms);

// Options for configuring a VideoTracker task.
//
// The struct has no default values, in C or in C++: a field that is never
// written is indeterminate. Zero-initialize the struct (`= {0}` in C, `= {}`
// in C++) and then set its fields. Note that `running_mode == 0` is invalid
// (must be set to `MP_RUNNING_MODE_VIDEO` or `MP_RUNNING_MODE_LIVE_STREAM`),
// and zero-initializing leaves `enable_roi_tracking = false` and
// `mask_type = MP_VIDEO_TRACKER_MASK_TYPE_NONE` (both different from the C++
// defaults).
struct MpVideoTrackerOptions {
  // Base options. `model_asset_path`, `model_asset_buffer`, or
  // `file_descriptor` must point to a `.xpak` model package, or to a
  // MediaPipe `.task` bundle that contains the package as `video_tracker.xpak`.
  // `delegate` selects CPU, GPU or NPU (`npu_dispatch_library_dir` sets the
  // directory of LiteRT NPU dispatch libraries when `delegate` is
  // `MP_DELEGATE_NPU`).
  struct MpBaseOptions base_options;

  // MP_RUNNING_MODE_VIDEO or MP_RUNNING_MODE_LIVE_STREAM.
  enum MpRunningMode running_mode;

  // Output mask type.
  enum MpVideoTrackerMaskType mask_type;

  // Optional per-object colors for `MP_VIDEO_TRACKER_MASK_TYPE_CATEGORY_MASK`
  // (RGBA in [0.0, 1.0]). May be null if `mask_colors_count` is 0, in which
  // case a default palette is used. Ignored for other mask types.
  const struct MpVideoTrackerMaskColor* mask_colors;
  uint32_t mask_colors_count;

  // Tracks a region of interest around the objects. Recommended.
  bool enable_roi_tracking;

  // Optional writable directory for persisting compiled model caches across
  // sessions (for example, GPU serialization caches and Apple CoreAI NPU caches
  // on iOS/macOS). May be null or empty to disable. Must already exist when
  // non-empty. Callers should pass an app-/model-version-scoped directory so
  // caches are invalidated across app updates, model swaps, or rollbacks. When
  // non-empty, overrides `base_options.gpu_serialized_model_dir`.
  const char* cache_dir;

  // LIVE_STREAM only.
  MpVideoTrackerResultCallback result_callback;

  // Pointer passed as `user_data` to every invocation of `result_callback`.
  // May be null. Must remain valid until `MpVideoTrackerClose()` returns.
  void* result_callback_user_data;
};

// Creates a tracker. To obtain a detailed error, `error_msg` must be a
// non-null pointer to a `char*`, which is populated with a newly-allocated
// error message on failure. Free it with `MpErrorFree()`.
MP_EXPORT MpStatus
MpVideoTrackerCreate(const struct MpVideoTrackerOptions* options,
                     MpVideoTrackerPtr* tracker, char** error_msg);

// Starts tracking a new object with the given unique `id`, beginning with the
// next frame, using points and/or a bounding box.
MP_EXPORT MpStatus MpVideoTrackerAddObject(
    MpVideoTrackerPtr tracker, int id,
    const struct MpVideoTrackerObjectSelection* selection, char** error_msg);

// Starts tracking a new object with the given unique `id`, beginning with the
// next frame, using an 8-bit GRAY8, SRGB, or SRGBA binary mask (non-zero in
// channel 0 = object). The image is not retained after the call returns.
MP_EXPORT MpStatus MpVideoTrackerAddObjectFromMask(MpVideoTrackerPtr tracker,
                                                   int id, MpImagePtr mask,
                                                   char** error_msg);

// Starts tracking a new object with the given unique `id`, beginning with the
// next frame, using strokes with at least one positive stroke.
//
// CAVEAT: models without stroke inputs, including EdgeTAM, only emulate strokes
// with points sampled along the positive strokes, and ignore negative strokes.
// See `MpVideoTrackerStrokeSelection` and `MpVideoTrackerSupportsStrokes()`.
MP_EXPORT MpStatus MpVideoTrackerAddObjectFromStrokes(
    MpVideoTrackerPtr tracker, int id,
    const struct MpVideoTrackerStrokeSelection* strokes, char** error_msg);

// Restarts tracking the object with the given `id` from new points and/or a
// bounding box, beginning with the next frame. The object keeps its `id` and
// its place in the results. Returns `kMpNotFound` if `id` is not tracked.
MP_EXPORT MpStatus MpVideoTrackerUpdateObject(
    MpVideoTrackerPtr tracker, int id,
    const struct MpVideoTrackerObjectSelection* selection, char** error_msg);

// Like `MpVideoTrackerUpdateObject()`, with a mask as in
// `MpVideoTrackerAddObjectFromMask()`.
MP_EXPORT MpStatus MpVideoTrackerUpdateObjectFromMask(MpVideoTrackerPtr tracker,
                                                      int id, MpImagePtr mask,
                                                      char** error_msg);

// Like `MpVideoTrackerUpdateObject()`, with strokes.
//
// With a model that has stroke inputs (see `MpVideoTrackerSupportsStrokes()`),
// the strokes refine the latest mask of the object instead of restarting it:
// positive strokes add to it, negative strokes remove from it. Pass all strokes
// of the current gesture, e.g. a stroke as it grows while the user draws it,
// not only its new part.
//
// CAVEAT: models without stroke inputs, including EdgeTAM, do not refine the
// mask. They restart tracking from points sampled along the positive strokes:
// negative strokes have no effect, so strokes cannot remove a part of the
// object.
MP_EXPORT MpStatus MpVideoTrackerUpdateObjectFromStrokes(
    MpVideoTrackerPtr tracker, int id,
    const struct MpVideoTrackerStrokeSelection* strokes, char** error_msg);

// Sets `supports_strokes` to whether the model has stroke inputs. If so,
// strokes are used as drawn, and strokes passed to
// `MpVideoTrackerUpdateObjectFromStrokes()` refine the latest mask of the
// object. Otherwise (e.g. EdgeTAM) strokes are emulated with points sampled
// along the positive strokes, with the limits described at
// `MpVideoTrackerStrokeSelection`.
MP_EXPORT MpStatus MpVideoTrackerSupportsStrokes(MpVideoTrackerPtr tracker,
                                                 bool* supports_strokes,
                                                 char** error_msg);

// Stops tracking the object with the given `id`.
MP_EXPORT MpStatus MpVideoTrackerRemoveObject(MpVideoTrackerPtr tracker, int id,
                                              char** error_msg);

// Stops tracking all objects and resets the internal tracking state, including
// the timestamp monotonicity watermark so a new clip can start from timestamp
// 0.
//
// In `MP_RUNNING_MODE_LIVE_STREAM` mode, any pending or in-flight frames
// submitted before `MpVideoTrackerReset()` are dropped without invoking
// `result_callback`, and `MpVideoTrackerReset()` waits for any currently
// executing `result_callback` to return (unless called from inside
// `result_callback`).
MP_EXPORT MpStatus MpVideoTrackerReset(MpVideoTrackerPtr tracker,
                                       char** error_msg);

// VIDEO mode: tracks the objects in `image`. On success, `result` must be
// released with `MpVideoTrackerCloseResult()`.
MP_EXPORT MpStatus MpVideoTrackerTrackForVideo(
    MpVideoTrackerPtr tracker, MpImagePtr image, int64_t timestamp_ms,
    struct MpVideoTrackerResult* result, char** error_msg);

// LIVE_STREAM mode: queues `image`; the result is passed to `result_callback`.
MP_EXPORT MpStatus MpVideoTrackerTrackAsync(MpVideoTrackerPtr tracker,
                                            MpImagePtr image,
                                            int64_t timestamp_ms,
                                            char** error_msg);

// Frees the memory owned by `result`.
MP_EXPORT void MpVideoTrackerCloseResult(struct MpVideoTrackerResult* result);

// Shuts down and frees the tracker. In live stream mode, waits for the frame
// being processed and its `result_callback`; a pending frame that is not being
// processed yet is dropped.
//
// Once this function returns, `result_callback` is not invoked anymore, and
// `tracker` is freed and must not be used, even if an error is returned —
// except when called from inside `result_callback`, which returns
// `kMpFailedPrecondition` without freeing `tracker` so the caller can close it
// from outside the callback.
MP_EXPORT MpStatus MpVideoTrackerClose(MpVideoTrackerPtr tracker,
                                       char** error_msg);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // MEDIAPIPE_TASKS_C_VISION_VIDEO_TRACKER_VIDEO_TRACKER_H_
