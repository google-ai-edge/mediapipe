# Copyright 2026 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MediaPipe video tracker task."""

from __future__ import annotations

from typing import Callable, Iterator, Sequence
import contextlib
import ctypes
import dataclasses
import enum

from mediapipe.tasks.python.components.containers import keypoint as keypoint_module
from mediapipe.tasks.python.components.containers import keypoint_c as keypoint_c_module
from mediapipe.tasks.python.components.containers import rect as rect_module
from mediapipe.tasks.python.components.containers import rect_c as rect_c_module
from mediapipe.tasks.python.core import async_result_dispatcher
from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.core import base_options_c
from mediapipe.tasks.python.core import mediapipe_c_bindings
from mediapipe.tasks.python.core import mediapipe_c_utils
from mediapipe.tasks.python.core import serial_dispatcher
from mediapipe.tasks.python.core.optional_dependencies import doc_controls
from mediapipe.tasks.python.vision.core import image as image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_module

_BaseOptions = base_options_module.BaseOptions
_NormalizedKeypoint = keypoint_module.NormalizedKeypoint
_RectF = rect_module.RectF
_RunningMode = running_mode_module.VisionTaskRunningMode
_AsyncResultDispatcher = async_result_dispatcher.AsyncResultDispatcher
_CFunction = mediapipe_c_utils.CFunction
_CStatusFunction = mediapipe_c_utils.CStatusFunction


class MpVideoTrackerMaskColorC(ctypes.Structure):
  """C types for MpVideoTrackerMaskColor."""

  _fields_ = [
      ('r', ctypes.c_float),
      ('g', ctypes.c_float),
      ('b', ctypes.c_float),
      ('a', ctypes.c_float),
  ]


class MpVideoTrackerTrackedObjectC(ctypes.Structure):
  """C types for MpVideoTrackerTrackedObject."""

  _fields_ = [
      ('id', ctypes.c_int),
      ('score', ctypes.c_float),
      ('iou_prediction', ctypes.c_float),
      ('bounding_box', rect_c_module.MpRectFC),
  ]


class MpVideoTrackerResultC(ctypes.Structure):
  """C types for MpVideoTrackerResult."""

  _fields_ = [
      ('objects', ctypes.POINTER(MpVideoTrackerTrackedObjectC)),
      ('objects_count', ctypes.c_uint32),
      ('masks', ctypes.POINTER(ctypes.c_void_p)),
      ('masks_count', ctypes.c_uint32),
      ('roi', rect_c_module.MpRectFC),
      ('prev_roi', rect_c_module.MpRectFC),
      ('timestamp_ms', ctypes.c_int64),
  ]


class MpVideoTrackerObjectSelectionC(ctypes.Structure):
  """C types for MpVideoTrackerObjectSelection."""

  _fields_ = [
      (
          'positive_points',
          ctypes.POINTER(keypoint_c_module.MpNormalizedKeypointC),
      ),
      ('positive_points_count', ctypes.c_uint32),
      (
          'negative_points',
          ctypes.POINTER(keypoint_c_module.MpNormalizedKeypointC),
      ),
      ('negative_points_count', ctypes.c_uint32),
      ('has_box', ctypes.c_bool),
      ('box', rect_c_module.MpRectFC),
  ]


class MpVideoTrackerStrokeC(ctypes.Structure):
  """C types for MpVideoTrackerStroke."""

  _fields_ = [
      ('points', ctypes.POINTER(keypoint_c_module.MpNormalizedKeypointC)),
      ('points_count', ctypes.c_uint32),
  ]


class MpVideoTrackerStrokeSelectionC(ctypes.Structure):
  """C types for MpVideoTrackerStrokeSelection."""

  _fields_ = [
      ('positive_strokes', ctypes.POINTER(MpVideoTrackerStrokeC)),
      ('positive_strokes_count', ctypes.c_uint32),
      ('negative_strokes', ctypes.POINTER(MpVideoTrackerStrokeC)),
      ('negative_strokes_count', ctypes.c_uint32),
  ]


_C_TYPES_RESULT_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,  # user_data
    ctypes.c_int32,  # MpStatus
    ctypes.c_char_p,  # error_msg
    ctypes.POINTER(MpVideoTrackerResultC),
    ctypes.c_void_p,  # MpImagePtr
    ctypes.c_int64,  # timestamp_ms
)


class MpVideoTrackerOptionsC(ctypes.Structure):
  """C types for MpVideoTrackerOptions."""

  _fields_ = [
      ('base_options', base_options_c.MpBaseOptionsC),
      ('running_mode', ctypes.c_int),
      ('mask_type', ctypes.c_int),
      ('mask_colors', ctypes.POINTER(MpVideoTrackerMaskColorC)),
      ('mask_colors_count', ctypes.c_uint32),
      ('enable_roi_tracking', ctypes.c_bool),
      ('cache_dir', ctypes.c_char_p),
      ('result_callback', _C_TYPES_RESULT_CALLBACK),
      ('result_callback_user_data', ctypes.c_void_p),
  ]


# SerialDispatcher binds these functions as attributes when the library is
# loaded, so Pyrefly does not know them: their calls below are marked with
# `pyrefly: ignore[missing-attribute]`.
_CTYPES_SIGNATURES = (
    _CStatusFunction(
        'MpVideoTrackerCreate',
        (
            ctypes.POINTER(MpVideoTrackerOptionsC),
            ctypes.POINTER(ctypes.c_void_p),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerAddObject',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(MpVideoTrackerObjectSelectionC),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerAddObjectFromMask',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerAddObjectFromStrokes',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(MpVideoTrackerStrokeSelectionC),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerUpdateObject',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(MpVideoTrackerObjectSelectionC),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerUpdateObjectFromMask',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerUpdateObjectFromStrokes',
        (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(MpVideoTrackerStrokeSelectionC),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerSupportsStrokes',
        (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_bool),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerRemoveObject',
        (
            ctypes.c_void_p,
            ctypes.c_int,
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerReset',
        (ctypes.c_void_p,),
    ),
    _CStatusFunction(
        'MpVideoTrackerTrackForVideo',
        (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(MpVideoTrackerResultC),
        ),
    ),
    _CStatusFunction(
        'MpVideoTrackerTrackAsync',
        (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ),
    ),
    _CFunction(
        'MpVideoTrackerCloseResult',
        [ctypes.POINTER(MpVideoTrackerResultC)],
        None,
    ),
    _CStatusFunction(
        'MpVideoTrackerClose',
        (ctypes.c_void_p,),
    ),
)


class VideoTrackerMaskType(enum.IntEnum):
  """Output mask format for `VideoTracker`."""

  NONE = 0
  OBJECT_MASKS = 1
  CATEGORY_MASK = 2
  PACKED_BINARY_MASKS = 3
  RAW_LOGITS = 4




@dataclasses.dataclass
class ObjectSelection:
  """Selects an object to track with positive/negative points and/or a box.

  At least one of `positive_points`, `negative_points`, or `box` must be
  set. At most 8 points total are supported; a box counts as 2 points.
  `NormalizedKeypoint.label` and `NormalizedKeypoint.score` are ignored.

  Attributes:
    positive_points: Points on the object in normalized coordinates.
    negative_points: Points outside the object in normalized coordinates.
    box: Optional bounding box around the object in normalized coordinates.
      Requires `left < right` and `top < bottom`.
  """

  positive_points: Sequence[_NormalizedKeypoint] = ()
  negative_points: Sequence[_NormalizedKeypoint] = ()
  box: _RectF | None = None

  @doc_controls.do_not_generate_docs
  @contextlib.contextmanager
  def as_ctypes(self) -> Iterator[MpVideoTrackerObjectSelectionC]:
    """Yields the C form of this selection while keeping its buffers alive."""
    c_positive_points = _to_c_keypoints(self.positive_points)
    c_negative_points = _to_c_keypoints(self.negative_points)
    has_box = self.box is not None
    c_box = (
        self.box.to_ctypes()
        if self.box is not None
        else rect_c_module.MpRectFC()
    )
    yield MpVideoTrackerObjectSelectionC(
        positive_points=c_positive_points,
        positive_points_count=len(self.positive_points),
        negative_points=c_negative_points,
        negative_points_count=len(self.negative_points),
        has_box=has_box,
        box=c_box,
    )


@dataclasses.dataclass
class Stroke:
  """A stroke drawn on the image: the line through `points`, or a dot if single.

  `NormalizedKeypoint.label` and `NormalizedKeypoint.score` are ignored.

  Attributes:
    points: Points of the stroke in normalized coordinates (origin top-left).
  """

  points: Sequence[_NormalizedKeypoint] = ()

  @doc_controls.do_not_generate_docs
  @contextlib.contextmanager
  def as_ctypes(self) -> Iterator[MpVideoTrackerStrokeC]:
    """Yields the C form of this stroke while keeping its points alive."""
    c_points = _to_c_keypoints(self.points)
    yield MpVideoTrackerStrokeC(
        points=c_points,
        points_count=len(self.points),
    )


@dataclasses.dataclass
class StrokeSelection:
  """Selects an object to track with strokes, e.g. drawn by the user.

  At least one stroke must have a point.

  Models with stroke inputs use the strokes as drawn (see
  `VideoTracker.supports_strokes`). Other models, including EdgeTAM, emulate
  strokes with up to 8 points sampled along the positive strokes: the points can
  select a part of an object where a continuous stroke would select the whole
  object, negative strokes have no effect, and a selection without a positive
  stroke is rejected.

  Attributes:
    positive_strokes: Strokes that lie on the object.
    negative_strokes: Strokes that lie on the background.
  """

  positive_strokes: Sequence[Stroke] = ()
  negative_strokes: Sequence[Stroke] = ()

  @staticmethod
  def _to_c_strokes(
      strokes: Sequence[Stroke],
      stack: contextlib.ExitStack,
  ) -> ctypes.Array[MpVideoTrackerStrokeC] | None:
    if not strokes:
      return None
    return (MpVideoTrackerStrokeC * len(strokes))(
        *(stack.enter_context(stroke.as_ctypes()) for stroke in strokes)
    )

  @doc_controls.do_not_generate_docs
  @contextlib.contextmanager
  def as_ctypes(self) -> Iterator[MpVideoTrackerStrokeSelectionC]:
    """Yields the C form of this selection while keeping its buffers alive."""
    with contextlib.ExitStack() as stack:
      c_positive_strokes = self._to_c_strokes(self.positive_strokes, stack)
      c_negative_strokes = self._to_c_strokes(self.negative_strokes, stack)
      yield MpVideoTrackerStrokeSelectionC(
          positive_strokes=c_positive_strokes,
          positive_strokes_count=len(self.positive_strokes),
          negative_strokes=c_negative_strokes,
          negative_strokes_count=len(self.negative_strokes),
      )


@dataclasses.dataclass
class TrackedObject:
  """Metadata for a single tracked object in a video frame.

  Attributes:
    id: The unique object id passed to `add_object()`, `add_object_from_mask()`
      or `add_object_from_strokes()`.
    score: Object score logit. Higher is better; negative indicates lost.
    iou_prediction: Predicted IoU of the mask, in [0, 1].
    bounding_box: Bounding box in normalized coordinates (origin top-left). All
      zeros when the object is lost or not yet decoded.
  """

  id: int
  score: float
  iou_prediction: float
  bounding_box: _RectF


def _to_c_keypoints(
    points: Sequence[_NormalizedKeypoint],
) -> ctypes.Array[keypoint_c_module.MpNormalizedKeypointC] | None:
  """Converts `NormalizedKeypoint`s to a ctypes array, or None if empty."""
  if not points:
    return None
  return (keypoint_c_module.MpNormalizedKeypointC * len(points))(
      *(point.to_ctypes() for point in points)
  )


@dataclasses.dataclass
class VideoTrackerResult:
  """Tracking output for a single video frame.

  Attributes:
    objects: Tracked objects for this frame.
    masks: Output masks in the format configured by
      `VideoTrackerOptions.mask_type` (empty when `mask_type` is `NONE` or when
      no objects are tracked).
    roi: Region of interest used for tracking the next frame, in normalized
      coordinates.
    prev_roi: Region of interest used to process this frame, in normalized
      coordinates. `RAW_LOGITS` masks are relative to `prev_roi`.
    timestamp_ms: Timestamp of the frame the result belongs to, in milliseconds.
  """

  objects: list[TrackedObject]
  masks: list[image_module.Image]
  roi: _RectF
  prev_roi: _RectF
  timestamp_ms: int = 0

  @classmethod
  @doc_controls.do_not_generate_docs
  def from_ctypes(cls, c_result: MpVideoTrackerResultC) -> VideoTrackerResult:
    """Creates a `VideoTrackerResult` from a ctypes `MpVideoTrackerResultC`."""
    objects = [
        TrackedObject(
            id=int(c_result.objects[i].id),
            score=float(c_result.objects[i].score),
            iou_prediction=float(c_result.objects[i].iou_prediction),
            bounding_box=_RectF.from_ctypes(c_result.objects[i].bounding_box),
        )
        for i in range(c_result.objects_count)
    ]
    masks = [
        image_module.Image.create_from_ctypes(c_result.masks[i])
        for i in range(c_result.masks_count)
        if c_result.masks[i]
    ]
    return cls(
        objects=objects,
        masks=masks,
        roi=_RectF.from_ctypes(c_result.roi),
        prev_roi=_RectF.from_ctypes(c_result.prev_roi),
        timestamp_ms=int(c_result.timestamp_ms),
    )


@dataclasses.dataclass
class VideoTrackerOptions:
  """Options for configuring a `VideoTracker` task.

  Attributes:
    base_options: Base options for the video tracker task. `model_asset_path` or
      `model_asset_buffer` must point to a `.xpak` model package or a MediaPipe
      `.task` bundle containing `video_tracker.xpak`.
    running_mode: Running mode of the task (`VIDEO` or `LIVE_STREAM`). Defaults
      to `VIDEO`.
    mask_type: Output mask type. Defaults to `OBJECT_MASKS`.
    mask_colors: Optional per-object RGBA colors in `[0.0, 1.0]` for
      `CATEGORY_MASK`. Colors repeat if fewer than the number of tracked
      objects; when empty, a default palette is used. Ignored for other mask
      types.
    enable_roi_tracking: Whether to track a region of interest around the
      objects instead of the whole image. Improves quality for small objects.
      Defaults to `True`.
    cache_dir: Optional writable directory for persisting compiled model caches
      across sessions (for example, GPU serialization caches and Apple CoreAI
      NPU caches on iOS/macOS). Must already exist when non-empty. Callers
      should pass an app-/model-version-scoped directory so caches are
      invalidated across app updates, model swaps, or rollbacks.
    result_callback: User-defined callback for `LIVE_STREAM` mode. Must be set
      if and only if `running_mode` is `LIVE_STREAM`.
  """

  base_options: _BaseOptions
  running_mode: _RunningMode = _RunningMode.VIDEO
  mask_type: VideoTrackerMaskType = VideoTrackerMaskType.OBJECT_MASKS
  mask_colors: Sequence[tuple[float, float, float, float]] = ()
  enable_roi_tracking: bool = True
  cache_dir: str | None = None
  result_callback: (
      Callable[[VideoTrackerResult, image_module.Image, int], None] | None
  ) = None


class VideoTracker:
  """Tracks selected objects across video frames or a live stream."""

  _lib: serial_dispatcher.SerialDispatcher
  _handle: ctypes.c_void_p | None
  _dispatcher: _AsyncResultDispatcher
  _async_callback: _C_TYPES_RESULT_CALLBACK

  def __init__(
      self,
      lib: serial_dispatcher.SerialDispatcher,
      handle: ctypes.c_void_p,
      dispatcher: _AsyncResultDispatcher,
      async_callback: _C_TYPES_RESULT_CALLBACK,
  ) -> None:
    """Initializes the `VideoTracker` instance.

    Args:
      lib: The dispatch library to use for the video tracker.
      handle: The C pointer to the video tracker.
      dispatcher: The async result handler for live stream mode.
      async_callback: The C callback wrapper kept alive for the tracker.
    """
    self._lib = lib
    self._handle = handle
    self._dispatcher = dispatcher
    self._async_callback = async_callback

  @classmethod
  def create_from_model_path(cls, model_path: str) -> VideoTracker:
    """Creates a `VideoTracker` in `VIDEO` mode with default options.

    Args:
      model_path: Path to a `.task` bundle or `.xpak` model package.

    Returns:
      A `VideoTracker` instance configured for `VIDEO` mode.

    Raises:
      ValueError: If the model path or options are invalid.
      RuntimeError: If tracker initialization fails.
    """
    options = VideoTrackerOptions(
        base_options=_BaseOptions(model_asset_path=model_path),
        running_mode=_RunningMode.VIDEO,
    )
    return cls.create_from_options(options)

  @classmethod
  def create_from_options(cls, options: VideoTrackerOptions) -> VideoTracker:
    """Creates a `VideoTracker` from the given options.

    Args:
      options: Configuration options for the video tracker task.

    Returns:
      A `VideoTracker` instance.

    Raises:
      ValueError: If `options` are invalid (for example, unsupported running
        mode or mismatched `result_callback`).
      RuntimeError: If tracker initialization fails.
    """
    if options.running_mode not in (
        _RunningMode.VIDEO,
        _RunningMode.LIVE_STREAM,
    ):
      raise ValueError(
          'VideoTracker only supports VIDEO and LIVE_STREAM running modes, '
          f'got {options.running_mode}.'
      )
    # validate_running_mode() is annotated for the packet callbacks of the
    # legacy tasks. It only checks whether a callback is set.
    running_mode_module.validate_running_mode(
        options.running_mode, options.result_callback  # pyrefly: ignore[bad-argument-type]
    )

    lib = mediapipe_c_bindings.load_shared_library(_CTYPES_SIGNATURES)

    # ctypes.POINTER() returns a type at runtime, which Pyrefly does not
    # accept in an annotation.
    def convert_result(
        c_result_ptr: ctypes.POINTER(MpVideoTrackerResultC),  # pyrefly: ignore[invalid-annotation]
        image_ptr: ctypes.c_void_p,
        timestamp_ms: int,
    ) -> tuple[VideoTrackerResult, image_module.Image, int]:
      py_result = VideoTrackerResult.from_ctypes(c_result_ptr[0])
      py_image = image_module.Image.create_from_ctypes(image_ptr)
      return (py_result, py_image, timestamp_ms)

    dispatcher = _AsyncResultDispatcher(converter=convert_result)
    c_callback = dispatcher.wrap_callback(
        options.result_callback, _C_TYPES_RESULT_CALLBACK
    )
    # Keep `c_mask_colors` alive until `MpVideoTrackerCreate` returns.
    if options.mask_colors:
      c_mask_colors = (MpVideoTrackerMaskColorC * len(options.mask_colors))(*(
          MpVideoTrackerMaskColorC(r=r, g=g, b=b, a=a)
          for r, g, b, a in options.mask_colors
      ))
      c_mask_colors_ptr = ctypes.cast(
          c_mask_colors, ctypes.POINTER(MpVideoTrackerMaskColorC)
      )
    else:
      c_mask_colors = None
      c_mask_colors_ptr = None
    c_cache_dir = (
        options.cache_dir.encode('utf-8') if options.cache_dir else None
    )
    c_options = MpVideoTrackerOptionsC(
        base_options=options.base_options.to_ctypes(),
        running_mode=options.running_mode.ctype,
        mask_type=int(options.mask_type),
        mask_colors=c_mask_colors_ptr,
        mask_colors_count=len(options.mask_colors),
        enable_roi_tracking=options.enable_roi_tracking,
        cache_dir=c_cache_dir,
        result_callback=c_callback,
        result_callback_user_data=None,
    )
    tracker_handle = ctypes.c_void_p()
    try:
      lib.MpVideoTrackerCreate(  # pyrefly: ignore[missing-attribute]
          ctypes.byref(c_options), ctypes.byref(tracker_handle)
      )
    except Exception:
      dispatcher.close()
      lib.close()
      raise
    del c_mask_colors
    return cls(
        lib=lib,
        handle=tracker_handle,
        dispatcher=dispatcher,
        async_callback=c_callback,
    )

  def _open_handle(self) -> ctypes.c_void_p:
    """Returns the C handle of the tracker.

    Raises:
      RuntimeError: If the tracker is closed.
    """
    if not self._handle:
      raise RuntimeError('VideoTracker is closed.')
    return self._handle

  def add_object(self, object_id: int, selection: ObjectSelection) -> None:
    """Starts tracking a new object with `object_id`, starting next frame.

    Args:
      object_id: Unique integer identifier for the object.
      selection: Positive/negative points and/or box selecting the object.

    Raises:
      ValueError: If the selection is invalid.
      FileExistsError: If `object_id` is already tracked.
      RuntimeError: If the maximum number of tracked objects is reached, or if
        adding the object fails.
    """
    handle = self._open_handle()
    with selection.as_ctypes() as c_selection:
      # Bound at runtime by SerialDispatcher.
      self._lib.MpVideoTrackerAddObject(  # pyrefly: ignore[missing-attribute]
          handle, object_id, ctypes.byref(c_selection)
      )

  def add_object_from_mask(
      self, object_id: int, mask: image_module.Image
  ) -> None:
    """Starts tracking a new object from a binary mask, starting next frame.

    Args:
      object_id: Unique integer identifier for the object.
      mask: An 8-bit GRAY8, SRGB, or SRGBA binary mask (non-zero in channel 0
        indicates the object) with the same aspect ratio as the input frames.

    Raises:
      ValueError: If the mask is invalid.
      FileExistsError: If `object_id` is already tracked.
      RuntimeError: If the maximum number of tracked objects is reached, or if
        adding the object fails.
    """
    handle = self._open_handle()
    c_mask = mask._image_ptr  # pylint: disable=protected-access
    self._lib.MpVideoTrackerAddObjectFromMask(  # pyrefly: ignore[missing-attribute]
        handle, object_id, c_mask
    )

  def add_object_from_strokes(
      self, object_id: int, strokes: StrokeSelection
  ) -> None:
    """Starts tracking a new object from strokes, starting next frame.

    Args:
      object_id: Unique integer identifier for the object.
      strokes: Strokes selecting the object, with at least one positive stroke.
        See `StrokeSelection` for how models without stroke inputs use them.

    Raises:
      ValueError: If the strokes are invalid or have no positive stroke.
      FileExistsError: If `object_id` is already tracked.
      RuntimeError: If the maximum number of tracked objects is reached, or if
        adding the object fails.
    """
    handle = self._open_handle()
    with strokes.as_ctypes() as c_strokes:
      # Bound at runtime by SerialDispatcher.
      self._lib.MpVideoTrackerAddObjectFromStrokes(  # pyrefly: ignore[missing-attribute]
          handle, object_id, ctypes.byref(c_strokes)
      )

  def update_object(self, object_id: int, selection: ObjectSelection) -> None:
    """Restarts tracking a tracked object from a new selection, next frame.

    The object keeps its `object_id` and its place in the results.

    Args:
      object_id: Identifier of the tracked object.
      selection: Positive/negative points and/or box selecting the object.

    Raises:
      ValueError: If the selection is invalid.
      FileNotFoundError: If `object_id` is not currently tracked.
      RuntimeError: If updating the object fails.
    """
    handle = self._open_handle()
    with selection.as_ctypes() as c_selection:
      # Bound at runtime by SerialDispatcher.
      self._lib.MpVideoTrackerUpdateObject(  # pyrefly: ignore[missing-attribute]
          handle, object_id, ctypes.byref(c_selection)
      )

  def update_object_from_mask(
      self, object_id: int, mask: image_module.Image
  ) -> None:
    """Restarts tracking a tracked object from a binary mask, next frame.

    The object keeps its `object_id` and its place in the results.

    Args:
      object_id: Identifier of the tracked object.
      mask: A binary mask as in `add_object_from_mask()`.

    Raises:
      ValueError: If the mask is invalid.
      FileNotFoundError: If `object_id` is not currently tracked.
      RuntimeError: If updating the object fails.
    """
    handle = self._open_handle()
    c_mask = mask._image_ptr  # pylint: disable=protected-access
    # Bound at runtime by SerialDispatcher.
    self._lib.MpVideoTrackerUpdateObjectFromMask(  # pyrefly: ignore[missing-attribute]
        handle, object_id, c_mask
    )

  def update_object_from_strokes(
      self, object_id: int, strokes: StrokeSelection
  ) -> None:
    """Updates a tracked object with strokes, starting next frame.

    The object keeps its `object_id` and its place in the results.

    With a model that has stroke inputs (see `supports_strokes`), the strokes
    refine the latest mask of the object: positive strokes add to it, negative
    strokes remove from it. Pass all strokes of the current gesture, e.g. a
    stroke as it grows while the user draws it, not only its new part.

    Other models, including EdgeTAM, restart tracking the object from up to 8
    points sampled along the positive strokes. Negative strokes have no effect,
    so they cannot remove a part of the object.

    Args:
      object_id: Identifier of the tracked object.
      strokes: The strokes to apply.

    Raises:
      ValueError: If the strokes are invalid, or have no positive stroke and
        the model has no stroke inputs.
      FileNotFoundError: If `object_id` is not currently tracked.
      RuntimeError: If updating the object fails.
    """
    handle = self._open_handle()
    with strokes.as_ctypes() as c_strokes:
      # Bound at runtime by SerialDispatcher.
      self._lib.MpVideoTrackerUpdateObjectFromStrokes(  # pyrefly: ignore[missing-attribute]
          handle, object_id, ctypes.byref(c_strokes)
      )

  @property
  def supports_strokes(self) -> bool:
    """Whether the model has stroke inputs.

    If so, strokes are used as drawn, and `update_object_from_strokes()`
    refines the latest mask of the object. Otherwise strokes are emulated with
    points along the positive strokes (see `StrokeSelection`).

    Raises:
      RuntimeError: If the tracker is closed.
    """
    handle = self._open_handle()
    c_supports_strokes = ctypes.c_bool()
    # Bound at runtime by SerialDispatcher.
    self._lib.MpVideoTrackerSupportsStrokes(  # pyrefly: ignore[missing-attribute]
        handle, ctypes.byref(c_supports_strokes)
    )
    return c_supports_strokes.value

  def remove_object(self, object_id: int) -> None:
    """Stops tracking the object with `object_id`.

    Args:
      object_id: Identifier of the object to remove.

    Raises:
      FileNotFoundError: If `object_id` is not currently tracked.
      RuntimeError: If removing the object fails.
    """
    handle = self._open_handle()
    self._lib.MpVideoTrackerRemoveObject(handle, object_id)  # pyrefly: ignore[missing-attribute]

  def reset(self) -> None:
    """Stops tracking all objects and resets internal tracking state.

    Also resets the timestamp monotonicity watermark so a new video clip can
    start from timestamp 0.

    Raises:
      RuntimeError: If resetting the tracker fails.
    """
    handle = self._open_handle()
    self._lib.MpVideoTrackerReset(handle)  # pyrefly: ignore[missing-attribute]

  def track_for_video(
      self, image: image_module.Image, timestamp_ms: int
  ) -> VideoTrackerResult:
    """Tracks selected objects on a video frame (`VIDEO` mode).

    Args:
      image: Input video frame.
      timestamp_ms: Monotonically increasing frame timestamp in milliseconds.

    Returns:
      Tracking results for the frame.

    Raises:
      ValueError: If the arguments are invalid.
      RuntimeError: If the tracker is not in `VIDEO` mode, or if tracking
        fails.
    """
    handle = self._open_handle()
    c_image = image._image_ptr  # pylint: disable=protected-access
    c_result = MpVideoTrackerResultC()
    self._lib.MpVideoTrackerTrackForVideo(  # pyrefly: ignore[missing-attribute]
        handle, c_image, timestamp_ms, ctypes.byref(c_result)
    )
    try:
      return VideoTrackerResult.from_ctypes(c_result)
    finally:
      self._lib.MpVideoTrackerCloseResult(ctypes.byref(c_result))  # pyrefly: ignore[missing-attribute]

  def track_async(self, image: image_module.Image, timestamp_ms: int) -> None:
    """Queues a frame for asynchronous tracking (`LIVE_STREAM` mode).

    Results are delivered to the `result_callback` configured in
    `VideoTrackerOptions`.

    Args:
      image: Input live stream frame.
      timestamp_ms: Monotonically increasing frame timestamp in milliseconds.

    Raises:
      ValueError: If the arguments or the timestamp are invalid.
      RuntimeError: If the tracker is not in `LIVE_STREAM` mode, or if queueing
        the frame fails.
    """
    handle = self._open_handle()
    c_image = image._image_ptr  # pylint: disable=protected-access
    self._lib.MpVideoTrackerTrackAsync(handle, c_image, timestamp_ms)  # pyrefly: ignore[missing-attribute]

  def close(self) -> None:
    """Shuts down and releases the `VideoTracker`."""
    if not self._handle:
      return
    # The C library frees the task even if it fails to close, so the handle
    # must not be used again.
    handle = self._handle
    self._handle = None
    try:
      self._lib.MpVideoTrackerClose(handle)  # pyrefly: ignore[missing-attribute]
    finally:
      self._dispatcher.close()
      self._lib.close()

  def __enter__(self) -> VideoTracker:
    """Returns `self` upon entering the runtime context."""
    return self

  def __exit__(self, exc_type, exc_value, traceback) -> None:
    """Closes the `VideoTracker` and exits the context manager."""
    self.close()

  def __del__(self) -> None:
    self.close()
