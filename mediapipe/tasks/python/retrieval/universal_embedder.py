# pytype: skip-file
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
"""MediaPipe universal embedder task."""

from __future__ import annotations

from typing import Sequence
import ctypes
import dataclasses
import enum
from typing import List, Optional, Union

from mediapipe.tasks.python.components.containers import embedding_result as embedding_result_module
from mediapipe.tasks.python.components.containers import embedding_result_c as embedding_result_c_module
from mediapipe.tasks.python.components.utils import cosine_similarity
from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.core import base_options_c as base_options_c_module
from mediapipe.tasks.python.core import mediapipe_c_bindings
from mediapipe.tasks.python.core import mediapipe_c_utils
from mediapipe.tasks.python.core import serial_dispatcher

UniversalEmbedderResult = embedding_result_module.EmbeddingResult

_MAX_C_INT = 2**31 - 1


class ActivationDataType(enum.IntEnum):
  """Activation data type for model execution."""

  DEFAULT = 0
  FLOAT32 = 1
  FLOAT16 = 2
  INT16 = 3
  INT8 = 4


@dataclasses.dataclass
class TextPart:
  """A text part in a multimodal content block."""

  text: str


@dataclasses.dataclass
class ImagePart:
  """An image part in a multimodal content block."""

  image_bytes: Optional[bytes] = None
  file_path: Optional[str] = None


@dataclasses.dataclass
class AudioPart:
  """An audio part in a multimodal content block.

  When both `audio_data` and `audio_path` are set, `audio_data` takes
  precedence.

  Attributes:
    audio_data: Raw mono float PCM samples matching the model's sample rate.
    audio_path: Path to an audio file. `UniversalEmbedder` supports encoded
      formats (e.g., WAV, FLAC, MP3); `SemanticRetriever` accepts 16-bit mono
      PCM WAV.
  """

  audio_data: Sequence[float] | None = None
  audio_path: str | None = None


ContentPart = Union[TextPart, ImagePart, AudioPart]


class _PartType(enum.IntEnum):
  TEXT = 1
  IMAGE = 2
  AUDIO = 3
  AUDIO_BYTES = 4


class _MpUniversalEmbedderImageSliceC(ctypes.Structure):
  _fields_ = [
      ('bytes', ctypes.c_void_p),
      ('size', ctypes.c_int),
  ]


class _MpUniversalEmbedderAudioSliceC(ctypes.Structure):
  _fields_ = [
      ('samples', ctypes.POINTER(ctypes.c_float)),
      ('size', ctypes.c_int),
  ]


class _MpUniversalEmbedderAudioBytesSliceC(ctypes.Structure):
  _fields_ = [
      ('bytes', ctypes.c_void_p),
      ('size', ctypes.c_int),
  ]


class _MpUniversalEmbedderPartValueC(ctypes.Union):
  _fields_ = [
      ('text', ctypes.c_char_p),
      ('image', _MpUniversalEmbedderImageSliceC),
      ('audio', _MpUniversalEmbedderAudioSliceC),
      ('audio_bytes', _MpUniversalEmbedderAudioBytesSliceC),
  ]


class _MpUniversalEmbedderPartC(ctypes.Structure):
  _fields_ = [
      ('type', ctypes.c_int),
      ('value', _MpUniversalEmbedderPartValueC),
  ]


class _MpUniversalEmbedderOptionsC(ctypes.Structure):
  """C struct for MpUniversalEmbedderOptions."""

  _fields_ = [
      ('base_options', base_options_c_module.MpBaseOptionsC),
      ('l2_normalize', ctypes.c_bool),
      ('max_input_length', ctypes.c_int),
      ('vision_tokens_per_image', ctypes.c_int),
      ('activation_data_type', ctypes.c_int),
      ('cache_dir', ctypes.c_char_p),
      ('text_delegate', ctypes.c_int),
      ('vision_delegate', ctypes.c_int),
      ('audio_delegate', ctypes.c_int),
      ('lazy_load_multimodal_encoders', ctypes.c_bool),
  ]


_CTYPES_SIGNATURES = (
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderCreate',
        [
            ctypes.POINTER(_MpUniversalEmbedderOptionsC),
            ctypes.POINTER(ctypes.c_void_p),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderEmbedText',
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderEmbedImage',
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderEmbedAudio',
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderEmbedAudioBytes',
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderEmbedContent',
        [
            ctypes.c_void_p,
            ctypes.POINTER(_MpUniversalEmbedderPartC),
            ctypes.c_int,
            ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC),
        ],
    ),
    mediapipe_c_utils.CStatusFunction(
        'MpUniversalEmbedderClose',
        [
            ctypes.c_void_p,
        ],
    ),
    mediapipe_c_utils.CFunction(
        'MpUniversalEmbedderCloseResult',
        [ctypes.POINTER(embedding_result_c_module.MpEmbeddingResultC)],
        None,
    ),
)


@dataclasses.dataclass
class UniversalEmbedderOptions:
  """Options for the universal embedder task.

  Attributes:
    base_options: Base options for the universal embedder task.
    l2_normalize: Whether to L2-normalize the output embedding vector.
    max_input_length: Optional maximum sequence length (in tokens) for text
      encoder signatures.
    vision_tokens_per_image: Optional vision tokens per image for vision encoder
      signatures.
    activation_data_type: Optional activation data type for model execution.
    cache_dir: Optional directory path for storing compiled model cache
      artifacts.
    text_delegate: Optional delegate override for the text encoder.
    vision_delegate: Optional delegate override for the vision encoder.
    audio_delegate: Optional delegate override for the audio encoder.
    lazy_load_multimodal_encoders: If True, defers compiling vision and audio
      encoders until the first image or audio request instead of during
      creation.
  """

  base_options: base_options_module.BaseOptions
  l2_normalize: bool = True
  max_input_length: Optional[int] = None
  vision_tokens_per_image: Optional[int] = None
  activation_data_type: Optional[ActivationDataType] = None
  cache_dir: Optional[str] = None
  text_delegate: Optional[base_options_module.BaseOptions.Delegate] = None
  vision_delegate: Optional[base_options_module.BaseOptions.Delegate] = None
  audio_delegate: Optional[base_options_module.BaseOptions.Delegate] = None
  lazy_load_multimodal_encoders: bool = False

  def to_ctypes(self) -> _MpUniversalEmbedderOptionsC:
    """Generates a ctypes MpUniversalEmbedderOptionsC object."""
    return _MpUniversalEmbedderOptionsC(
        base_options=self.base_options.to_ctypes(),
        l2_normalize=bool(self.l2_normalize)
        if self.l2_normalize is not None
        else True,
        max_input_length=self.max_input_length
        if self.max_input_length is not None
        else 0,
        vision_tokens_per_image=self.vision_tokens_per_image
        if self.vision_tokens_per_image is not None
        else 0,
        activation_data_type=self.activation_data_type.value
        if self.activation_data_type is not None
        else ActivationDataType.DEFAULT.value,
        cache_dir=self.cache_dir.encode('utf-8') if self.cache_dir else None,
        text_delegate=self.text_delegate.value
        if self.text_delegate is not None
        else 0,
        vision_delegate=self.vision_delegate.value
        if self.vision_delegate is not None
        else 0,
        audio_delegate=self.audio_delegate.value
        if self.audio_delegate is not None
        else 0,
        lazy_load_multimodal_encoders=bool(self.lazy_load_multimodal_encoders),
    )


def _populate_audio_part(
    part: AudioPart, part_c: _MpUniversalEmbedderPartC
) -> ctypes.Array[ctypes.c_float] | ctypes.Array[ctypes.c_char]:
  """Populates `part_c` from `part` and returns the ctypes buffer to pin."""
  if part.audio_data is None and part.audio_path is None:
    raise ValueError('AudioPart requires `audio_data` or `audio_path`.')
  if part.audio_data is not None:
    if len(part.audio_data) == 0:
      raise ValueError('AudioPart `audio_data` must not be empty.')
    if len(part.audio_data) > _MAX_C_INT:
      raise ValueError(
          f'AudioPart `audio_data` length ({len(part.audio_data)})'
          f' exceeds max C int ({_MAX_C_INT}).'
      )
    audio_arr = (ctypes.c_float * len(part.audio_data))(*part.audio_data)
    part_c.type = _PartType.AUDIO.value
    part_c.value.audio.samples = audio_arr
    part_c.value.audio.size = len(part.audio_data)
    return audio_arr

  if not part.audio_path:
    raise ValueError('AudioPart `audio_path` must not be empty.')
  with open(part.audio_path, 'rb') as f:
    raw_bytes = f.read()
  if not raw_bytes:
    raise ValueError('AudioPart audio file must not be empty.')
  if len(raw_bytes) > _MAX_C_INT:
    raise ValueError(
        f'AudioPart audio bytes length ({len(raw_bytes)}) exceeds'
        f' max C int ({_MAX_C_INT}).'
    )
  buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
  part_c.type = _PartType.AUDIO_BYTES.value
  part_c.value.audio_bytes.bytes = ctypes.cast(buf, ctypes.c_void_p)
  part_c.value.audio_bytes.size = len(raw_bytes)
  return buf


class UniversalEmbedder:
  """Class that performs embedding extraction on multi-modal inputs."""

  _lib: serial_dispatcher.SerialDispatcher
  _handle: ctypes.c_void_p

  def __init__(
      self,
      lib: serial_dispatcher.SerialDispatcher,
      handle: ctypes.c_void_p,
  ) -> None:
    self._lib = lib
    self._embedder_handle = handle

  @classmethod
  def create_from_options(
      cls, options: UniversalEmbedderOptions
  ) -> 'UniversalEmbedder':
    """Creates the `UniversalEmbedder` object from options."""
    lib = mediapipe_c_bindings.load_shared_library(_CTYPES_SIGNATURES)
    ctypes_options = options.to_ctypes()
    embedder_handle = ctypes.c_void_p()
    lib.MpUniversalEmbedderCreate(
        ctypes.byref(ctypes_options), ctypes.byref(embedder_handle)
    )
    return UniversalEmbedder(lib=lib, handle=embedder_handle)

  def embed_text(self, text: str) -> UniversalEmbedderResult:
    """Extracts embedding from input text."""
    result_c = embedding_result_c_module.MpEmbeddingResultC()
    self._lib.MpUniversalEmbedderEmbedText(
        self._embedder_handle,
        text.encode('utf-8'),
        ctypes.byref(result_c),
    )
    result = embedding_result_module.EmbeddingResult.from_ctypes(result_c)
    self._lib.MpUniversalEmbedderCloseResult(ctypes.byref(result_c))
    return result

  def embed_image(self, image_bytes: bytes) -> UniversalEmbedderResult:
    """Extracts embedding from raw image bytes."""
    result_c = embedding_result_c_module.MpEmbeddingResultC()
    self._lib.MpUniversalEmbedderEmbedImage(
        self._embedder_handle,
        ctypes.c_char_p(image_bytes),
        len(image_bytes),
        ctypes.byref(result_c),
    )
    result = embedding_result_module.EmbeddingResult.from_ctypes(result_c)
    self._lib.MpUniversalEmbedderCloseResult(ctypes.byref(result_c))
    return result

  def embed_audio(self, audio_data: List[float]) -> UniversalEmbedderResult:
    """Extracts embedding from float audio samples."""
    result_c = embedding_result_c_module.MpEmbeddingResultC()
    audio_arr = (ctypes.c_float * len(audio_data))(*audio_data)
    self._lib.MpUniversalEmbedderEmbedAudio(
        self._embedder_handle,
        audio_arr,
        len(audio_data),
        ctypes.byref(result_c),
    )
    result = embedding_result_module.EmbeddingResult.from_ctypes(result_c)
    self._lib.MpUniversalEmbedderCloseResult(ctypes.byref(result_c))
    return result

  def embed_audio_bytes(self, audio_bytes: bytes) -> UniversalEmbedderResult:
    """Extracts embedding from encoded audio bytes (e.g. WAV, FLAC, MP3).

    Args:
      audio_bytes: Encoded audio stream bytes.

    Returns:
      An `EmbeddingResult` representing the audio embedding.

    Raises:
      ValueError: If `audio_bytes` is empty or exceeds `_MAX_C_INT` bytes.
      RuntimeError: If decoding or inference fails in the native layer.
    """
    if not audio_bytes:
      raise ValueError('audio_bytes must not be empty.')
    if len(audio_bytes) > _MAX_C_INT:
      raise ValueError(
          f'audio_bytes length ({len(audio_bytes)}) exceeds max C int'
          f' ({_MAX_C_INT}).'
      )
    result_c = embedding_result_c_module.MpEmbeddingResultC()
    buf = ctypes.create_string_buffer(audio_bytes, len(audio_bytes))
    self._lib.MpUniversalEmbedderEmbedAudioBytes(
        self._embedder_handle,
        ctypes.cast(buf, ctypes.c_void_p),
        len(audio_bytes),
        ctypes.byref(result_c),
    )
    try:
      return embedding_result_module.EmbeddingResult.from_ctypes(result_c)
    finally:
      self._lib.MpUniversalEmbedderCloseResult(ctypes.byref(result_c))

  def embed_content(
      self, parts: Sequence[Union[TextPart, ImagePart, AudioPart]]
  ) -> UniversalEmbedderResult:
    """Extracts a joint embedding from multimodal content parts.

    Args:
      parts: Sequence of multimodal content parts to embed together.

    Returns:
      An `EmbeddingResult` representing the joint embedding.

    Raises:
      ValueError: If `parts` or a part's payload is invalid, empty, or exceeds
        `_MAX_C_INT`.
      TypeError: If an element of `parts` is not a supported part type.
    """
    if len(parts) > _MAX_C_INT:
      raise ValueError(
          f'parts length ({len(parts)}) exceeds max C int ({_MAX_C_INT}).'
      )
    parts_arr = (_MpUniversalEmbedderPartC * len(parts))()
    refs = []
    for i, part in enumerate(parts):
      if isinstance(part, TextPart):
        encoded = part.text.encode('utf-8')
        refs.append(encoded)
        parts_arr[i].type = _PartType.TEXT.value
        parts_arr[i].value.text = encoded
      elif isinstance(part, ImagePart):
        img_bytes = part.image_bytes
        if img_bytes is None and part.file_path:
          with open(part.file_path, 'rb') as f:
            img_bytes = f.read()
        if img_bytes is None:
          raise ValueError('ImagePart requires `image_bytes` or `file_path`.')
        buf = ctypes.create_string_buffer(img_bytes, len(img_bytes))
        refs.append(buf)
        parts_arr[i].type = _PartType.IMAGE.value
        parts_arr[i].value.image.bytes = ctypes.cast(buf, ctypes.c_void_p)
        parts_arr[i].value.image.size = len(img_bytes)
      elif isinstance(part, AudioPart):
        refs.append(_populate_audio_part(part, parts_arr[i]))
      else:
        raise TypeError(f'Unsupported content part: {type(part)!r}')

    result_c = embedding_result_c_module.MpEmbeddingResultC()
    self._lib.MpUniversalEmbedderEmbedContent(
        self._embedder_handle,
        parts_arr,
        len(parts),
        ctypes.byref(result_c),
    )
    try:
      return embedding_result_module.EmbeddingResult.from_ctypes(result_c)
    finally:
      self._lib.MpUniversalEmbedderCloseResult(ctypes.byref(result_c))

  @classmethod
  def cosine_similarity(
      cls,
      u: embedding_result_module.Embedding,
      v: embedding_result_module.Embedding,
  ) -> float:
    """Utility function to compute cosine similarity between two embedding entries.

    May return an InvalidArgumentError if e.g. the feature vectors are
    of different types (quantized vs. float), have different sizes, or have a
    an L2-norm of 0.

    Args:
      u: An embedding entry.
      v: An embedding entry.

    Returns:
      The cosine similarity for the two embeddings.

    Raises:
      ValueError: May return an error if e.g. the feature vectors are of
        different types (quantized vs. float), have different sizes, or have
        an L2-norm of 0.
    """
    return cosine_similarity.cosine_similarity(u, v)

  def close(self) -> None:
    """Shuts down and releases the UniversalEmbedder."""
    if not self._embedder_handle:
      return
    # The C library frees the task even if it fails to close, so the handle
    # must not be used again.
    handle = self._embedder_handle
    self._embedder_handle = None
    try:
      self._lib.MpUniversalEmbedderClose(handle)
    finally:
      self._lib.close()

  def __enter__(self) -> 'UniversalEmbedder':
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self.close()

  def __del__(self) -> None:
    self.close()
