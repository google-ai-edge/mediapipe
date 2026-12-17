# Copyright 2025 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for AudioData conversion between Python and C."""

import ctypes
import os

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from scipy.io import wavfile

from mediapipe.tasks.python.components.containers import audio_data as audio_data_lib
from mediapipe.tasks.python.components.containers import audio_data_c as audio_data_c_lib
from mediapipe.tasks.python.test import test_utils

_AudioData = audio_data_lib.AudioData
_AudioDataC = audio_data_c_lib.MpAudioDataC
_AudioDataFormat = audio_data_lib.AudioDataFormat

_TEST_DATA_DIR = 'mediapipe/tasks/testdata/audio'
_WAV_FILE = 'speech_16000_hz_mono.wav'
_NUM_CHANNELS = 1
_SAMPLE_RATE = 16000
_BUFFER_LEN = 68360


class AudioDataTest(parameterized.TestCase):

  def _read_test_file(self) -> np.ndarray:
    """Reads the test file and returns the audio data as a NumPy array."""
    _, buffer = wavfile.read(
        test_utils.get_test_data_path(os.path.join(_TEST_DATA_DIR, _WAV_FILE))
    )
    return buffer.astype(np.float32) / np.iinfo(np.int16).max

  def _create_audio_data_from_ctypes(
      self, audio_data_c: _AudioDataC
  ) -> _AudioData:
    """Creates an `AudioData` object from a ctypes audio data object."""
    sample_rate = audio_data_c.sample_rate
    buffer = np.ctypeslib.as_array(
        audio_data_c.audio_data, shape=(audio_data_c.audio_data_size,)
    )
    return _AudioData.create_from_array(buffer, sample_rate)

  def _assert_matches_file_properties(
      self, audio_data: _AudioData, expected_buffer: np.ndarray | None = None
  ):
    """Asserts that the audio data matches the properties of the test file."""
    self.assertEqual(audio_data.audio_format.num_channels, _NUM_CHANNELS)
    self.assertEqual(audio_data.audio_format.sample_rate, _SAMPLE_RATE)
    self.assertLen(audio_data.buffer, _BUFFER_LEN)
    if expected_buffer is not None:
      self.assertTrue(np.array_equal(audio_data.buffer, expected_buffer))

  def test_create_from_array_succeeds(self):
    buffer = self._read_test_file()
    audio_data = _AudioData.create_from_array(buffer, _SAMPLE_RATE)
    self._assert_matches_file_properties(audio_data)

  def test_create_from_ctypes_succeeds(self):
    buffer = self._read_test_file()

    audio_data_c_obj = _AudioDataC(
        num_channels=_NUM_CHANNELS,
        sample_rate=_SAMPLE_RATE,
        audio_data=buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        audio_data_size=buffer.size,
    )
    audio_data_py = self._create_audio_data_from_ctypes(audio_data_c_obj)

    self._assert_matches_file_properties(audio_data_py, expected_buffer=buffer)

  def test_roundtrip_conversion_keeps_data_and_format(self):
    buffer = self._read_test_file()
    audio_data = _AudioData.create_from_array(buffer, _SAMPLE_RATE)

    audio_data_c = audio_data.to_ctypes()
    audio_data_py = self._create_audio_data_from_ctypes(audio_data_c)

    self._assert_matches_file_properties(
        audio_data_py, expected_buffer=audio_data.buffer
    )

  def test_load_from_array_partial_from_longer_source_2d(self):
    audio_data = _AudioData(
        buffer_length=10, audio_format=_AudioDataFormat(num_channels=2)
    )
    src = np.arange(40, dtype=np.float32).reshape(20, 2)

    audio_data.load_from_array(src, offset=0, size=5)
    expected = np.vstack([np.zeros((5, 2), dtype=np.float32), src[:5]])
    np.testing.assert_array_equal(audio_data.buffer, expected)

    audio_data.load_from_array(src, offset=5, size=3)
    expected = np.vstack([np.zeros((2, 2), dtype=np.float32), src[:8]])
    np.testing.assert_array_equal(audio_data.buffer, expected)

  def test_load_from_array_partial_from_longer_source_1d_mono(self):
    audio_data = _AudioData(buffer_length=10)
    src = np.arange(20, dtype=np.float32)

    audio_data.load_from_array(src, offset=0, size=5)
    expected = np.concatenate(
        [np.zeros(5, dtype=np.float32), src[:5]]
    )[:, np.newaxis]
    np.testing.assert_array_equal(audio_data.buffer, expected)

  def test_load_from_array_full_1d_then_partial_loads(self):
    audio_data = _AudioData(buffer_length=5)
    src_1d = np.arange(10, dtype=np.float32)
    src_2d = np.arange(10, 15, dtype=np.float32).reshape(5, 1)

    audio_data.load_from_array(src_1d, offset=0, size=5)
    np.testing.assert_array_equal(audio_data.buffer, src_1d[:5])

    audio_data.load_from_array(src_1d, offset=5, size=2)
    np.testing.assert_array_equal(audio_data.buffer, src_1d[2:7])

    audio_data.load_from_array(src_2d, offset=1, size=2)
    expected = np.array([4, 5, 6, 11, 12], dtype=np.float32)
    np.testing.assert_array_equal(audio_data.buffer, expected)

  def test_load_from_array_offset_with_default_size(self):
    audio_data = _AudioData(buffer_length=10)
    src = np.arange(20, dtype=np.float32).reshape(20, 1)

    audio_data.load_from_array(src, offset=15, size=-1)
    expected = np.vstack([np.zeros((5, 1), dtype=np.float32), src[15:20]])
    np.testing.assert_array_equal(audio_data.buffer, expected)

  def test_load_from_array_size_larger_than_buffer(self):
    audio_data = _AudioData(buffer_length=10)
    src = np.arange(20, dtype=np.float32).reshape(20, 1)

    audio_data.load_from_array(src, offset=2, size=15)
    np.testing.assert_array_equal(audio_data.buffer, src[7:17])

  def test_load_from_array_size_equals_buffer(self):
    audio_data = _AudioData(buffer_length=10)
    src = np.arange(20, dtype=np.float32).reshape(20, 1)

    audio_data.load_from_array(src, offset=4, size=10)
    np.testing.assert_array_equal(audio_data.buffer, src[4:14])

  def test_load_from_array_size_zero_is_noop(self):
    audio_data = _AudioData(buffer_length=5)
    initial = np.arange(5, dtype=np.float32).reshape(5, 1)
    audio_data.load_from_array(initial)

    src = np.arange(10, 20, dtype=np.float32).reshape(10, 1)
    audio_data.load_from_array(src, offset=0, size=0)
    np.testing.assert_array_equal(audio_data.buffer, initial)

    audio_data.load_from_array(src, offset=len(src), size=-1)
    np.testing.assert_array_equal(audio_data.buffer, initial)

  def test_load_from_array_empty_src(self):
    audio_data = _AudioData(buffer_length=5)
    initial = np.arange(5, dtype=np.float32).reshape(5, 1)
    audio_data.load_from_array(initial)

    empty_src = np.zeros((0, 1), dtype=np.float32)
    audio_data.load_from_array(empty_src, offset=0, size=-1)
    np.testing.assert_array_equal(audio_data.buffer, initial)

    with self.assertRaises(ValueError):
      audio_data.load_from_array(empty_src, offset=0, size=1)

  def test_load_from_array_zero_length_buffer(self):
    audio_data = _AudioData(buffer_length=0)
    src = np.arange(10, dtype=np.float32).reshape(10, 1)

    audio_data.load_from_array(src, offset=0, size=5)
    self.assertEqual(audio_data.buffer.shape, (0, 1))

  @parameterized.named_parameters(
      ('negative_offset', -1, 5),
      ('offset_exceeds_len_with_default_size', 21, -1),
      ('offset_exceeds_len_with_zero_size', 21, 0),
      ('offset_plus_size_exceeds_len', 15, 10),
  )
  def test_load_from_array_invalid_range_raises(self, offset: int, size: int):
    audio_data = _AudioData(buffer_length=10)
    src = np.arange(20, dtype=np.float32).reshape(20, 1)

    with self.assertRaises(ValueError):
      audio_data.load_from_array(src, offset=offset, size=size)

  def test_load_from_array_preserves_float32_and_c_contiguous(self):
    audio_data = _AudioData(
        buffer_length=5,
        audio_format=_AudioDataFormat(
            num_channels=2, sample_rate=_SAMPLE_RATE
        ),
    )
    # Non-float32, Fortran-ordered (non-C-contiguous) source array.
    src = np.asfortranarray(np.arange(20, dtype=np.int16).reshape(10, 2))

    audio_data.load_from_array(src, offset=2, size=6)
    self.assertEqual(audio_data.buffer.dtype, np.float32)
    self.assertTrue(audio_data.buffer.flags['C_CONTIGUOUS'])
    np.testing.assert_array_equal(
        audio_data.buffer, src[3:8].astype(np.float32)
    )

    audio_data_c = audio_data.to_ctypes()
    self.assertEqual(audio_data_c.audio_data_size, 10)
    raw = np.ctypeslib.as_array(audio_data_c.audio_data, shape=(5, 2))
    np.testing.assert_array_equal(raw, src[3:8].astype(np.float32))


if __name__ == '__main__':
  absltest.main()
