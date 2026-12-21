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
"""Tests for RectF conversion between Python and C."""

from absl.testing import absltest

from mediapipe.tasks.python.components.containers import rect as rect_lib
from mediapipe.tasks.python.components.containers import rect_c as rect_c_lib


class RectFTest(absltest.TestCase):

  def test_create_from_ctypes_succeeds(self):
    c_rect = rect_c_lib.MpRectFC(left=0.125, top=0.25, bottom=0.75, right=0.5)

    rect = rect_lib.RectF.from_ctypes(c_rect)

    self.assertEqual(
        rect, rect_lib.RectF(left=0.125, top=0.25, bottom=0.75, right=0.5)
    )

  def test_to_ctypes_round_trips_through_from_ctypes(self):
    rect = rect_lib.RectF(left=0.125, top=0.25, bottom=0.75, right=0.5)

    self.assertEqual(rect_lib.RectF.from_ctypes(rect.to_ctypes()), rect)


if __name__ == '__main__':
  absltest.main()
