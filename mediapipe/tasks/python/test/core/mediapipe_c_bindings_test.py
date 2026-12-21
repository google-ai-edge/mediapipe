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
"""Tests for MediaPipe Tasks Python C library loading."""

import contextlib
import ctypes
import ntpath
import os
from typing import Any, Optional
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from mediapipe.tasks.python.core import mediapipe_c_bindings

_WIN_LIB_PATH = r'C:\Pkg\MediaPipe\tasks\c\libmediapipe.dll'
_WIN_DLL_DIR = r'C:\Pkg\MediaPipe\tasks\c'
_WIN_NORM_DLL_DIR = r'c:\pkg\mediapipe\tasks\c'


class MediapipeCBindingsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._orig_shared_lib = mediapipe_c_bindings._shared_lib
    self._orig_dll_dirs = dict(mediapipe_c_bindings._dll_dirs)
    mediapipe_c_bindings._shared_lib = None
    mediapipe_c_bindings._dll_dirs.clear()
    self.addCleanup(self._restore_globals)

  def _restore_globals(self):
    mediapipe_c_bindings._shared_lib = self._orig_shared_lib
    mediapipe_c_bindings._dll_dirs.clear()
    mediapipe_c_bindings._dll_dirs.update(self._orig_dll_dirs)

  def _patch_windows_env(
      self,
      stack: contextlib.ExitStack,
      initial_path: Optional[str],
      add_dll_directory: Any,
  ) -> None:
    stack.enter_context(mock.patch.object(os, 'name', 'nt'))
    stack.enter_context(mock.patch.object(os, 'path', ntpath))
    stack.enter_context(mock.patch.object(os, 'pathsep', ';'))
    stack.enter_context(
        mock.patch.object(
            os, 'add_dll_directory', add_dll_directory, create=True
        )
    )
    stack.enter_context(mock.patch.dict(os.environ, {}, clear=False))
    if initial_path is None:
      os.environ.pop('PATH', None)
    else:
      os.environ['PATH'] = initial_path

  def test_register_windows_dll_dir_noop_on_posix(self):
    fake_add = mock.MagicMock()
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(os, 'name', 'posix'))
      stack.enter_context(
          mock.patch.object(os, 'add_dll_directory', fake_add, create=True)
      )
      stack.enter_context(
          mock.patch.dict(os.environ, {'PATH': '/usr/bin'}, clear=False)
      )
      mediapipe_c_bindings._register_windows_dll_dir('/pkg/c/libmediapipe.so')
      fake_add.assert_not_called()
      self.assertEmpty(mediapipe_c_bindings._dll_dirs)
      self.assertEqual(os.environ['PATH'], '/usr/bin')

  @parameterized.named_parameters(
      (
          'prepends_to_existing_path',
          r'C:\existing\bin',
          rf'{_WIN_DLL_DIR};C:\existing\bin',
      ),
      (
          'handles_empty_path',
          '',
          _WIN_DLL_DIR,
      ),
      (
          'handles_unset_path',
          None,
          _WIN_DLL_DIR,
      ),
      (
          'skips_case_insensitive_duplicate',
          _WIN_DLL_DIR.upper(),
          _WIN_DLL_DIR.upper(),
      ),
      (
          'skips_trailing_backslash_and_slash_duplicate',
          r'c:/pkg/mediapipe/tasks/c\;C:\other',
          r'c:/pkg/mediapipe/tasks/c\;C:\other',
      ),
      (
          'filters_empty_segments',
          r';C:\existing\bin;;',
          rf'{_WIN_DLL_DIR};C:\existing\bin',
      ),
  )
  def test_register_windows_dll_dir_updates_path(
      self, initial_path, expected_path
  ):
    dll_cookie = object()
    fake_add = mock.MagicMock(return_value=dll_cookie)
    with contextlib.ExitStack() as stack:
      self._patch_windows_env(stack, initial_path, fake_add)
      mediapipe_c_bindings._register_windows_dll_dir(_WIN_LIB_PATH)
      fake_add.assert_called_once_with(_WIN_DLL_DIR)
      self.assertEqual(
          mediapipe_c_bindings._dll_dirs, {_WIN_NORM_DLL_DIR: dll_cookie}
      )
      self.assertEqual(os.environ['PATH'], expected_path)

  def test_register_windows_dll_dir_idempotent_on_retry(self):
    dll_cookie = object()
    fake_add = mock.MagicMock(return_value=dll_cookie)
    with contextlib.ExitStack() as stack:
      self._patch_windows_env(stack, r'C:\existing\bin', fake_add)
      mediapipe_c_bindings._register_windows_dll_dir(_WIN_LIB_PATH)
      mediapipe_c_bindings._register_windows_dll_dir(_WIN_LIB_PATH.upper())
      fake_add.assert_called_once_with(_WIN_DLL_DIR)
      self.assertEqual(
          mediapipe_c_bindings._dll_dirs, {_WIN_NORM_DLL_DIR: dll_cookie}
      )
      self.assertEqual(os.environ['PATH'], rf'{_WIN_DLL_DIR};C:\existing\bin')

  def test_register_windows_dll_dir_without_add_dll_directory(self):
    with contextlib.ExitStack() as stack:
      self._patch_windows_env(stack, r'C:\existing\bin', None)
      mediapipe_c_bindings._register_windows_dll_dir(_WIN_LIB_PATH)
      self.assertEmpty(mediapipe_c_bindings._dll_dirs)
      self.assertEqual(os.environ['PATH'], rf'{_WIN_DLL_DIR};C:\existing\bin')

  def test_load_raw_library_registers_dll_dir_before_cdll_on_windows(self):
    call_order = []
    fake_lib = mock.MagicMock()

    def record_add_dll_dir(directory):
      call_order.append(('add_dll_directory', directory))
      return 'cookie'

    def record_cdll(path):
      call_order.append(('CDLL', path))
      return fake_lib

    with contextlib.ExitStack() as stack:
      self._patch_windows_env(
          stack, r'C:\existing', mock.MagicMock(side_effect=record_add_dll_dir)
      )
      resolve_mock = stack.enter_context(
          mock.patch.object(
              mediapipe_c_bindings,
              '_resolve_library_path',
              return_value=_WIN_LIB_PATH,
          )
      )
      stack.enter_context(
          mock.patch.object(ctypes, 'CDLL', side_effect=record_cdll)
      )
      loaded = mediapipe_c_bindings.load_raw_library()
      self.assertIs(loaded, fake_lib)
      resolve_mock.assert_called_once_with('libmediapipe.dll')
      self.assertEqual(
          call_order,
          [('add_dll_directory', _WIN_DLL_DIR), ('CDLL', _WIN_LIB_PATH)],
      )
      self.assertEqual(os.environ['PATH'], rf'{_WIN_DLL_DIR};C:\existing')


if __name__ == '__main__':
  absltest.main()
