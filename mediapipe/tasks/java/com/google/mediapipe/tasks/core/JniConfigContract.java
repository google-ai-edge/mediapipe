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

package com.google.mediapipe.tasks.core;

/**
 * Contract interface defining runtime JNI library getters for MediaPipe Tasks.
 *
 * <p>Implemented by {@link JniConfig} to enforce a compile-time contract across variants.
 */
public interface JniConfigContract {
  /** Returns the JNI library name for Vision tasks. */
  String getVisionJniLib();

  /**
   * Returns the JNI library name for Audio tasks (e.g. AudioTranscriber, TextToSpeech).
   *
   * <p>Client {@link JniConfig} implementations that bundle {@code *_no_native} audio targets into
   * a unified shared library must override this method; otherwise native loading falls back to
   * {@code "mediapipe_tasks_audio_jni"} and fails at runtime with {@link UnsatisfiedLinkError}.
   */
  default String getAudioJniLib() {
    return "mediapipe_tasks_audio_jni";
  }
}
