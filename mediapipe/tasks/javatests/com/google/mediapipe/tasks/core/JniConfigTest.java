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

import static com.google.common.truth.Truth.assertThat;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link JniConfig} and {@link JniConfigContract}. */
@RunWith(JUnit4.class)
public final class JniConfigTest {

  @Test
  public void defaultJniConfig_returnsExpectedLibraryNames() {
    assertThat(JniConfig.INSTANCE.getVisionJniLib()).isEqualTo("mediapipe_tasks_jni");
    assertThat(JniConfig.INSTANCE.getAudioJniLib()).isEqualTo("mediapipe_tasks_audio_jni");
  }

  @Test
  public void jniConfigContract_defaultAudioMethodsMatchStandardLibraries() {
    JniConfigContract minimalConfig =
        new JniConfigContract() {
          @Override
          public String getVisionJniLib() {
            return "custom_vision_jni";
          }
        };

    assertThat(minimalConfig.getAudioJniLib()).isEqualTo("mediapipe_tasks_audio_jni");
  }
}
