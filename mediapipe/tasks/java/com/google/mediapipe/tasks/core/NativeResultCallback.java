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

import androidx.annotation.Keep;

/**
 * Receives the results of a task that delivers them asynchronously, such as an audio task in the
 * audio stream mode or a vision task in the live stream mode.
 *
 * <p>This interface is internal to MediaPipe Tasks. A task passes an implementation to its native
 * create method, and the task's JNI code calls it from the result callback of the C API. The
 * implementation converts the native result with the same native getters as the synchronous API and
 * then invokes the listeners that the user set in the task options.
 *
 * <p>Callbacks may be invoked on arbitrary native worker threads managed by the task, so
 * implementations must be thread-safe. Unchecked exceptions thrown from {@link #onResult} or {@link
 * #onError} are logged and cleared in native code and are not propagated to Java callers.
 *
 * <p>Native code looks the two methods up by name and signature, so they must not be renamed.
 *
 * @hide
 */
@Keep
public interface NativeResultCallback {
  /**
   * Called when a result is available. The pointers are only valid during the call, and native code
   * keeps their ownership: the implementation must not release them.
   *
   * @param nativeResult a pointer to the result struct that the task's C API passes to its result
   *     callback.
   * @param nativeImage a pointer to the {@code MpImage} that the result belongs to, or 0 if the
   *     task's result callback has no image.
   * @param timestampMs the timestamp that the task's result callback reports, or 0 if it has none.
   */
  // Matches the C API result callback signature, which passes raw int64_t millisecond timestamps
  // directly across JNI without per-frame object allocation.
  @SuppressWarnings("GoodTime-ApiWithNumericTimeUnit")
  void onResult(long nativeResult, long nativeImage, long timestampMs);

  /**
   * Called when the task failed to produce a result.
   *
   * @param status the {@code MpStatus} of the C API, which is a valid status code for {@link
   *     com.google.mediapipe.framework.MediaPipeException}.
   * @param message a description of the error.
   */
  void onError(int status, String message);
}
