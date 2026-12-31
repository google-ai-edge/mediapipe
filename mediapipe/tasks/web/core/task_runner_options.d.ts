/**
 * Copyright 2022 The MediaPipe Authors.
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

// Placeholder for internal dependency on trusted resource url
import {CrossOriginStorageScope} from '../../../web/graph_runner/cross_origin_storage_types';

/** Options to configure MediaPipe model loading and processing. */
export declare interface BaseOptions {
  /**
   * The model path to the model asset file. Only one of `modelAssetPath` or
   * `modelAssetBuffer` can be set.
   */
  modelAssetPath?: string | undefined;

  /**
   * A buffer or stream reader containing the model asset. Only one of
   * `modelAssetPath` or `modelAssetBuffer` can be set.
   */
  modelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader | undefined;

  /**
   * The SHA-256 of the file at `modelAssetPath` as 64 hexadecimal characters.
   * Identifies the file in Cross-Origin Storage and is checked only where
   * Cross-Origin Storage is used.
   *
   * Experimental: Cross-Origin Storage is an evolving browser API.
   */
  modelAssetSha256?: string | undefined;

  /**
   * Shares the model through Cross-Origin Storage with the given scope. With
   * `modelAssetPath`, requires `modelAssetSha256`. Unset and `false` both mean
   * off.
   *
   * Experimental: Cross-Origin Storage is an evolving browser API.
   */
  crossOriginStorage?: CrossOriginStorageScope | false | undefined;

  /**
   * Overrides the default backend to use for the provided model. Note that
   * vision tasks still use WebGL for image pre- and post-processing when
   * `delegate` is 'CPU', so a WebGL context must be available either way.
   */
  delegate?: 'CPU' | 'GPU' | undefined;
}

/** Options to configure MediaPipe Tasks in general. */
export declare interface TaskRunnerOptions {
  /** Options to configure the loading of the model assets. */
  baseOptions?: BaseOptions;
}
