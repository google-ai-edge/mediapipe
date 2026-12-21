/**
 * Copyright 2026 The MediaPipe Authors.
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
import {CrossOriginStorageScope} from '../../../../web/graph_runner/cross_origin_storage_types';

/** Backend an encoder runs on. */
export type UniversalEmbedderDelegate = 'CPU' | 'GPU';

/** Options for configuring the model asset and hardware accelerator. */
export declare interface UniversalEmbedderBaseOptions {
  /** The model asset buffer containing the .litertlm file. */
  modelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader;
  /** The path to the model asset file. */
  modelAssetPath?: string | string;
  /**
   * The SHA-256 of the file at `modelAssetPath` as 64 hexadecimal characters.
   * Identifies the file in Cross-Origin Storage and is checked only where
   * Cross-Origin Storage is used.
   *
   * Experimental: Cross-Origin Storage is an evolving browser API.
   */
  modelAssetSha256?: string;
  /**
   * Shares the model through Cross-Origin Storage with the given scope. With
   * `modelAssetPath`, requires `modelAssetSha256`. Unset and `false` both mean
   * off.
   *
   * Experimental: Cross-Origin Storage is an evolving browser API.
   */
  crossOriginStorage?: CrossOriginStorageScope | false;
  /**
   * The default backend for all encoders. Defaults to 'GPU' (WebGPU). Can be
   * overridden per encoder with `textDelegate`, `visionDelegate`, and
   * `audioDelegate` on `UniversalEmbedderOptions`. When no encoder runs on
   * GPU, no WebGPU device is created and `device` is ignored.
   */
  delegate?: UniversalEmbedderDelegate;
  /**
   * An optional pre-created GPUDevice to use for GPU inference. Ignored when no
   * encoder runs on GPU.
   */
  device?: GPUDevice;
}

import {
  AudioBytesPart,
  AudioDataPart,
  AudioPart,
  ContentPart,
  EmbeddingProvider,
  ImagePart,
  TextPart,
} from '../../../../tasks/web/core/embedding_provider';

export type {
  AudioBytesPart,
  AudioDataPart,
  AudioPart,
  ContentPart,
  EmbeddingProvider,
  ImagePart,
  TextPart,
};

/**
 * Options for sample-rate- and channel-aware PCM audio embedding.
 * When provided to `UniversalEmbedder.embedAudio`, interleaved PCM float
 * samples are downmixed to mono and resampled to the model's expected sample
 * rate automatically.
 */
export declare interface EmbedAudioOptions {
  /** Sample rate of the input PCM samples in Hz (within [1000, 384000]). */
  sampleRateHz: number;
  /** Number of interleaved audio channels (within [1, 32]). Defaults to 1. */
  numChannels?: number;
}

/** Activation data type for model execution. */
export type ActivationDataType = 'FLOAT32' | 'FLOAT16' | 'INT16' | 'INT8';

/** Options to configure the MediaPipe Universal Embedder Task. */
export declare interface UniversalEmbedderOptions {
  /** Base options specifying the model asset and WebGPU device. */
  baseOptions: UniversalEmbedderBaseOptions;
  /**
   * Optional backend for the text encoder. Defaults to
   * `baseOptions.delegate`.
   */
  textDelegate?: UniversalEmbedderDelegate;
  /**
   * Optional backend for the vision encoder. Defaults to
   * `baseOptions.delegate`.
   */
  visionDelegate?: UniversalEmbedderDelegate;
  /**
   * Optional backend for the audio encoder. Defaults to
   * `baseOptions.delegate`.
   */
  audioDelegate?: UniversalEmbedderDelegate;
  /** Whether to L2-normalize the output embedding vector. Defaults to true. */
  l2Normalize?: boolean;
  /** Optional maximum sequence length (in tokens) for text encoder signatures. */
  maxInputLength?: number;
  /** Optional vision tokens per image for vision encoder signatures. */
  visionTokensPerImage?: number;
  /** Optional activation data type for model execution. */
  activationDataType?: ActivationDataType;
}
