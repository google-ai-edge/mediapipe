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

import {Embedding} from '../../../../tasks/web/components/containers/embedding_result';
import {computeCosineSimilarity} from '../../../../tasks/web/components/utils/cosine_similarity';
import {AsyncMutex} from '../../../../tasks/web/core/async_mutex';
import {FilesetResolver} from '../../../../tasks/web/core/fileset_resolver';
import {unpackOptionalFileset} from '../../../../tasks/web/core/fileset_utils';
import {TaskLogger} from '../../../../tasks/web/core/task_logger';
import {createTasksLogger} from '../../../../tasks/web/core/task_logger_factory';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {streamToUint8Array} from '../../../../tasks/web/genai/llm_inference/model_loading_utils';
import {getMediapipeApiKey} from '../../../../tasks/web/retrieval/logging_utils';
import {
  fetchBytesWithCrossOriginStorage,
  validateModelCrossOriginStorageOptions,
} from '../../../../web/graph_runner/cross_origin_storage';
import {
  createMediaPipeLib,
  FileLocator,
  WasmModule,
} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url

import type {
  ActivationDataType,
  ContentPart,
  UniversalEmbedderDelegate as Delegate,
  EmbedAudioOptions,
  EmbeddingProvider,
  UniversalEmbedderBaseOptions,
  UniversalEmbedderOptions,
} from './universal_embedder_options';
import type {UniversalEmbedderResult} from './universal_embedder_result';

export type {
  ActivationDataType,
  AudioBytesPart,
  AudioDataPart,
  AudioPart,
  ContentPart,
  EmbedAudioOptions,
  EmbeddingProvider,
  ImagePart,
  TextPart,
  UniversalEmbedderDelegate,
  UniversalEmbedderOptions,
} from './universal_embedder_options';
export type {
  Embedding,
  UniversalEmbedderResult,
} from './universal_embedder_result';

/**
 * Maps the user-provided ActivationDataType to the corresponding numeric code
 * expected by the C++ UniversalEmbedder API. Returns 0 if undefined.
 */
function parseActivationDataType(type?: ActivationDataType): number {
  if (type === undefined) {
    return 0;
  }
  switch (type) {
    case 'FLOAT32':
      return 1;
    case 'FLOAT16':
      return 2;
    case 'INT16':
      return 3;
    case 'INT8':
      return 4;
    default:
      throw new Error(`Unsupported activation data type: ${type}`);
  }
}

/**
 * Numeric delegate codes expected by the C++ `CreateUniversalEmbedder` API.
 * They match `mediapipe::tasks::core::BaseOptions::Delegate` and must stay in
 * sync with `universal_embedder_api.cc`.
 */
const DELEGATE_CPU = 0;
const DELEGATE_GPU = 1;

/** Backend for each encoder after applying `baseOptions.delegate` defaults. */
interface ResolvedDelegates {
  text: Delegate;
  vision: Delegate;
  audio: Delegate;
}

/** Validates a delegate value, which may come from untyped JS callers. */
function parseDelegate(delegate: Delegate): Delegate {
  if (delegate !== 'CPU' && delegate !== 'GPU') {
    throw new Error(`Unsupported delegate: ${delegate}`);
  }
  return delegate;
}

/**
 * Resolves the per-encoder delegates: each of `textDelegate`,
 * `visionDelegate`, and `audioDelegate` falls back to `baseOptions.delegate`,
 * which itself defaults to 'GPU'.
 */
function resolveDelegates(
  options: UniversalEmbedderOptions,
): ResolvedDelegates {
  const base = parseDelegate(options.baseOptions.delegate ?? 'GPU');
  return {
    text: parseDelegate(options.textDelegate ?? base),
    vision: parseDelegate(options.visionDelegate ?? base),
    audio: parseDelegate(options.audioDelegate ?? base),
  };
}

/** Returns true if any encoder runs on GPU and thus needs a WebGPU device. */
function usesGpu(delegates: ResolvedDelegates): boolean {
  return (
    delegates.text === 'GPU' ||
    delegates.vision === 'GPU' ||
    delegates.audio === 'GPU'
  );
}

/** Maps a delegate to the numeric code expected by the C++ API. */
function toDelegateCode(delegate: Delegate): number {
  switch (delegate) {
    case 'CPU':
      return DELEGATE_CPU;
    case 'GPU':
      return DELEGATE_GPU;
    default:
      throw new Error(`Unsupported delegate: ${delegate}`);
  }
}

/** Validates model asset and Cross-Origin Storage options. */
function validateBaseOptions(baseOptions: UniversalEmbedderBaseOptions) {
  if (baseOptions?.modelAssetBuffer && baseOptions?.modelAssetPath) {
    throw new Error(
      'Cannot set both baseOptions.modelAssetPath and baseOptions.modelAssetBuffer',
    );
  }
  return validateModelCrossOriginStorageOptions(baseOptions);
}

/**
 * Declarations for the native UniversalEmbedder WebAssembly module.
 *
 * Using `declare interface` instructs Tsickle to generate Closure Compiler
 * externs, preventing properties from being renamed by ADVANCED_OPTIMIZATIONS.
 */
// Exposes raw WebAssembly symbol exports that match C++ EMSCRIPTEN_BINDINGS.
// tslint:disable:name-casing
/* eslint-disable @typescript-eslint/naming-convention */
export declare interface UniversalEmbedderWasmModule extends WasmModule {
  preinitializedWebGPUDevice?: GPUDevice;
  createUniversalEmbedder(
    modelPath: string,
    l2Normalize: boolean,
    maxInputLength: number,
    visionTokensPerImage: number,
    activationDataType: number,
    textDelegate: number,
    visionDelegate: number,
    audioDelegate: number,
  ): Promise<number>;
  universalEmbedder_embedText(
    handle: number,
    text: string,
  ): Promise<Float32Array>;
  universalEmbedder_embedImage(
    handle: number,
    imageBytes: Uint8Array | string,
  ): Promise<Float32Array>;
  universalEmbedder_embedAudio(
    handle: number,
    audioSamples: number[] | Float32Array,
    sampleRateHz: number | undefined,
    numChannels: number | undefined,
  ): Promise<Float32Array>;
  universalEmbedder_embedAudioBytes(
    handle: number,
    audioBytes: Uint8Array | string,
  ): Promise<Float32Array>;
  universalEmbedder_createContentBuilder(): number;
  universalEmbedder_builderAddText(builderHandle: number, text: string): void;
  universalEmbedder_builderAddImage(
    builderHandle: number,
    imageBytes: Uint8Array | string,
  ): void;
  universalEmbedder_builderAddAudio(
    builderHandle: number,
    audioSamples: number[] | Float32Array,
  ): void;
  universalEmbedder_builderAddAudioBytes(
    builderHandle: number,
    audioBytes: Uint8Array | string,
  ): void;
  universalEmbedder_executeEmbedContent(
    handle: number,
    builderHandle: number,
  ): Promise<Float32Array>;
  universalEmbedder_freeContentBuilder(builderHandle: number): void;
  universalEmbedder_close(handle: number): Promise<void> | void;
}

/**
 * UniversalEmbedder performs multimodal embedding extraction directly
 * using LiteRT LM.
 */
export class UniversalEmbedder {
  // Tracks number of instances and used to maintain dedicated per instance
  // model files in the virtual file system.
  private static instanceCounter = 0;
  private isClosed = false;
  private nativeHandle = 0;
  private delegates: ResolvedDelegates = {
    text: 'GPU',
    vision: 'GPU',
    audio: 'GPU',
  };
  private readonly mutex = new AsyncMutex();
  private logger?: TaskLogger;
  private loggerTimestamp = 0;

  /**
   * Initializes the Wasm runtime using the default Retrieval fileset and
   * creates a new UniversalEmbedder instance.
   */
  static createFromOptions(
    options: UniversalEmbedderOptions,
  ): Promise<UniversalEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a new UniversalEmbedder instance.
   */
  static createFromOptions(
    wasmFileset: WasmFileset,
    options: UniversalEmbedderOptions,
  ): Promise<UniversalEmbedder>;
  /** @export */
  static async createFromOptions(
    wasmFilesetOrOptions: WasmFileset | UniversalEmbedderOptions,
    options?: UniversalEmbedderOptions,
  ): Promise<UniversalEmbedder> {
    const {fileset, value: resolvedOptions} = unpackOptionalFileset(
      wasmFilesetOrOptions,
      options,
    );
    validateBaseOptions(resolvedOptions.baseOptions);

    // Create the WebGPU device up front only when an encoder runs on GPU and
    // the caller did not provide one; `initialize()` owns the final
    // device/delegate resolution.
    let device = resolvedOptions.baseOptions.device;
    if (!device && usesGpu(resolveDelegates(resolvedOptions))) {
      device = await UniversalEmbedder.createWebGpuDevice();
    }

    const resolvedFileset =
      fileset ?? (await FilesetResolver.forRetrievalTasks());
    const fileLocator: FileLocator = {
      locateFile(file: string): string {
        if (file.endsWith('.wasm')) {
          return resolvedFileset.wasmBinaryPath.toString();
        }
        return file;
      },
      ...(resolvedFileset.crossOriginStorage !== undefined
        ? {crossOriginStorage: resolvedFileset.crossOriginStorage}
        : {}),
    };

    const instance = await createMediaPipeLib(
      UniversalEmbedder,
      resolvedFileset.wasmLoaderPath,
      resolvedFileset.assetLoaderPath,
      /* glCanvas= */ null,
      fileLocator,
    );

    await instance.initialize(resolvedOptions, device);
    return instance;
  }

  /**
   * Creates a WebGPU device for GPU-accelerated universal multimodal embedding.
   * @export
   */
  static async createWebGpuDevice(): Promise<GPUDevice> {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is not supported on this platform.');
    }
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      throw new Error('No appropriate WebGPU adapter found.');
    }
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('subgroups' as GPUFeatureName)) {
      requiredFeatures.push('subgroups' as GPUFeatureName);
    }
    if (adapter.features.has('shader-f16' as GPUFeatureName)) {
      requiredFeatures.push('shader-f16' as GPUFeatureName);
    }
    const device = await adapter.requestDevice({
      requiredFeatures,
    });
    // Emscripten / LiteRT WebGPU backends read device.adapterInfo for shader
    // tuning. Populate it from adapter.info if missing on this platform.
    if (!device.adapterInfo && adapter.info) {
      try {
        Object.defineProperty(device, 'adapterInfo', {
          value: adapter.info,
          writable: true,
          configurable: true,
        });
      } catch {
        // Silently ignore if the property is not configurable or already
        // defined.
      }
    }
    return device;
  }

  /**
   * Initializes the Wasm runtime using the default Retrieval fileset and
   * creates a UniversalEmbedder from a model buffer.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<UniversalEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a UniversalEmbedder from a model buffer.
   */
  static createFromModelBuffer(
    wasmFileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<UniversalEmbedder>;
  /** @export */
  static createFromModelBuffer(
    wasmFilesetOrBuffer:
      | WasmFileset
      | Uint8Array
      | ReadableStreamDefaultReader,
    modelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<UniversalEmbedder> {
    const {fileset, value} = unpackOptionalFileset(
      wasmFilesetOrBuffer,
      modelAssetBuffer,
    );
    const options: UniversalEmbedderOptions = {
      baseOptions: {modelAssetBuffer: value},
    };
    return fileset
      ? UniversalEmbedder.createFromOptions(fileset, options)
      : UniversalEmbedder.createFromOptions(options);
  }

  /**
   * Initializes the Wasm runtime using the default Retrieval fileset and
   * creates a UniversalEmbedder from a model path.
   */
  static createFromModelPath(
    modelAssetPath: string | string,
  ): Promise<UniversalEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a UniversalEmbedder from a model path.
   */
  static createFromModelPath(
    wasmFileset: WasmFileset,
    modelAssetPath: string | string,
  ): Promise<UniversalEmbedder>;
  /** @export */
  static createFromModelPath(
    wasmFilesetOrPath: WasmFileset | string | string,
    modelAssetPath?: string | string,
  ): Promise<UniversalEmbedder> {
    const {fileset, value} = unpackOptionalFileset(
      wasmFilesetOrPath,
      modelAssetPath,
    );
    const options: UniversalEmbedderOptions = {
      baseOptions: {modelAssetPath: value.toString()},
    };
    return fileset
      ? UniversalEmbedder.createFromOptions(fileset, options)
      : UniversalEmbedder.createFromOptions(options);
  }

  private readonly wasmModule: UniversalEmbedderWasmModule;
  private vfsModelPath?: string;

  /** @hideconstructor */
  constructor(wasmModule: WasmModule) {
    this.wasmModule = wasmModule as UniversalEmbedderWasmModule;
  }

  private recordInputArrival(
    timestamp: number,
    ...modalityDelegates: Delegate[]
  ): void {
    // Every embedding call executes the main/text encoder to produce the final
    // embedding in addition to any modality-specific encoder(s).
    const touchesGpu =
      this.delegates.text === 'GPU' || modalityDelegates.includes('GPU');
    if (touchesGpu) {
      this.logger!.recordGpuInputArrival(timestamp);
    } else {
      this.logger!.recordCpuInputArrival(timestamp);
    }
  }

  private async initialize(
    options: UniversalEmbedderOptions,
    injectedDevice?: GPUDevice,
  ): Promise<void> {
    this.logger = createTasksLogger(
      'UniversalEmbedder',
      '',
      getMediapipeApiKey(),
    );

    const cosOptions = validateBaseOptions(options.baseOptions);

    const l2Normalize = options.l2Normalize !== false;
    let modelPath = options.baseOptions.modelAssetPath
      ? options.baseOptions.modelAssetPath.toString()
      : '';

    this.delegates = resolveDelegates(options);
    if (usesGpu(this.delegates)) {
      let device =
        injectedDevice ||
        options.baseOptions.device ||
        this.wasmModule.preinitializedWebGPUDevice;
      if (!device) {
        device = await UniversalEmbedder.createWebGpuDevice();
      }
      this.wasmModule.preinitializedWebGPUDevice = device;
    } else {
      this.wasmModule.preinitializedWebGPUDevice = undefined;
    }

    if (options.baseOptions.modelAssetBuffer) {
      const buffer =
        options.baseOptions.modelAssetBuffer instanceof Uint8Array
          ? options.baseOptions.modelAssetBuffer
          : await streamToUint8Array(
              options.baseOptions
                .modelAssetBuffer as ReadableStreamDefaultReader<Uint8Array>,
            );

      const fileName = `universal_embedder_model_${++UniversalEmbedder.instanceCounter}.litertlm`;
      this.vfsModelPath = this.writeVfsFile(fileName, buffer);
      modelPath = this.vfsModelPath;
    } else if (
      options.baseOptions.modelAssetPath &&
      cosOptions.scope !== undefined &&
      cosOptions.sha256 !== undefined
    ) {
      const buffer = await fetchBytesWithCrossOriginStorage(
        options.baseOptions.modelAssetPath.toString(),
        cosOptions.sha256,
        cosOptions.scope,
      );
      const fileName = `universal_embedder_model_${++UniversalEmbedder.instanceCounter}.litertlm`;
      this.vfsModelPath = this.writeVfsFile(fileName, buffer);
      modelPath = this.vfsModelPath;
    }

    if (!modelPath) {
      throw new Error('No model asset path or buffer provided.');
    }

    const maxInputLength = options.maxInputLength ?? 0;
    const visionTokensPerImage = options.visionTokensPerImage ?? 0;
    const activationDataType = parseActivationDataType(
      options.activationDataType,
    );

    try {
      this.nativeHandle = await this.wasmModule.createUniversalEmbedder(
        modelPath,
        l2Normalize,
        maxInputLength,
        visionTokensPerImage,
        activationDataType,
        toDelegateCode(this.delegates.text),
        toDelegateCode(this.delegates.vision),
        toDelegateCode(this.delegates.audio),
      );
      this.logger.logSessionStart();
    } catch (e) {
      this.unlinkVfsFile();
      throw e;
    }
  }

  /**
   * Performs embedding extraction on the input text.
   * @export
   */
  async embedText(text: string): Promise<UniversalEmbedderResult> {
    return this.mutex.runExclusive(async () => {
      this.ensureNotClosed();
      const timestamp = this.loggerTimestamp++;
      this.recordInputArrival(timestamp, this.delegates.text);
      const floatArray = await this.wasmModule.universalEmbedder_embedText(
        this.nativeHandle,
        text,
      );
      this.logger!.recordInvocationEnd(timestamp);
      return {
        embeddings: [
          {
            floatEmbedding: floatArray ? Array.from(floatArray) : [],
            headIndex: 0,
            headName: 'default',
          },
        ],
      };
    });
  }

  /**
   * Performs embedding extraction on raw image bytes.
   * @export
   */
  async embedImage(imageBytes: Uint8Array): Promise<UniversalEmbedderResult> {
    return this.mutex.runExclusive(async () => {
      this.ensureNotClosed();
      const timestamp = this.loggerTimestamp++;
      this.recordInputArrival(timestamp, this.delegates.vision);
      const floatArray = await this.wasmModule.universalEmbedder_embedImage(
        this.nativeHandle,
        imageBytes,
      );
      this.logger!.recordInvocationEnd(timestamp);
      return {
        embeddings: [
          {
            floatEmbedding: floatArray ? Array.from(floatArray) : [],
            headIndex: 0,
            headName: 'default',
          },
        ],
      };
    });
  }

  /**
   * Performs embedding extraction on audio float samples.
   *
   * When `options` is omitted, `audioData` is assumed to be mono PCM at the
   * model's expected sample rate. When `options` is provided, interleaved PCM
   * samples are downmixed to mono and resampled automatically.
   * @export
   */
  embedAudio(
    audioData: Float32Array,
    options?: EmbedAudioOptions,
  ): Promise<UniversalEmbedderResult> {
    return this.mutex.runExclusive(async () => {
      this.ensureNotClosed();
      const timestamp = this.loggerTimestamp++;
      this.recordInputArrival(timestamp, this.delegates.audio);
      const floatArray = await this.wasmModule.universalEmbedder_embedAudio(
        this.nativeHandle,
        audioData,
        options?.sampleRateHz,
        options?.numChannels,
      );
      this.logger?.recordInvocationEnd(timestamp);
      return {
        embeddings: [
          {
            floatEmbedding: floatArray ? Array.from(floatArray) : [],
            headIndex: 0,
            headName: 'default',
          },
        ],
      };
    });
  }

  /**
   * Performs embedding extraction on encoded audio bytes (e.g., WAV, FLAC,
   * MP3). Decodes, downmixes to mono, and resamples to the model's expected
   * sample rate automatically.
   * @export
   */
  embedAudioBytes(
    audioBytes: Uint8Array,
  ): Promise<UniversalEmbedderResult> {
    return this.mutex.runExclusive(async () => {
      this.ensureNotClosed();
      const timestamp = this.loggerTimestamp++;
      this.recordInputArrival(timestamp, this.delegates.audio);
      const floatArray =
        await this.wasmModule.universalEmbedder_embedAudioBytes(
          this.nativeHandle,
          audioBytes,
        );
      this.logger?.recordInvocationEnd(timestamp);
      return {
        embeddings: [
          {
            floatEmbedding: floatArray ? Array.from(floatArray) : [],
            headIndex: 0,
            headName: 'default',
          },
        ],
      };
    });
  }

  /**
   * Performs embedding extraction on multimodal content parts.
   * @export
   */
  async embedContent(
    content: readonly ContentPart[],
  ): Promise<UniversalEmbedderResult> {
    this.ensureNotClosed();
    if (!Array.isArray(content)) {
      throw new Error('Content must be an array of ContentParts.');
    }

    return this.mutex.runExclusive(async () => {
      this.ensureNotClosed();
      const builderHandle =
        this.wasmModule.universalEmbedder_createContentBuilder();
      try {
        // Every embedding call runs the main/text encoder to produce the final
        // embedding, plus any modality-specific encoders used by `content`.
        let touchesGpu = this.delegates.text === 'GPU';
        for (const part of content) {
          if (
            'audioData' in part &&
            part.audioData !== undefined &&
            'audioBytes' in part &&
            part.audioBytes !== undefined
          ) {
            throw new Error(
              'AudioPart must specify either audioData or audioBytes, not both.',
            );
          }
          if ('text' in part && typeof part.text === 'string') {
            touchesGpu ||= this.delegates.text === 'GPU';
            this.wasmModule.universalEmbedder_builderAddText(
              builderHandle,
              part.text,
            );
          } else if (
            'imageBytes' in part &&
            (part.imageBytes instanceof Uint8Array ||
              typeof part.imageBytes === 'string')
          ) {
            touchesGpu ||= this.delegates.vision === 'GPU';
            this.wasmModule.universalEmbedder_builderAddImage(
              builderHandle,
              part.imageBytes,
            );
          } else if (
            'audioData' in part &&
            (part.audioData instanceof Float32Array ||
              Array.isArray(part.audioData))
          ) {
            touchesGpu ||= this.delegates.audio === 'GPU';
            this.wasmModule.universalEmbedder_builderAddAudio(
              builderHandle,
              part.audioData,
            );
          } else if (
            'audioBytes' in part &&
            (part.audioBytes instanceof Uint8Array ||
              typeof part.audioBytes === 'string')
          ) {
            touchesGpu ||= this.delegates.audio === 'GPU';
            this.wasmModule.universalEmbedder_builderAddAudioBytes(
              builderHandle,
              part.audioBytes,
            );
          } else {
            throw new Error(
              `Unsupported or invalid ContentPart: ${JSON.stringify(part)}`,
            );
          }
        }

        const timestamp = this.loggerTimestamp++;
        this.recordInputArrival(timestamp, touchesGpu ? 'GPU' : 'CPU');
        const floatArray =
          await this.wasmModule.universalEmbedder_executeEmbedContent(
            this.nativeHandle,
            builderHandle,
          );
        this.logger!.recordInvocationEnd(timestamp);

        return {
          embeddings: [
            {
              floatEmbedding: floatArray ? Array.from(floatArray) : [],
              headIndex: 0,
              headName: 'default',
            },
          ],
        };
      } finally {
        this.wasmModule.universalEmbedder_freeContentBuilder(builderHandle);
      }
    });
  }

  /**
   * Computes cosine similarity between two embeddings.
   * @export
   */
  static cosineSimilarity(u: Embedding, v: Embedding): number {
    return computeCosineSimilarity(u, v);
  }

  /**
   * Returns an {@link EmbeddingProvider} for this embedder.
   * @export
   */
  getProvider(): EmbeddingProvider {
    return {
      embedContent: async (
        content: readonly ContentPart[],
      ): Promise<Float32Array | number[] | null> => {
        const result = await this.embedContent(content);
        return result?.embeddings?.[0]?.floatEmbedding ?? null;
      },
    };
  }

  /**
   * Shuts down the UniversalEmbedder and releases resources.
   * @export
   */
  close(): void {
    if (!this.isClosed) {
      this.isClosed = true;
      this.logger!.logSessionEnd();
      this.logger!.close();
      if (this.nativeHandle !== 0) {
        this.wasmModule.universalEmbedder_close(this.nativeHandle);
        this.nativeHandle = 0;
      }
      this.unlinkVfsFile();
    }
  }

  /**
   * Writes a binary model buffer into the Emscripten virtual filesystem (VFS).
   */
  private writeVfsFile(fileName: string, buffer: Uint8Array): string {
    const vfsPath = `/${fileName}`;
    try {
      this.wasmModule.FS_unlink?.(vfsPath);
    } catch {
      // Best-effort cleanup if file existed previously.
    }
    this.wasmModule.FS_createDataFile(
      '/',
      fileName,
      buffer,
      /* canRead= */ true,
      /* canWrite= */ false,
      /* canOwn= */ false,
    );
    return vfsPath;
  }

  /**
   * Unlinks the active model file from the Emscripten virtual filesystem (VFS).
   */
  private unlinkVfsFile(): void {
    if (this.vfsModelPath) {
      try {
        this.wasmModule.FS_unlink?.(this.vfsModelPath);
      } catch {
        // Best-effort VFS cleanup.
      }
      this.vfsModelPath = undefined;
    }
  }

  private ensureNotClosed(): void {
    if (this.isClosed || this.nativeHandle === 0) {
      throw new Error('UniversalEmbedder has already been closed.');
    }
  }
}


