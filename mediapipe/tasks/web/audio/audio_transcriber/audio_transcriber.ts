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

import {BaseOptions as BaseOptionsProto} from '../../../../tasks/cc/core/proto/base_options_pb';
import {FilesetResolver} from '../../../../tasks/web/core/fileset_resolver';
import {unpackOptionalFileset} from '../../../../tasks/web/core/fileset_utils';
import {
  CachedGraphRunner,
  TaskRunner,
} from '../../../../tasks/web/core/task_runner';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {
  provideWebGpuDevice,
  removeWebGpuDevice,
} from '../../../../tasks/web/core/webgpu_device';
import {WasmModule} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url
import type {
  AudioTranscriberModelArchitecture,
  AudioTranscriberOptions,
} from './audio_transcriber_options';
import type {
  AudioTranscriberResult,
  TranscriptionSegment,
} from './audio_transcriber_result';

export type {
  AudioTranscriberModelArchitecture,
  AudioTranscriberOptions,
  AudioTranscriberResult,
  TranscriptionSegment,
};

/**
 * `delegate` value passed to `createAudioTranscriber` to select
 * `MP_DELEGATE_CPU`.
 */
const CPU_DELEGATE_TYPE = -1;

/**
 * `delegate` value passed to `createAudioTranscriber` to select
 * `MP_DELEGATE_GPU`.
 */
const GPU_DELEGATE_TYPE = 0;

/** `FS` path where `TaskRunner` stages `options.baseOptions`. */
const MODEL_PATH = '/model.litertlm';

/**
 * The Wasm module for AudioTranscriber with custom C++ Embind bindings.
 */
declare interface AudioTranscriberWasmModule {
  createAudioTranscriber(
    modelPath: string,
    delegate: number,
    sampleRateHz: number,
    enableInterimResults: boolean,
    modelArchitecture: number,
    prompt: string,
    language: string,
  ): Promise<number>;

  deleteAudioTranscriber(transcriberPtr: number): void;

  transcribeAudio(
    transcriberPtr: number,
    audioSamples: Float32Array | number[],
    endOfStream: boolean,
  ): Promise<AudioTranscriberResult>;

  finishAudioTranscriberStream(
    transcriberPtr: number,
  ): Promise<AudioTranscriberResult>;

  prewarmAudioTranscriber(transcriberPtr: number): Promise<boolean>;

  validateAudioTranscriberOptions?(
    sampleRateHz: number,
    modelArchitecture: number,
    prompt: string,
    language: string,
  ): void;
}

function parseModelArchitecture(
  arch?: AudioTranscriberModelArchitecture | number,
): number {
  if (typeof arch === 'number') {
    return arch;
  }
  switch (arch) {
    case 'OMNI':
      return 1;
    case 'AUTO':
    case undefined:
      return 0;
    default:
      throw new Error(`Unsupported model architecture: ${arch}`);
  }
}

async function resolveDelegate(
  wasmModule: WasmModule,
  requested: 'CPU' | 'GPU' | undefined,
): Promise<number> {
  if (requested === 'CPU') {
    removeWebGpuDevice(wasmModule);
    return CPU_DELEGATE_TYPE;
  }
  const hasWebGpu = await provideWebGpuDevice(wasmModule);
  if (requested === 'GPU') {
    if (!hasWebGpu) {
      throw new Error(
        'GPU delegate was requested for AudioTranscriber, but WebGPU is not ' +
          'available in this environment.',
      );
    }
    return GPU_DELEGATE_TYPE;
  }
  if (hasWebGpu) {
    return GPU_DELEGATE_TYPE;
  }
  removeWebGpuDevice(wasmModule);
  return CPU_DELEGATE_TYPE;
}

const recycledWasmModules: WasmModule[] = [];

/**
 * MediaPipe Audio Task that performs automatic speech recognition (ASR) in
 * unary and streaming modes via WASM SIMD or WebGPU.
 */
export class AudioTranscriber extends TaskRunner {
  protected override baseOptions: BaseOptionsProto = new BaseOptionsProto();
  private delegateType = CPU_DELEGATE_TYPE;
  private sampleRateHz = 16000;
  private enableInterimResults = false;
  private modelArchitecture = 0;
  private prompt = '';
  private language = '';
  private transcriberPtr = 0;
  private isClosed = false;
  private activeWork = 0;
  private loggerTimestamp = 0;
  private invocationQueue: Promise<unknown> = Promise.resolve();

  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` based on
   * the provided options, using the default Wasm fileset.
   *
   * @param options The options for the AudioTranscriber. Note that either a
   *     path to the model or the model buffer itself must be provided via
   *     `baseOptions`.
   */
  static createFromOptions(
    options: AudioTranscriberOptions,
  ): Promise<AudioTranscriber>;
  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` based on
   * the provided options.
   *
   * @param wasmFileset A configuration object that provides the location of
   *     the Wasm binary and its loader.
   * @param options The options for the AudioTranscriber. Note that either a
   *     path to the model or the model buffer itself must be provided via
   *     `baseOptions`.
   */
  static createFromOptions(
    wasmFileset: WasmFileset,
    options: AudioTranscriberOptions,
  ): Promise<AudioTranscriber>;
  /** @export */
  static async createFromOptions(
    wasmFilesetOrOptions: WasmFileset | AudioTranscriberOptions,
    maybeOptions?: AudioTranscriberOptions,
  ): Promise<AudioTranscriber> {
    const {fileset, value: options} = unpackOptionalFileset(
      wasmFilesetOrOptions,
      maybeOptions,
    );
    const recycledWasm = recycledWasmModules.pop();
    if (recycledWasm) {
      const instance = new AudioTranscriber(recycledWasm, null);
      instance.enableLogging(options);
      try {
        await instance.setOptions(options);
        return instance;
      } catch (e) {
        instance.close();
        throw e;
      }
    }
    const resolvedFileset = fileset ?? (await FilesetResolver.forAudioTasks());
    return TaskRunner.createInstance(
      AudioTranscriber,
      /* canvas= */ null,
      resolvedFileset,
      options,
    );
  }

  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` from a
   * model asset path, using the default Wasm fileset.
   *
   * @param modelAssetPath The path or URL to the `.litertlm` model asset.
   */
  static createFromModelPath(
    modelAssetPath: string | string,
  ): Promise<AudioTranscriber>;
  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` from a
   * model asset path.
   *
   * @param wasmFileset A configuration object that provides the location of
   *     the Wasm binary and its loader.
   * @param modelAssetPath The path or URL to the `.litertlm` model asset.
   */
  static createFromModelPath(
    wasmFileset: WasmFileset,
    modelAssetPath: string | string,
  ): Promise<AudioTranscriber>;
  /** @export */
  static createFromModelPath(
    wasmFilesetOrPath: WasmFileset | string | string,
    maybeModelAssetPath?: string | string,
  ): Promise<AudioTranscriber> {
    const {fileset, value: modelAssetPath} = unpackOptionalFileset(
      wasmFilesetOrPath,
      maybeModelAssetPath,
    );
    const options: AudioTranscriberOptions = {
      baseOptions: {
        modelAssetPath: modelAssetPath as string,
      },
    };
    return fileset !== undefined
      ? AudioTranscriber.createFromOptions(fileset, options)
      : AudioTranscriber.createFromOptions(options);
  }

  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` from a
   * model asset buffer or stream, using the default Wasm fileset.
   *
   * @param modelAssetBuffer A `Uint8Array` or `ReadableStreamDefaultReader`
   *     containing the `.litertlm` model bytes.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<AudioTranscriber>;
  /**
   * Initializes the Wasm runtime and creates a new `AudioTranscriber` from a
   * model asset buffer or stream.
   *
   * @param wasmFileset A configuration object that provides the location of
   *     the Wasm binary and its loader.
   * @param modelAssetBuffer A `Uint8Array` or `ReadableStreamDefaultReader`
   *     containing the `.litertlm` model bytes.
   */
  static createFromModelBuffer(
    wasmFileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<AudioTranscriber>;
  /** @export */
  static createFromModelBuffer(
    wasmFilesetOrBuffer: WasmFileset | Uint8Array | ReadableStreamDefaultReader,
    maybeModelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<AudioTranscriber> {
    const {fileset, value: modelAssetBuffer} = unpackOptionalFileset(
      wasmFilesetOrBuffer,
      maybeModelAssetBuffer,
    );
    const options: AudioTranscriberOptions = {
      baseOptions: {
        modelAssetBuffer,
      },
    };
    return fileset !== undefined
      ? AudioTranscriber.createFromOptions(fileset, options)
      : AudioTranscriber.createFromOptions(options);
  }

  /** @hideconstructor */
  constructor(
    wasmModule: WasmModule,
    glCanvas?: HTMLCanvasElement | OffscreenCanvas | null,
  ) {
    super(new CachedGraphRunner(wasmModule, glCanvas));
  }

  protected override getTaskName(): string {
    return 'AudioTranscriber';
  }

  private enqueue<T>(run: () => Promise<T>): Promise<T> {
    this.activeWork++;
    const next = this.invocationQueue.then(async () => {
      try {
        if (this.isClosed || this.transcriberPtr === 0) {
          throw new Error('AudioTranscriber is already closed.');
        }
        return await run();
      } finally {
        this.activeWork--;
      }
    });
    this.invocationQueue = next.then(
      () => {},
      () => {},
    );
    return next;
  }

  private logInvocation<T>(run: () => Promise<T>): Promise<T> {
    return this.enqueue(async () => {
      const timestamp = this.loggerTimestamp++;
      if (this.delegateType === CPU_DELEGATE_TYPE) {
        this.logger?.recordCpuInputArrival(timestamp);
      } else {
        this.logger?.recordGpuInputArrival(timestamp);
      }
      try {
        return await run();
      } finally {
        this.logger?.recordInvocationEnd(timestamp);
      }
    });
  }

  /**
   * Sets the options for the `AudioTranscriber` and initializes the underlying
   * engine. Options cannot be updated once the engine has been created.
   *
   * @export
   * @param options The options for the AudioTranscriber.
   */
  override async setOptions(options: AudioTranscriberOptions): Promise<void> {
    if (this.isClosed) {
      throw new Error('AudioTranscriber is already closed.');
    }
    if (this.transcriberPtr !== 0 || this.activeWork > 0) {
      throw new Error(
        'AudioTranscriber does not support updating options after initialization.',
      );
    }
    if (
      options.sampleRateHz !== undefined &&
      (!Number.isInteger(options.sampleRateHz) || options.sampleRateHz < 0)
    ) {
      throw new Error(
        `sampleRateHz must be a non-negative integer, got: ${options.sampleRateHz}`,
      );
    }
    if (
      options.baseOptions?.modelAssetPath &&
      options.baseOptions?.modelAssetBuffer
    ) {
      throw new Error(
        'Cannot set both baseOptions.modelAssetPath and baseOptions.modelAssetBuffer.',
      );
    }

    const sampleRateHz = options.sampleRateHz || 16000;
    const enableInterimResults = options.enableInterimResults ?? false;
    const modelArchitecture = parseModelArchitecture(options.modelArchitecture);
    const prompt = options.prompt ?? '';
    const language = options.language ?? '';

    const wasmModule = this.graphRunner
      .wasmModule as unknown as AudioTranscriberWasmModule;
    wasmModule.validateAudioTranscriberOptions?.(
      sampleRateHz,
      modelArchitecture,
      prompt,
      language,
    );

    this.sampleRateHz = sampleRateHz;
    this.enableInterimResults = enableInterimResults;
    this.modelArchitecture = modelArchitecture;
    this.prompt = prompt;
    this.language = language;

    this.activeWork++;
    const initPromise = this.initializeEngine(wasmModule, options);
    this.invocationQueue = initPromise.then(
      () => {},
      () => {},
    );
    await initPromise;
  }

  private async initializeEngine(
    wasmModule: AudioTranscriberWasmModule,
    options: AudioTranscriberOptions,
  ): Promise<void> {
    let ptr = 0;
    try {
      this.delegateType = await resolveDelegate(
        this.graphRunner.wasmModule,
        options.baseOptions?.delegate,
      );
      if (this.isClosed) {
        throw new Error('AudioTranscriber is already closed.');
      }

      const loadModel =
        !!options.baseOptions &&
        (!!options.baseOptions.modelAssetPath ||
          !!options.baseOptions.modelAssetBuffer);

      // The native AudioTranscriber only loads models from a file path, so
      // the model is written to the Wasm virtual filesystem rather than passed
      // as an in-memory buffer.
      await this.applyOptions(
        options,
        /* loadTfliteModel= */ loadModel,
        /* isLiteRtLmModel= */ true,
      );
      if (this.isClosed) {
        throw new Error('AudioTranscriber is already closed.');
      }

      ptr = await wasmModule.createAudioTranscriber(
        MODEL_PATH,
        this.delegateType,
        this.sampleRateHz,
        this.enableInterimResults,
        this.modelArchitecture,
        this.prompt,
        this.language,
      );
      if (this.isClosed) {
        if (ptr !== 0) {
          wasmModule.deleteAudioTranscriber(ptr);
          ptr = 0;
        }
        throw new Error('AudioTranscriber is already closed.');
      }
      this.logger?.logSessionStart();
      this.transcriberPtr = ptr;
    } catch (e) {
      if (ptr !== 0) {
        try {
          wasmModule.deleteAudioTranscriber(ptr);
        } catch {
          // Ignore cleanup failure when aborting failed initialization.
        }
      }
      this.unlinkModelFile();
      throw e;
    } finally {
      this.activeWork--;
    }
  }

  protected override refreshGraph(): void {
    // Initialization is performed asynchronously in setOptions().
  }

  /**
   * Transcribes mono PCM float audio samples in `[-1.0, 1.0]`.
   *
   * @export
   * @param audioSamples Mono PCM float audio samples at `sampleRateHz`.
   * @param endOfStream Whether this chunk marks the end of the audio stream.
   *     Defaults to `true` (unary single-utterance mode).
   * @return The transcription result containing segments and concatenated text.
   */
  transcribe(
    audioSamples: Float32Array | number[],
    endOfStream = true,
  ): Promise<AudioTranscriberResult> {
    if (this.isClosed || this.transcriberPtr === 0) {
      throw new Error('AudioTranscriber is already closed.');
    }
    const wasmModule = this.graphRunner
      .wasmModule as unknown as AudioTranscriberWasmModule;
    return this.logInvocation(() =>
      wasmModule.transcribeAudio(
        this.transcriberPtr,
        audioSamples,
        endOfStream,
      ),
    );
  }

  /**
   * Feeds a streaming chunk of mono PCM float audio samples (`endOfStream = false`)
   * and returns any newly emitted interim or final segments.
   *
   * @export
   * @param audioSamples Mono PCM float audio samples at `sampleRateHz`.
   * @return Newly emitted segments from the streaming session.
   */
  transcribeStream(
    audioSamples: Float32Array | number[],
  ): Promise<AudioTranscriberResult> {
    return this.transcribe(audioSamples, /* endOfStream= */ false);
  }

  /**
   * Flushes any remaining buffered audio and finalizes the current stream.
   *
   * @export
   * @return Finalized transcription segments.
   */
  finishStream(): Promise<AudioTranscriberResult> {
    if (this.isClosed || this.transcriberPtr === 0) {
      throw new Error('AudioTranscriber is already closed.');
    }
    const wasmModule = this.graphRunner
      .wasmModule as unknown as AudioTranscriberWasmModule;
    return this.logInvocation(() =>
      wasmModule.finishAudioTranscriberStream(this.transcriberPtr),
    );
  }

  /**
   * Prewarms the underlying inference engine to reduce first-chunk latency.
   *
   * @export
   */
  async prewarm(): Promise<void> {
    if (this.isClosed || this.transcriberPtr === 0) {
      throw new Error('AudioTranscriber is already closed.');
    }
    const wasmModule = this.graphRunner
      .wasmModule as unknown as AudioTranscriberWasmModule;
    await this.logInvocation(() =>
      wasmModule.prewarmAudioTranscriber(this.transcriberPtr),
    );
  }

  /**
   * Closes the `AudioTranscriber` and releases native engine and Wasm memory.
   *
   * @export
   */
  override close(): void {
    if (this.isClosed) return;
    this.isClosed = true;
    const rawWasm = this.graphRunner.wasmModule;
    const wasmModule = rawWasm as unknown as AudioTranscriberWasmModule;
    const ptr = this.transcriberPtr;
    this.transcriberPtr = 0;
    const finalizeClose = () => {
      try {
        if (ptr !== 0) {
          try {
            wasmModule.deleteAudioTranscriber(ptr);
          } catch {
            // Ignore teardown errors so model unlink and module recycling run.
          }
        }
      } finally {
        this.unlinkModelFile();
        super.close();
        if (rawWasm && !recycledWasmModules.includes(rawWasm)) {
          recycledWasmModules.push(rawWasm);
        }
      }
    };
    if (this.activeWork === 0) {
      finalizeClose();
    } else {
      this.invocationQueue = this.invocationQueue.then(
        finalizeClose,
        finalizeClose,
      );
    }
  }

  private unlinkModelFile(): void {
    try {
      this.graphRunner.wasmModule.FS_unlink(MODEL_PATH);
    } catch {
      // Ignore if not staged.
    }
  }
}


