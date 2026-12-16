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
import {
  isWasmFileset,
  resolveOptionalFileset,
} from '../../../../tasks/web/core/fileset_utils';
import {
  CachedGraphRunner,
  TaskRunner,
} from '../../../../tasks/web/core/task_runner';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {WasmModule} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url
import type {
  SummarizationMode,
  TextSummarizerOptions,
} from './text_summarizer_options';
import type {
  SummarizerProgressListener,
  TextSummarizerResult,
} from './text_summarizer_result';

export type {
  SummarizationMode,
  SummarizerProgressListener,
  TextSummarizerOptions,
  TextSummarizerResult,
};

/**
 * The Wasm module for TextSummarizer with custom C++ bindings.
 * This interface defines the Emscripten filesystem API and the C++ functions
 * exposed via Embind, which are required for the TypeScript task implementation
 * to manage the model files and execute text summarization.
 */
declare interface TextSummarizerWasmModule {
  /**
   * Creates a new TextSummarizer instance.
   * @param modelPath The path to the model asset.
   * @param maxNumTokens The maximum number of tokens to generate.
   * @param mode The summarization mode.
   * @return A pointer to the created TextSummarizer instance.
   */
  createTextSummarizer(
    modelPath: string,
    maxNumTokens: number,
    mode: string,
  ): number;

  /**
   * Deletes a TextSummarizer instance.
   * @param summarizerPtr A pointer to the TextSummarizer instance to delete.
   */
  deleteTextSummarizer(summarizerPtr: number): void;

  /**
   * Summarizes the given text.
   * @param summarizerPtr A pointer to the TextSummarizer instance.
   * @param text The input text to be summarized.
   * @return The generated summary.
   */
  summarize(summarizerPtr: number, text: string): string;

  /**
   * Summarizes the given text and reports the summary incrementally to
   * `_userSummarizerListener`.
   * @param summarizerPtr A pointer to the TextSummarizer instance.
   * @param text The input text to be summarized.
   */
  summarizeStreaming(summarizerPtr: number, text: string): void;

  /**
   * Cancels the active streaming summarization, if any.
   * @param summarizerPtr A pointer to the TextSummarizer instance.
   */
  cancelTextSummarizer(summarizerPtr: number): void;

  /**
   * The listener invoked from C++ for every chunk of a streaming
   * summarization. `errorMessage` is empty unless the summarization failed.
   */
  _userSummarizerListener?: (
    partialResult: string,
    done: boolean,
    errorMessage: string,
  ) => void;
}

/**
 * MediaPipe Task that performs text summarization.
 */
export class TextSummarizer extends TaskRunner {
  protected override baseOptions: BaseOptionsProto = new BaseOptionsProto();
  private maxNumTokens = 0;
  private mode: SummarizationMode = 'KEYPOINTS';
  private summarizerPtr = 0;
  private loggerTimestamp = 0;

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text summarizer based on the provided options.
   * @param textSummarizerOptions The options for TextSummarizer.
   */
  static createFromOptions(
    textSummarizerOptions: TextSummarizerOptions,
  ): Promise<TextSummarizer>;
  /**
   * Initializes the Wasm runtime and creates a new text summarizer based on the
   * provided options.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param textSummarizerOptions The options for TextSummarizer.
   */
  static createFromOptions(
    wasmFileset: WasmFileset,
    textSummarizerOptions: TextSummarizerOptions,
  ): Promise<TextSummarizer>;
  /** @export */
  static async createFromOptions(
    wasmFilesetOrOptions: WasmFileset | TextSummarizerOptions,
    textSummarizerOptions?: TextSummarizerOptions,
  ): Promise<TextSummarizer> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrOptions,
      textSummarizerOptions,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      TextSummarizer,
      /* canvas= */ null,
      fileset,
      value,
    );
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text summarizer based on the path to the model asset.
   * @param modelAssetPath The path to the model asset.
   * @param maxNumTokens The maximum number of tokens to generate.
   * @param mode The summarization mode.
   */
  static createFromModelPath(
    modelAssetPath: string,
    maxNumTokens?: number,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer>;
  /**
   * Initializes the Wasm runtime and creates a new text summarizer based on the
   * path to the model asset.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetPath The path to the model asset.
   * @param maxNumTokens The maximum number of tokens to generate.
   * @param mode The summarization mode.
   */
  static createFromModelPath(
    wasmFileset: WasmFileset,
    modelAssetPath: string,
    maxNumTokens?: number,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer>;
  /** @export */
  static createFromModelPath(
    wasmFilesetOrPath: WasmFileset | string,
    modelAssetPathOrMaxNumTokens?: string | number,
    maxNumTokensOrMode?: number | SummarizationMode,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer> {
    if (
      isWasmFileset(wasmFilesetOrPath) ||
      (modelAssetPathOrMaxNumTokens !== undefined &&
        typeof modelAssetPathOrMaxNumTokens !== 'number')
    ) {
      if (
        modelAssetPathOrMaxNumTokens === undefined ||
        typeof modelAssetPathOrMaxNumTokens === 'number'
      ) {
        throw new Error('modelAssetPath must be provided.');
      }
      return TextSummarizer.createFromOptions(
        // Verified above that a leading WasmFileset argument was supplied.
        wasmFilesetOrPath as WasmFileset,
        {
          baseOptions: {
            modelAssetPath: modelAssetPathOrMaxNumTokens,
          },
          maxNumTokens:
            typeof maxNumTokensOrMode === 'number' ? maxNumTokensOrMode : 0,
          mode: mode ?? 'KEYPOINTS',
        },
      );
    }
    return TextSummarizer.createFromOptions({
      baseOptions: {
        modelAssetPath: wasmFilesetOrPath,
      },
      maxNumTokens: modelAssetPathOrMaxNumTokens ?? 0,
      mode:
        typeof maxNumTokensOrMode === 'string'
          ? maxNumTokensOrMode
          : 'KEYPOINTS',
    });
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text summarizer based on the provided model asset buffer.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   * @param maxNumTokens The maximum number of tokens to generate.
   * @param mode The summarization mode.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
    maxNumTokens?: number,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer>;
  /**
   * Initializes the Wasm runtime and creates a new text summarizer based on the
   * provided model asset buffer.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   * @param maxNumTokens The maximum number of tokens to generate.
   * @param mode The summarization mode.
   */
  static createFromModelBuffer(
    wasmFileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
    maxNumTokens?: number,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer>;
  /** @export */
  static createFromModelBuffer(
    wasmFilesetOrBuffer:
      | WasmFileset
      | Uint8Array
      | ReadableStreamDefaultReader,
    modelAssetBufferOrMaxNumTokens?:
      | Uint8Array
      | ReadableStreamDefaultReader
      | number,
    maxNumTokensOrMode?: number | SummarizationMode,
    mode?: SummarizationMode,
  ): Promise<TextSummarizer> {
    if (
      isWasmFileset(wasmFilesetOrBuffer) ||
      (modelAssetBufferOrMaxNumTokens !== undefined &&
        typeof modelAssetBufferOrMaxNumTokens !== 'number')
    ) {
      if (
        modelAssetBufferOrMaxNumTokens === undefined ||
        typeof modelAssetBufferOrMaxNumTokens === 'number'
      ) {
        throw new Error('modelAssetBuffer must be provided.');
      }
      return TextSummarizer.createFromOptions(
        // Verified above that a leading WasmFileset argument was supplied.
        wasmFilesetOrBuffer as WasmFileset,
        {
          baseOptions: {
            modelAssetBuffer: modelAssetBufferOrMaxNumTokens,
          },
          maxNumTokens:
            typeof maxNumTokensOrMode === 'number' ? maxNumTokensOrMode : 0,
          mode: mode ?? 'KEYPOINTS',
        },
      );
    }
    return TextSummarizer.createFromOptions({
      baseOptions: {
        modelAssetBuffer: wasmFilesetOrBuffer,
      },
      maxNumTokens: modelAssetBufferOrMaxNumTokens ?? 0,
      mode:
        typeof maxNumTokensOrMode === 'string'
          ? maxNumTokensOrMode
          : 'KEYPOINTS',
    });
  }

  /** @hideconstructor */
  constructor(
    wasmModule: WasmModule,
    glCanvas?: HTMLCanvasElement | OffscreenCanvas | null,
  ) {
    super(new CachedGraphRunner(wasmModule, glCanvas));
  }

  protected override getTaskName(): string {
    return 'TextSummarizer';
  }

  /**
   * Sets the initial options for the text summarizer.
   * LiteRT LM Tasks do not support updating options after initialization.
   * @param options The options for the text summarizer.
   */
  override async setOptions(options: TextSummarizerOptions): Promise<void> {
    if (this.summarizerPtr !== 0) {
      throw new Error(
        'LiteRT LM Tasks do not support updating options after initialization.',
      );
    }
    if (options.maxNumTokens !== undefined) {
      this.maxNumTokens = options.maxNumTokens;
    }
    if (options.mode !== undefined) {
      this.mode = options.mode;
    }
    const loadTfliteModel =
      !!options.baseOptions &&
      (!!options.baseOptions.modelAssetPath ||
        !!options.baseOptions.modelAssetBuffer);
    return this.applyOptions(
      options,
      /* loadTfliteModel= */ loadTfliteModel,
      /* isLiteRtLmModel= */ true,
    );
  }

  protected override refreshGraph(): void {
    const wasmModule = this.graphRunner
      .wasmModule as unknown as TextSummarizerWasmModule;
    const modelPath = '/model.litertlm';

    this.summarizerPtr = wasmModule.createTextSummarizer(
      modelPath,
      this.maxNumTokens,
      this.mode,
    );
    this.logger!.logSessionStart();
  }

  /**
   * Summarizes the given text.
   * @param text The input text to be summarized.
   * @return The generated summary.
   */
  summarize(text: string): TextSummarizerResult {
    const wasmModule = this.graphRunner
      .wasmModule as unknown as TextSummarizerWasmModule;
    if (this.summarizerPtr === 0) {
      throw new Error('TextSummarizer is already closed.');
    }
    const timestamp = this.loggerTimestamp++;
    this.logger!.recordCpuInputArrival(timestamp);
    try {
      return wasmModule.summarize(this.summarizerPtr, text);
    } finally {
      this.logger!.recordInvocationEnd(timestamp);
    }
  }

  /**
   * Summarizes the given text and reports the summary incrementally, as soon
   * as each chunk is generated.
   *
   * Only one summarization can be in flight at a time. As the underlying Wasm
   * engine runs single-threaded, the calling browser thread remains blocked
   * for the duration of this inference call, and the listener is invoked
   * synchronously. Run the task in a Web Worker to keep the UI thread
   * responsive.
   *
   * @export
   * @param text The input text to be summarized.
   * @param progressListener An optional listener that receives each newly
   *     generated part of the summary.
   * @return A promise that resolves to the complete generated summary.
   */
  summarizeStreaming(
    text: string,
    progressListener?: SummarizerProgressListener,
  ): Promise<TextSummarizerResult> {
    const wasmModule = this.graphRunner
      .wasmModule as unknown as TextSummarizerWasmModule;
    if (this.summarizerPtr === 0) {
      throw new Error('TextSummarizer is already closed.');
    }
    if (wasmModule._userSummarizerListener) {
      throw new Error('Another summarization is already in progress.');
    }

    const timestamp = this.loggerTimestamp++;
    this.logger!.recordCpuInputArrival(timestamp);

    let resolvePromise!: (result: TextSummarizerResult) => void;
    let rejectPromise!: (reason: unknown) => void;
    const promise = new Promise<TextSummarizerResult>((resolve, reject) => {
      resolvePromise = resolve;
      rejectPromise = reject;
    });

    const finishInvocation = () => {
      wasmModule._userSummarizerListener = undefined;
      this.logger!.recordInvocationEnd(timestamp);
    };

    // Install the listener in the same synchronous block as the check above so
    // that no other caller can start a summarization in between.
    let summary = '';
    wasmModule._userSummarizerListener = (
      partialResult: string,
      done: boolean,
      errorMessage: string,
    ) => {
      if (errorMessage) {
        finishInvocation();
        rejectPromise(new Error(errorMessage));
        return;
      }
      summary += partialResult;
      if (progressListener) {
        try {
          progressListener(partialResult, done);
        } catch (e) {
          // Never let an exception from user code unwind into the Wasm
          // stack, as that would leave the engine in an undefined state.
          finishInvocation();
          rejectPromise(e);
          return;
        }
      }
      if (done) {
        finishInvocation();
        resolvePromise(summary);
      }
    };

    try {
      wasmModule.summarizeStreaming(this.summarizerPtr, text);
    } catch (e) {
      finishInvocation();
      rejectPromise(e);
    }
    return promise;
  }

  /**
   * Cancels the active streaming summarization, if any. Calling this when no
   * streaming summarization is active is a no-op.
   * @export
   */
  cancel(): void {
    const wasmModule = this.graphRunner
      .wasmModule as unknown as TextSummarizerWasmModule;
    if (this.summarizerPtr === 0) {
      throw new Error('TextSummarizer is already closed.');
    }
    wasmModule.cancelTextSummarizer(this.summarizerPtr);
  }

  /**
   * Closes the TextSummarizer and frees resources.
   */
  override close(): void {
    const wasmModule = this.graphRunner
      .wasmModule as unknown as TextSummarizerWasmModule;
    if (this.summarizerPtr !== 0) {
      try {
        wasmModule.deleteTextSummarizer(this.summarizerPtr);
      } catch {}
      this.summarizerPtr = 0;
    }
    super.close();
  }
}


