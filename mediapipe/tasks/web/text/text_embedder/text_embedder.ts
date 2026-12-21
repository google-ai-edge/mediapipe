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

import {CalculatorGraphConfig} from '../../../../framework/calculator_pb';
import {CalculatorOptions} from '../../../../framework/calculator_options_pb';
import {EmbeddingResult} from '../../../../tasks/cc/components/containers/proto/embeddings_pb';
import {BaseOptions as BaseOptionsProto} from '../../../../tasks/cc/core/proto/base_options_pb';
import {ExternalFile} from '../../../../tasks/cc/core/proto/external_file_pb';
import {TextEmbedderGraphOptions as TextEmbedderGraphOptionsProto} from '../../../../tasks/cc/text/text_embedder/proto/text_embedder_graph_options_pb';
import {Embedding} from '../../../../tasks/web/components/containers/embedding_result';
import {convertEmbedderOptionsToProto} from '../../../../tasks/web/components/processors/embedder_options';
import {convertFromEmbeddingResultProto} from '../../../../tasks/web/components/processors/embedder_result';
import {computeCosineSimilarity} from '../../../../tasks/web/components/utils/cosine_similarity';
import {FilesetResolver} from '../../../../tasks/web/core/fileset_resolver';
import {resolveOptionalFileset} from '../../../../tasks/web/core/fileset_utils';
import {
  CachedGraphRunner,
  TaskRunner,
} from '../../../../tasks/web/core/task_runner';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {streamToUint8Array} from '../../../../tasks/web/genai/llm_inference/model_loading_utils';
import {WasmModule} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url
import type {
  TextEmbedderOptions,
  TextEmbeddingType,
  TextFormatOptions,
} from './text_embedder_options';
import type {TextEmbedderResult} from './text_embedder_result';

export type {
  TextEmbedderOptions,
  TextEmbeddingType,
  TextFormatOptions,
  TextRole,
} from './text_embedder_options';
export type {Embedding, TextEmbedderResult} from './text_embedder_result';

// The OSS JS API does not support the builder pattern.
// tslint:disable:jspb-use-builder-pattern

const INPUT_STREAM = 'text_in';
const EMBEDDINGS_STREAM = 'embeddings_out';
const TEXT_EMBEDDER_CALCULATOR =
  'mediapipe.tasks.text.text_embedder.TextEmbedderGraph';
const SENTENCE_PIECE_MODEL_PATH = 'sentencepiece.model';

/**
 * Performs embedding extraction on text.
 */
export class TextEmbedder extends TaskRunner {
  private embeddingResult: TextEmbedderResult = {embeddings: []};
  private readonly options = new TextEmbedderGraphOptionsProto();

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text embedder from the provided options.
   * @param textEmbedderOptions The options for the text embedder. Note that
   *     either a path to the TFLite model or the model itself needs to be
   *     provided (via `baseOptions`).
   */
  static createFromOptions(
    textEmbedderOptions: TextEmbedderOptions,
  ): Promise<TextEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a new text embedder from the
   * provided options.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param textEmbedderOptions The options for the text embedder. Note that
   *     either a path to the TFLite model or the model itself needs to be
   *     provided (via `baseOptions`).
   */
  static createFromOptions(
    wasmFileset: WasmFileset,
    textEmbedderOptions: TextEmbedderOptions,
  ): Promise<TextEmbedder>;
  /** @export */
  static async createFromOptions(
    wasmFilesetOrOptions: WasmFileset | TextEmbedderOptions,
    textEmbedderOptions?: TextEmbedderOptions,
  ): Promise<TextEmbedder> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrOptions,
      textEmbedderOptions,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      TextEmbedder,
      /* canvas= */ null,
      fileset,
      value,
    );
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text embedder based on the provided model asset buffer.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<TextEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a new text embedder based on the
   * provided model asset buffer.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   */
  static createFromModelBuffer(
    wasmFileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<TextEmbedder>;
  /** @export */
  static async createFromModelBuffer(
    wasmFilesetOrBuffer:
      | WasmFileset
      | Uint8Array
      | ReadableStreamDefaultReader,
    modelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<TextEmbedder> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrBuffer,
      modelAssetBuffer,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      TextEmbedder,
      /* canvas= */ null,
      fileset,
      {baseOptions: {modelAssetBuffer: value}},
    );
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new text embedder based on the path to the model asset.
   * @param modelAssetPath The path to the TFLite model.
   */
  static createFromModelPath(
    modelAssetPath: string,
  ): Promise<TextEmbedder>;
  /**
   * Initializes the Wasm runtime and creates a new text embedder based on the
   * path to the model asset.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetPath The path to the TFLite model.
   */
  static createFromModelPath(
    wasmFileset: WasmFileset,
    modelAssetPath: string,
  ): Promise<TextEmbedder>;
  /** @export */
  static async createFromModelPath(
    wasmFilesetOrPath: WasmFileset | string,
    modelAssetPath?: string,
  ): Promise<TextEmbedder> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrPath,
      modelAssetPath,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      TextEmbedder,
      /* canvas= */ null,
      fileset,
      {baseOptions: {modelAssetPath: value}},
    );
  }

  /** @hideconstructor */
  constructor(
    wasmModule: WasmModule,
    glCanvas?: HTMLCanvasElement | OffscreenCanvas | null,
  ) {
    super(new CachedGraphRunner(wasmModule, glCanvas));
    this.options.setBaseOptions(new BaseOptionsProto());
  }

  protected override getTaskName(): string {
    return 'TextEmbedder';
  }

  /**
   * Sets new options for the text embedder.
   *
   * Calling `setOptions()` with a subset of options only affects those options.
   * You can reset an option back to its default value by explicitly setting it
   * to `undefined`.
   *
   * @export
   * @param options The options for the text embedder.
   */
  override setOptions(options: TextEmbedderOptions): Promise<void> {
    if (options.sentencePieceModelPath && options.sentencePieceModelBuffer) {
      throw new Error(
        'Cannot set both sentencePieceModelPath and sentencePieceModelBuffer',
      );
    }

    const applyEmbedderOptions = (): Promise<void> => {
      this.options.setEmbedderOptions(
        convertEmbedderOptionsToProto(
          options,
          this.options.getEmbedderOptions(),
        ),
      );
      return this.applyOptions(options);
    };

    if (options.sentencePieceModelPath) {
      return fetch(options.sentencePieceModelPath.toString())
        .then((response) => {
          if (!response.ok) {
            throw new Error(
              `Failed to fetch SentencePiece model: ${options.sentencePieceModelPath} (${response.status})`,
            );
          }
          return response.arrayBuffer();
        })
        .then((buffer) => {
          this.writeSentencePieceModelToFs(new Uint8Array(buffer));
          return applyEmbedderOptions();
        });
    } else if (options.sentencePieceModelBuffer instanceof Uint8Array) {
      this.setSentencePieceModel(options.sentencePieceModelBuffer);
    } else if (options.sentencePieceModelBuffer) {
      return streamToUint8Array(options.sentencePieceModelBuffer).then(
        (buffer) => {
          this.setSentencePieceModel(buffer);
          return applyEmbedderOptions();
        },
      );
    } else if (
      'sentencePieceModelPath' in options ||
      'sentencePieceModelBuffer' in options
    ) {
      this.clearSentencePieceModel();
    }

    return applyEmbedderOptions();
  }

  private setSentencePieceModel(modelPathOrBuffer: Uint8Array | string): void {
    // Support both JSPB and OSS google-protobuf/ProtobufJS (no getMutable*()).
    const externalFile =
      this.options.getSentencePieceModel() ?? new ExternalFile();
    if (typeof modelPathOrBuffer === 'string') {
      externalFile.setFileName(modelPathOrBuffer);
      externalFile.clearFileContent();
    } else {
      this.unlinkSentencePieceModelFromFs();
      externalFile.setFileContent(modelPathOrBuffer);
      externalFile.clearFileName();
    }
    this.options.setSentencePieceModel(externalFile);
  }

  private unlinkSentencePieceModelFromFs(): void {
    try {
      this.graphRunner.wasmModule.FS_unlink(`/${SENTENCE_PIECE_MODEL_PATH}`);
    } catch {
      // Ignore errors if file doesn't exist.
    }
  }

  private writeSentencePieceModelToFs(buffer: Uint8Array): void {
    // Try to delete file as we cannot overwrite an existing file
    // using our current API.
    this.unlinkSentencePieceModelFromFs();
    this.graphRunner.wasmModule.FS_createDataFile(
      '/',
      SENTENCE_PIECE_MODEL_PATH,
      buffer,
      /* canRead= */ true,
      /* canWrite= */ false,
      /* canOwn= */ true,
    );
    this.setSentencePieceModel(`/${SENTENCE_PIECE_MODEL_PATH}`);
  }

  private clearSentencePieceModel(): void {
    this.unlinkSentencePieceModelFromFs();
    this.options.clearSentencePieceModel();
  }

  protected override get baseOptions(): BaseOptionsProto {
    return this.options.getBaseOptions()!;
  }

  protected override set baseOptions(proto: BaseOptionsProto) {
    this.options.setBaseOptions(proto);
  }

  /**
   * Performs embedding extraction on the provided text and waits synchronously
   * for the response.
   *
   * @export
   * @param text The text to process.
   * @param formatOptions The formatting to apply to the input text.
   * @return The embedding results of the text
   */
  embed(text: string, formatOptions?: TextFormatOptions): TextEmbedderResult {
    const timestamp = this.getSyntheticTimestamp();
    this.startProcessing(timestamp);
    const inputText = formatOptions
      ? this.formatText(text, formatOptions)
      : text;
    this.graphRunner.addStringToStream(inputText, INPUT_STREAM, timestamp);
    this.finishProcessing(timestamp);
    return this.embeddingResult;
  }

  private formatText(text: string, options: TextFormatOptions): string {
    const type = options.type;
    const title =
      options.title && options.title.length > 0 ? options.title : 'none';
    const isQuery = options.textRole !== 'DOCUMENT';

    switch (type) {
      case 'RETRIEVAL_DOCUMENT':
        return `title: ${title} | text: ${text}`;
      case 'RETRIEVAL_QUERY':
        return `task: ${this.getTypeString(type)} | query: ${text}`;
      case 'QUESTION_ANSWERING':
      case 'FACT_CHECKING':
      case 'CODE_RETRIEVAL':
        if (isQuery) {
          return `task: ${this.getTypeString(type)} | query: ${text}`;
        } else {
          return `title: ${title} | text: ${text}`;
        }
      default:
        return `task: ${this.getTypeString(type)} | query: ${text}`;
    }
  }

  private getTypeString(type: TextEmbeddingType): string {
    switch (type) {
      case 'RETRIEVAL_QUERY':
        return 'search result';
      case 'SEMANTIC_SIMILARITY':
        return 'sentence similarity';
      case 'CLASSIFICATION':
        return 'classification';
      case 'CLUSTERING':
        return 'clustering';
      case 'QUESTION_ANSWERING':
        return 'question answering';
      case 'FACT_CHECKING':
        return 'fact checking';
      case 'CODE_RETRIEVAL':
        return 'code retrieval';
      default:
        return 'search result';
    }
  }

  /**
   * Utility function to compute cosine similarity[1] between two `Embedding`
   * objects.
   *
   * [1]: https://en.wikipedia.org/wiki/Cosine_similarity
   *
   * @export
   * @throws if the embeddings are of different types(float vs. quantized), have
   *     different sizes, or have an L2-norm of 0.
   */
  static cosineSimilarity(u: Embedding, v: Embedding): number {
    return computeCosineSimilarity(u, v);
  }

  /** Updates the MediaPipe graph configuration. */
  protected override refreshGraph(): void {
    const graphConfig = new CalculatorGraphConfig();
    graphConfig.addInputStream(INPUT_STREAM);
    graphConfig.addOutputStream(EMBEDDINGS_STREAM);

    const calculatorOptions = new CalculatorOptions();
    calculatorOptions.setExtension(
      TextEmbedderGraphOptionsProto.ext,
      this.options,
    );

    const embedderNode = new CalculatorGraphConfig.Node();
    embedderNode.setCalculator(TEXT_EMBEDDER_CALCULATOR);
    embedderNode.addInputStream('TEXT:' + INPUT_STREAM);
    embedderNode.addOutputStream('EMBEDDINGS:' + EMBEDDINGS_STREAM);
    embedderNode.setOptions(calculatorOptions);

    graphConfig.addNode(embedderNode);

    this.graphRunner.attachProtoListener(
      EMBEDDINGS_STREAM,
      (binaryProto, timestamp) => {
        const embeddingResult = EmbeddingResult.deserializeBinary(binaryProto);
        this.embeddingResult = convertFromEmbeddingResultProto(embeddingResult);
        this.setLatestOutputTimestamp(timestamp);
      },
    );
    this.graphRunner.attachEmptyPacketListener(
      EMBEDDINGS_STREAM,
      (timestamp) => {
        this.setLatestOutputTimestamp(timestamp);
      },
    );

    const binaryGraph = graphConfig.serializeBinary();
    this.setGraph(new Uint8Array(binaryGraph), /* isBinary= */ true);
  }
}


