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
import {ClassificationResult} from '../../../../tasks/cc/components/containers/proto/classifications_pb';
import {BaseOptions as BaseOptionsProto} from '../../../../tasks/cc/core/proto/base_options_pb';
import {TextClassifierGraphOptions} from '../../../../tasks/cc/text/text_classifier/proto/text_classifier_graph_options_pb';
import {convertClassifierOptionsToProto} from '../../../../tasks/web/components/processors/classifier_options';
import {convertFromClassificationResultProto} from '../../../../tasks/web/components/processors/classifier_result';
import {FilesetResolver} from '../../../../tasks/web/core/fileset_resolver';
import {resolveOptionalFileset} from '../../../../tasks/web/core/fileset_utils';
import {
  CachedGraphRunner,
  TaskRunner,
} from '../../../../tasks/web/core/task_runner';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {WasmModule} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url

import type {LanguageDetectorOptions} from './language_detector_options';
import type {LanguageDetectorResult} from './language_detector_result';

export type {LanguageDetectorOptions} from './language_detector_options';
export type {
  LanguageDetectorPrediction,
  LanguageDetectorResult,
} from './language_detector_result';

const INPUT_STREAM = 'text_in';
const CLASSIFICATIONS_STREAM = 'classifications_out';
const TEXT_CLASSIFIER_GRAPH =
  'mediapipe.tasks.text.text_classifier.TextClassifierGraph';

// The OSS JS API does not support the builder pattern.
// tslint:disable:jspb-use-builder-pattern

/** Predicts the language of an input text. */
export class LanguageDetector extends TaskRunner {
  private result: LanguageDetectorResult = {languages: []};
  private readonly options = new TextClassifierGraphOptions();

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new language detector from the provided options.
   * @param textClassifierOptions The options for the language detector. Note
   *     that either a path to the TFLite model or the model itself needs to be
   *     provided (via `baseOptions`).
   */
  static createFromOptions(
    textClassifierOptions: LanguageDetectorOptions,
  ): Promise<LanguageDetector>;
  /**
   * Initializes the Wasm runtime and creates a new language detector from the
   * provided options.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param textClassifierOptions The options for the language detector. Note
   *     that either a path to the TFLite model or the model itself needs to be
   *     provided (via `baseOptions`).
   */
  static createFromOptions(
    wasmFileset: WasmFileset,
    textClassifierOptions: LanguageDetectorOptions,
  ): Promise<LanguageDetector>;
  /** @export */
  static async createFromOptions(
    wasmFilesetOrOptions: WasmFileset | LanguageDetectorOptions,
    textClassifierOptions?: LanguageDetectorOptions,
  ): Promise<LanguageDetector> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrOptions,
      textClassifierOptions,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      LanguageDetector,
      /* canvas= */ null,
      fileset,
      value,
    );
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new language detector based on the provided model asset buffer.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<LanguageDetector>;
  /**
   * Initializes the Wasm runtime and creates a new language detector based on
   * the provided model asset buffer.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetBuffer An array or a stream containing a binary
   *    representation of the model.
   */
  static createFromModelBuffer(
    wasmFileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<LanguageDetector>;
  /** @export */
  static async createFromModelBuffer(
    wasmFilesetOrBuffer:
      | WasmFileset
      | Uint8Array
      | ReadableStreamDefaultReader,
    modelAssetBuffer?: Uint8Array | ReadableStreamDefaultReader,
  ): Promise<LanguageDetector> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrBuffer,
      modelAssetBuffer,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      LanguageDetector,
      /* canvas= */ null,
      fileset,
      {baseOptions: {modelAssetBuffer: value}},
    );
  }

  /**
   * Initializes the Wasm runtime using the default Text fileset and creates a
   * new language detector based on the path to the model asset.
   * @param modelAssetPath The path to the model asset.
   */
  static createFromModelPath(
    modelAssetPath: string,
  ): Promise<LanguageDetector>;
  /**
   * Initializes the Wasm runtime and creates a new language detector based on
   * the path to the model asset.
   * @param wasmFileset A configuration object that provides the location of the
   *     Wasm binary and its loader.
   * @param modelAssetPath The path to the model asset.
   */
  static createFromModelPath(
    wasmFileset: WasmFileset,
    modelAssetPath: string,
  ): Promise<LanguageDetector>;
  /** @export */
  static async createFromModelPath(
    wasmFilesetOrPath: WasmFileset | string,
    modelAssetPath?: string,
  ): Promise<LanguageDetector> {
    const {fileset, value} = await resolveOptionalFileset(
      wasmFilesetOrPath,
      modelAssetPath,
      () => FilesetResolver.forTextTasks(),
    );
    return TaskRunner.createInstance(
      LanguageDetector,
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
    return 'LanguageDetector';
  }

  /**
   * Sets new options for the language detector.
   *
   * Calling `setOptions()` with a subset of options only affects those options.
   * You can reset an option back to its default value by explicitly setting it
   * to `undefined`.
   *
   * @export
   * @param options The options for the language detector.
   */
  override setOptions(options: LanguageDetectorOptions): Promise<void> {
    this.options.setClassifierOptions(
      convertClassifierOptionsToProto(
        options,
        this.options.getClassifierOptions(),
      ),
    );
    return this.applyOptions(options);
  }

  protected override get baseOptions(): BaseOptionsProto {
    return this.options.getBaseOptions()!;
  }

  protected override set baseOptions(proto: BaseOptionsProto) {
    this.options.setBaseOptions(proto);
  }

  /**
   * Predicts the language of the input text.
   *
   * @export
   * @param text The text to process.
   * @return The languages detected in the input text.
   */
  detect(text: string): LanguageDetectorResult {
    this.result = {languages: []};
    const timestamp = this.getSyntheticTimestamp();
    this.startProcessing(timestamp);
    this.graphRunner.addStringToStream(text, INPUT_STREAM, timestamp);
    this.finishProcessing(timestamp);
    return this.result;
  }

  /** Updates the MediaPipe graph configuration. */
  protected override refreshGraph(): void {
    const graphConfig = new CalculatorGraphConfig();
    graphConfig.addInputStream(INPUT_STREAM);
    graphConfig.addOutputStream(CLASSIFICATIONS_STREAM);

    const calculatorOptions = new CalculatorOptions();
    calculatorOptions.setExtension(
      TextClassifierGraphOptions.ext,
      this.options,
    );

    const classifierNode = new CalculatorGraphConfig.Node();
    classifierNode.setCalculator(TEXT_CLASSIFIER_GRAPH);
    classifierNode.addInputStream('TEXT:' + INPUT_STREAM);
    classifierNode.addOutputStream('CLASSIFICATIONS:' + CLASSIFICATIONS_STREAM);
    classifierNode.setOptions(calculatorOptions);

    graphConfig.addNode(classifierNode);

    this.graphRunner.attachProtoListener(
      CLASSIFICATIONS_STREAM,
      (binaryProto, timestamp) => {
        const {classifications} = convertFromClassificationResultProto(
          ClassificationResult.deserializeBinary(binaryProto),
        );
        if (classifications.length !== 1) {
          throw new Error(
            `Expected 1 classification head, got ${classifications.length}`,
          );
        }
        this.result.languages = classifications[0].categories.map((c) => {
          return {languageCode: c.categoryName, probability: c.score};
        });
        this.setLatestOutputTimestamp(timestamp);
      },
    );
    this.graphRunner.attachEmptyPacketListener(
      CLASSIFICATIONS_STREAM,
      (timestamp) => {
        this.setLatestOutputTimestamp(timestamp);
      },
    );

    const binaryGraph = graphConfig.serializeBinary();
    this.setGraph(new Uint8Array(binaryGraph), /* isBinary= */ true);
  }
}


