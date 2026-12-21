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
import 'jasmine';

// Placeholder for internal dependency on encodeByteArray
import {InferenceCalculatorOptions} from '../../../calculators/tensor/inference_calculator_pb';
import {GpuOrigin as GpuOriginProto} from '../../../gpu/gpu_origin_pb';
import {BaseOptions as BaseOptionsProto} from '../../../tasks/cc/core/proto/base_options_pb';
import {TaskRunner} from '../../../tasks/web/core/task_runner';
import {
  createSpyWasmModule,
  SpyWasmModule,
} from '../../../tasks/web/core/task_runner_test_utils';
import * as graphRunner from '../../../web/graph_runner/graph_runner';
import {ErrorListener} from '../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource URL builder

import {FilesetResolver} from './fileset_resolver';
import {CachedGraphRunner, createTaskRunner} from './task_runner';
import type {TaskRunnerOptions} from './task_runner_options';
import {WasmFileset} from './wasm_fileset';

type Writeable<T> = {
  -readonly [P in keyof T]: T[P];
};

class TaskRunnerFake extends TaskRunner {
  private errorListener: ErrorListener | undefined;
  private errors: string[] = [];

  baseOptions = new BaseOptionsProto();

  static createFake(): TaskRunnerFake {
    return new TaskRunnerFake();
  }

  constructor() {
    super(
      jasmine.createSpyObj<CachedGraphRunner>([
        'setAutoRenderToScreen',
        'setGraph',
        'finishProcessing',
        'registerModelResourcesGraphService',
        'attachErrorListener',
        'getMediapipeApiKey',
        'addBoolToStream',
      ]),
    );
    const graphRunner = this.graphRunner as jasmine.SpyObj<
      Writeable<CachedGraphRunner>
    >;
    expect(graphRunner.setAutoRenderToScreen).toHaveBeenCalled();
    graphRunner.attachErrorListener.and.callFake((listener) => {
      this.errorListener = listener;
    });
    graphRunner.setGraph.and.callFake(() => {
      this.throwErrors();
    });
    graphRunner.finishProcessing.and.callFake(() => {
      this.throwErrors();
    });
    graphRunner.wasmModule = createSpyWasmModule();
  }

  get wasmModule(): SpyWasmModule {
    return this.graphRunner.wasmModule as SpyWasmModule;
  }

  enqueueError(message: string): void {
    this.errors.push(message);
  }

  override finishProcessing(timestamp: number): void {
    super.finishProcessing(timestamp);
  }

  override setLatestOutputTimestamp(timestamp: number): void {
    super.setLatestOutputTimestamp(timestamp);
  }

  override getSyntheticTimestamp(): number {
    return super.getSyntheticTimestamp();
  }

  override freeKeepaliveStreams(): void {
    super.freeKeepaliveStreams();
  }

  get fakeGraphRunner(): jasmine.SpyObj<Writeable<CachedGraphRunner>> {
    return this.graphRunner as jasmine.SpyObj<Writeable<CachedGraphRunner>>;
  }

  override getTaskName(): string {
    return 'TaskRunnerFake';
  }

  override refreshGraph(): void {}

  override setGraph(graphData: Uint8Array, isBinary: boolean): void {
    super.setGraph(graphData, isBinary);
    expect(
      this.graphRunner.registerModelResourcesGraphService,
    ).toHaveBeenCalled();
  }

  setOptions(options: TaskRunnerOptions, useLitert = false): Promise<void> {
    return this.applyOptions(
      options,
      /* loadTfliteModel= */ true,
      /* isLiteRtLmModel= */ false,
      useLitert,
    );
  }

  private throwErrors(): void {
    expect(this.errorListener).toBeDefined();
    for (const error of this.errors) {
      this.errorListener!(/* errorCode= */ -1, error);
    }
    this.errors = [];
  }
}

describe('TaskRunner', () => {
  const mockBytes = new Uint8Array([0, 1, 2, 3]);
  const mockBytesResult = {
    modelAsset: {
      fileContent: Buffer.from(mockBytes).toString('base64'),
      fileName: undefined,
      fileDescriptorMeta: undefined,
      filePointerMeta: undefined,
    },
    useStreamMode: false,
    acceleration: {
      xnnpack: undefined,
      gpu: undefined,
      litert: undefined,
      tflite: {},
      nnapi: undefined,
    },
    gpuOrigin: GpuOriginProto.Mode.TOP_LEFT,
  };
  const mockBytesResultWithGpuDelegate = {
    ...mockBytesResult,
    acceleration: {
      xnnpack: undefined,
      gpu: {
        useAdvancedGpuApi: false,
        api: InferenceCalculatorOptions.Delegate.Gpu.Api.ANY,
        allowPrecisionLoss: true,
        cachedKernelPath: undefined,
        serializedModelDir: undefined,
        cacheWritingBehavior:
          InferenceCalculatorOptions.Delegate.Gpu.CacheWritingBehavior
            .WRITE_OR_ERROR,
        modelToken: undefined,
        usage:
          InferenceCalculatorOptions.Delegate.Gpu.InferenceUsage
            .SUSTAINED_SPEED,
        webnn: undefined,
      },
      litert: undefined,
      tflite: undefined,
      nnapi: undefined,
    },
  };
  const mockFileResult = {
    modelAsset: {
      fileContent: '',
      fileName: '/model.dat',
      fileDescriptorMeta: undefined,
      filePointerMeta: undefined,
    },
    useStreamMode: false,
    acceleration: {
      xnnpack: undefined,
      gpu: undefined,
      litert: undefined,
      tflite: {},
      nnapi: undefined,
    },
    gpuOrigin: GpuOriginProto.Mode.TOP_LEFT,
  };

  let fetchSpy: jasmine.Spy;
  let taskRunner: TaskRunnerFake;
  let fetchStatus: number;
  let locator: graphRunner.FileLocator | undefined;

  let oldCreate = graphRunner.createMediaPipeLib;

  beforeEach(() => {
    fetchStatus = 200;
    fetchSpy = jasmine.createSpy().and.callFake(async (url) => {
      return {
        arrayBuffer: () => mockBytes.buffer,
        ok: fetchStatus === 200,
        status: fetchStatus,
      } as unknown as Response;
    });
    globalThis.fetch = fetchSpy;

    // Monkeypatch an exported static method for testing!
    oldCreate = graphRunner.createMediaPipeLib;
    locator = undefined;
    (graphRunner as {createMediaPipeLib: Function}).createMediaPipeLib = jasmine
      .createSpy()
      .and.callFake(
        (type, wasmLoaderPath, assetLoaderPath, canvas, fileLocator) => {
          locator = fileLocator;
          // tslint:disable-next-line:no-any Monkeypatching for test mocks.
          return Promise.resolve(taskRunner as any);
        },
      );

    taskRunner = TaskRunnerFake.createFake();
  });

  afterEach(() => {
    // Restore the monkeypatch.
    (graphRunner as {createMediaPipeLib: Function}).createMediaPipeLib =
      oldCreate;
  });

  it('constructs with useful file locators for asset.data files', () => {
    const fileset: WasmFileset = {
      wasmLoaderPath: `wasm.js`,
      wasmBinaryPath: `a/b/c/wasm.wasm`,
      assetLoaderPath: `asset.js`,
      assetBinaryPath: `a/b/c/asset.data`,
    };

    const options = {
      baseOptions: {
        modelAssetPath: `modelAssetPath`,
      },
    };

    const runner = createTaskRunner(TaskRunnerFake, null, fileset, options);
    expect(runner).toBeDefined();
    expect(locator).toBeDefined();
    expect(locator?.locateFile('wasm.wasm')).toEqual('a/b/c/wasm.wasm');
    expect(locator?.locateFile('asset.data')).toEqual('a/b/c/asset.data');
    expect(locator?.locateFile('unknown')).toEqual('unknown');
  });

  it('constructs without useful file locators with no asset.data file', () => {
    const fileset: WasmFileset = {
      wasmLoaderPath: `wasm.js`,
      wasmBinaryPath: `a/b/c/wasm.wasm`,
      assetLoaderPath: `asset.js`,
      // No path to the assets binary.
    };

    const options = {
      baseOptions: {
        modelAssetPath: `modelAssetPath`,
      },
    };

    const runner = createTaskRunner(TaskRunnerFake, null, fileset, options);
    expect(runner).toBeDefined();
    expect(locator).toBeDefined();
    expect(locator?.locateFile('wasm.wasm')).toEqual('a/b/c/wasm.wasm');
    expect(locator?.locateFile('asset.data')).toEqual('asset.data');
    expect(locator?.locateFile('unknown')).toEqual('unknown');
  });

  it('handles errors during graph update', () => {
    taskRunner.enqueueError('Test error');

    expect(() => {
      taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    }).toThrowError('Test error');
  });

  it('handles errors during graph execution', () => {
    taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);

    taskRunner.enqueueError('Test error');

    expect(() => {
      taskRunner.finishProcessing(0);
    }).toThrowError('Test error');
  });

  it('can handle multiple errors', () => {
    taskRunner.enqueueError('Test error 1');
    taskRunner.enqueueError('Test error 2');

    expect(() => {
      taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    }).toThrowError(/Test error 1, Test error 2/);
  });

  it('clears errors once thrown', () => {
    taskRunner.enqueueError('Test error');

    expect(() => {
      taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    }).toThrowError(/Test error/);

    expect(() => {
      taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    }).not.toThrow();
  });

  it('resets latestOutputTimestamp when graph is replaced', () => {
    taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    taskRunner.setLatestOutputTimestamp(10000);

    taskRunner.setGraph(new Uint8Array(0), /* isBinary= */ true);
    taskRunner.setLatestOutputTimestamp(33);
    taskRunner.freeKeepaliveStreams();

    expect(taskRunner.getSyntheticTimestamp()).toBe(34);
    expect(taskRunner.fakeGraphRunner.addBoolToStream).toHaveBeenCalledOnceWith(
      true,
      'free_memory',
      33,
    );
  });

  it('verifies that at least one model asset option is provided', () => {
    expect(() => {
      taskRunner.setOptions({});
    }).toThrowError(
      /Either baseOptions.modelAssetPath or baseOptions.modelAssetBuffer must be set/,
    );
  });

  it('verifies that no more than one model asset option is provided', () => {
    expect(() => {
      taskRunner.setOptions({
        baseOptions: {
          modelAssetPath: `foo`,
          modelAssetBuffer: new Uint8Array([]),
        },
      });
    }).toThrowError(
      /Cannot set both baseOptions.modelAssetPath and baseOptions.modelAssetBuffer/,
    );
  });

  it("doesn't require model once it is configured", async () => {
    await taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
    });
    expect(() => {
      taskRunner.setOptions({});
    }).not.toThrowError();
  });

  it('writes model to file system', async () => {
    await taskRunner.setOptions({
      baseOptions: {modelAssetPath: `foo`},
    });

    expect(fetchSpy).toHaveBeenCalled();
    expect(taskRunner.wasmModule.FS_createDataFile).toHaveBeenCalledOnceWith(
      '/',
      'model.dat',
      mockBytes,
      /* canRead= */ true,
      /* canWrite= */ false,
      /* canOwn= */ true,
    );
    expect(taskRunner.baseOptions.toObject()).toEqual(mockFileResult);
  });

  it('does not download model when bytes are provided', async () => {
    await taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
    });

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
  });

  describe('LiteRT delegate migration', () => {
    function optionsWith(delegate?: 'CPU' | 'GPU') {
      return {
        baseOptions: {
          modelAssetBuffer: new Uint8Array(mockBytes),
          ...(delegate ? {delegate} : {}),
        },
      };
    }

    it('stays on the TFLite delegate by default', async () => {
      await taskRunner.setOptions(optionsWith());

      const acceleration = taskRunner.baseOptions.getAcceleration()!;
      expect(acceleration.hasTflite()).toBe(true);
      expect(acceleration.hasLitert()).toBe(false);
    });

    it('routes the default CPU path to LiteRT when useLitert is set', async () => {
      await taskRunner.setOptions(optionsWith(), /* useLitert= */ true);

      const acceleration = taskRunner.baseOptions.getAcceleration()!;
      // `delegate` is a oneof, so selecting LiteRT must clear TFLite.
      expect(acceleration.hasTflite()).toBe(false);
      expect(acceleration.hasLitert()).toBe(true);
      expect(acceleration.getLitert()!.hasCpu()).toBe(true);
      expect(acceleration.getLitert()!.hasGpu()).toBe(false);
    });

    it('routes GPU to LiteRT without a CPU fallback', async () => {
      await taskRunner.setOptions(optionsWith('GPU'), /* useLitert= */ true);

      const acceleration = taskRunner.baseOptions.getAcceleration()!;
      expect(acceleration.hasGpu()).toBe(false);
      expect(acceleration.hasLitert()).toBe(true);
      expect(acceleration.getLitert()!.hasGpu()).toBe(true);
      // A GPU request must be GPU-only: LiteRT treats the accelerator set as
      // the backends it is allowed to use, so permitting CPU would let the
      // model silently run on CPU instead of failing.
      expect(acceleration.getLitert()!.hasCpu()).toBe(false);
    });

    it('keeps the GPU selection when later options omit the delegate', async () => {
      await taskRunner.setOptions(optionsWith('GPU'), /* useLitert= */ true);
      await taskRunner.setOptions(optionsWith(), /* useLitert= */ true);

      const litert = taskRunner.baseOptions.getAcceleration()!.getLitert()!;
      expect(litert.hasGpu()).toBe(true);
    });

    it('downgrades to CPU when the delegate is explicitly changed to CPU', async () => {
      await taskRunner.setOptions(optionsWith('GPU'), /* useLitert= */ true);
      await taskRunner.setOptions(optionsWith('CPU'), /* useLitert= */ true);

      const litert = taskRunner.baseOptions.getAcceleration()!.getLitert()!;
      expect(litert.hasGpu()).toBe(false);
      expect(litert.hasCpu()).toBe(true);
    });
  });

  it('can read from ReadableStreamDefaultReader (with empty data)', async () => {
    if (typeof ReadableStream === 'undefined') return; // No Node support

    const readableStream = new ReadableStream({
      start(controller) {
        controller.close();
      },
    });
    await taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: readableStream.getReader()},
    });

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(taskRunner.baseOptions.toObject().modelAsset?.fileContent).toEqual(
      '',
    );
  });

  it('can read from ReadableStreamDefaultReader (with one chunk)', async () => {
    if (typeof ReadableStream === 'undefined') return; // No Node support

    const bytes = new Uint8Array(mockBytes);
    const readableStream = new ReadableStream({
      start(controller) {
        controller.enqueue(bytes);
        controller.close();
      },
    });
    await taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: readableStream.getReader()},
    });

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
  });

  it('can read from ReadableStreamDefaultReader (with two chunks)', async () => {
    if (typeof ReadableStream === 'undefined') return; // No Node support

    const readableStream = new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array([0, 1]));
        controller.enqueue(new Uint8Array([2, 3]));
        controller.close();
      },
    });
    await taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: readableStream.getReader()},
    });

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
  });

  it('changes model synchronously when bytes are provided', () => {
    const resolvedPromise = taskRunner.setOptions({
      baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
    });

    // Check that the change has been applied even though we do not await the
    // above Promise
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
    return resolvedPromise;
  });

  it('returns custom error if model download failed', () => {
    fetchStatus = 404;
    return expectAsync(
      taskRunner.setOptions({
        baseOptions: {modelAssetPath: `notfound.tflite`},
      }),
    ).toBeRejectedWithError('Failed to fetch model: notfound.tflite (404)');
  });

  it('can enable CPU delegate', async () => {
    await taskRunner.setOptions({
      baseOptions: {
        modelAssetBuffer: new Uint8Array(mockBytes),
        delegate: 'CPU',
      },
    });
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
  });

  it('can enable GPU delegate', async () => {
    await taskRunner.setOptions({
      baseOptions: {
        modelAssetBuffer: new Uint8Array(mockBytes),
        delegate: 'GPU',
      },
    });
    expect(taskRunner.baseOptions.toObject()).toEqual(
      mockBytesResultWithGpuDelegate,
    );
  });

  it('can reset delegate', async () => {
    await taskRunner.setOptions({
      baseOptions: {
        modelAssetBuffer: new Uint8Array(mockBytes),
        delegate: 'GPU',
      },
    });
    // Clear delegate
    await taskRunner.setOptions({baseOptions: {delegate: undefined}});
    expect(taskRunner.baseOptions.toObject()).toEqual(mockBytesResult);
  });

  it('keeps delegate if not provided', async () => {
    await taskRunner.setOptions({
      baseOptions: {
        modelAssetBuffer: new Uint8Array(mockBytes),
        delegate: 'GPU',
      },
    });
    await taskRunner.setOptions({baseOptions: {}});
    expect(taskRunner.baseOptions.toObject()).toEqual(
      mockBytesResultWithGpuDelegate,
    );
  });

  describe('Cross-Origin Storage', () => {
    const validSha256 = 'a'.repeat(64);
    let originalNavigatorDescriptor: PropertyDescriptor | undefined;

    beforeEach(() => {
      originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(
        globalThis,
        'navigator',
      );
    });

    afterEach(() => {
      if (originalNavigatorDescriptor) {
        Object.defineProperty(
          globalThis,
          'navigator',
          originalNavigatorDescriptor,
        );
      } else {
        Reflect.deleteProperty(globalThis, 'navigator');
      }
    });

    it('leaves FilesetResolver filesets without crossOriginStorage by default', async () => {
      const fileset = await FilesetResolver.forVisionTasks(
        `https://example.com/wasm`,
      );

      expect(fileset.wasmLoaderPath.toString()).toEqual(
        'https://example.com/wasm/vision_wasm_internal.js',
      );
      expect(fileset.wasmBinaryPath.toString()).toEqual(
        'https://example.com/wasm/vision_wasm_internal.wasm',
      );
      expect(fileset.crossOriginStorage).toBeUndefined();
    });

    it('forwards FilesetResolver crossOriginStorage override to fileLocator', async () => {
      const fileset = await FilesetResolver.forVisionTasks(
        `https://example.com/wasm`,
      );
      fileset.crossOriginStorage = '*';

      const runner = await createTaskRunner(TaskRunnerFake, null, fileset, {
        baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
      });

      expect(runner).toBeDefined();
      expect(locator?.crossOriginStorage).toEqual('*');
    });

    it('resolves default FilesetResolver paths when basePath is omitted', async () => {
      const fileset = await FilesetResolver.forVisionTasks();

      const loaderPath = fileset.wasmLoaderPath.toString();
      const binaryPath = fileset.wasmBinaryPath.toString();
      expect(loaderPath).not.toContain('__MEDIAPIPE_VERSION__');
      expect(loaderPath).toMatch(
        /^(\/|https:\/\/www\.gstatic\.com\/mediapipe\/tasks-vision\/\d+\.\d+\.\d+\/)vision_wasm_internal\.js$/,
      );
      expect(binaryPath).toEqual(loaderPath.replace(/\.js$/, '.wasm'));
      expect(fileset.crossOriginStorage).toEqual(
        loaderPath.startsWith('https://www.gstatic.com/') ? '*' : undefined,
      );
    });

    it('resolves default FilesetResolver.forMaskTracker paths under tasks-vision when basePath is omitted', async () => {
      const fileset = await FilesetResolver.forMaskTracker();

      const loaderPath = fileset.wasmLoaderPath.toString();
      const binaryPath = fileset.wasmBinaryPath.toString();
      expect(loaderPath).not.toContain('__MEDIAPIPE_VERSION__');
      expect(loaderPath).toMatch(
        /^(\/|https:\/\/www\.gstatic\.com\/mediapipe\/tasks-vision\/\d+\.\d+\.\d+\/)mask_tracker_wasm_internal\.js$/,
      );
      expect(binaryPath).toEqual(loaderPath.replace(/\.js$/, '.wasm'));
      expect(fileset.crossOriginStorage).toEqual(
        loaderPath.startsWith('https://www.gstatic.com/') ? '*' : undefined,
      );
    });

    it('leaves FilesetResolver.forMaskTracker without crossOriginStorage when basePath is provided', async () => {
      const fileset = await FilesetResolver.forMaskTracker(
        `https://example.com/wasm`,
      );

      expect(fileset.wasmLoaderPath.toString()).toEqual(
        'https://example.com/wasm/mask_tracker_wasm_internal.js',
      );
      expect(fileset.wasmBinaryPath.toString()).toEqual(
        'https://example.com/wasm/mask_tracker_wasm_internal.wasm',
      );
      expect(fileset.crossOriginStorage).toBeUndefined();
    });

    it('leaves omitted manual WasmFileset crossOriginStorage unset on fileLocator', async () => {
      const manualFileset: WasmFileset = {
        wasmLoaderPath: `wasm.js`,
        wasmBinaryPath: `a/b/c/wasm.wasm`,
      };

      const runner = await createTaskRunner(
        TaskRunnerFake,
        null,
        manualFileset,
        {baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)}},
      );

      expect(runner).toBeDefined();
      expect(locator?.crossOriginStorage).toBeUndefined();
    });

    it('forwards explicit manual WasmFileset crossOriginStorage to fileLocator', async () => {
      const fileset: WasmFileset = {
        wasmLoaderPath: `wasm.js`,
        wasmBinaryPath: `a/b/c/wasm.wasm`,
        crossOriginStorage: false,
      };

      const runner = await createTaskRunner(TaskRunnerFake, null, fileset, {
        baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
      });

      expect(runner).toBeDefined();
      expect(locator?.crossOriginStorage).toBeFalse();
    });

    it('rejects crossOriginStorage without modelAssetSha256', () => {
      expect(() => {
        taskRunner.setOptions({
          baseOptions: {
            modelAssetPath: `model.tflite`,
            crossOriginStorage: '*',
          },
        });
      }).toThrowError(/requires baseOptions\.modelAssetSha256/);
    });

    it('rejects crossOriginStorage on a later setOptions call without modelAssetPath', async () => {
      await taskRunner.setOptions({
        baseOptions: {modelAssetBuffer: new Uint8Array(mockBytes)},
      });
      expect(() => {
        taskRunner.setOptions({
          baseOptions: {crossOriginStorage: 'same-site'},
        });
      }).toThrowError(
        /requires baseOptions\.modelAssetPath and baseOptions\.modelAssetSha256/,
      );
    });

    it('loads modelAssetPath from COS hit without calling fetch', async () => {
      const copy = new Uint8Array(mockBytes);
      Object.defineProperty(globalThis, 'navigator', {
        value: {
          crossOriginStorage: {
            getFileHandle: jasmine
              .createSpy<
                () => Promise<{
                  getFile: () => Promise<{
                    arrayBuffer: () => Promise<ArrayBuffer>;
                  }>;
                }>
              >('getFileHandle')
              .and.resolveTo({
                getFile: async () => ({arrayBuffer: async () => copy.buffer}),
              }),
          },
        },
        configurable: true,
        writable: true,
      });

      await taskRunner.setOptions({
        baseOptions: {
          modelAssetPath: `https://example.com/model.task`,
          modelAssetSha256: validSha256,
          crossOriginStorage: '*',
        },
      });

      expect(fetchSpy).not.toHaveBeenCalled();
      expect(taskRunner.wasmModule.FS_createDataFile).toHaveBeenCalledOnceWith(
        '/',
        'model.dat',
        mockBytes,
        /* canRead= */ true,
        /* canWrite= */ false,
        /* canOwn= */ true,
      );
    });

    it('rejects on SHA-256 mismatch when COS is available', async () => {
      const notFound = new Error('Not found');
      notFound.name = 'NotFoundError';
      const dataError = new Error('Hash mismatch');
      dataError.name = 'DataError';
      Object.defineProperty(globalThis, 'navigator', {
        value: {
          crossOriginStorage: {
            getFileHandle: jasmine
              .createSpy<
                (
                  hash: unknown,
                  opts?: {create?: boolean},
                ) => Promise<{
                  createWritable: () => Promise<{
                    write: () => Promise<void>;
                    close: () => Promise<void>;
                  }>;
                }>
              >('getFileHandle')
              .and.callFake(
                async (_hash: unknown, opts?: {create?: boolean}) => {
                  if (!opts?.create) {
                    throw notFound;
                  }
                  return {
                    createWritable: async () => ({
                      write: async () => {},
                      close: async () => {
                        throw dataError;
                      },
                    }),
                  };
                },
              ),
          },
        },
        configurable: true,
        writable: true,
      });

      await expectAsync(
        taskRunner.setOptions({
          baseOptions: {
            modelAssetPath: `https://example.com/bad.task`,
            modelAssetSha256: validSha256,
            crossOriginStorage: '*',
          },
        }),
      ).toBeRejectedWithError(/SHA-256 mismatch.*bad\.task/);
    });
  });
});
