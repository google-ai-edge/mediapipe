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

import 'jasmine';

import {
  MaskTracker,
  WasmFileset,
} from '../../../../tasks/web/vision/mask_tracker/mask_tracker';
// Placeholder for internal dependency on trusted resource URL builder

// These tests run in NodeJS against a fake Wasm module. They cover what the
// TypeScript layer does: how it passes options and selections to the Wasm
// exports, how it reads results, how it reports errors, and in which order it
// enters Wasm. They do not run the tracker itself.

const globals = globalThis as unknown as Record<string, unknown>;

/** The arguments of one call of a Wasm export. */
interface WasmCall {
  ident: string;
  args: number[];
}

interface FakeObject {
  id: number;
  score: number;
  iouPrediction: number;
  box: [number, number, number, number];
}

const HANDLE = 4242;
// The code of absl::StatusCode::kInvalidArgument.
const INVALID_ARGUMENT = 3;
const CATEGORY_MASK_PTR = 32;

/** Stands in for the Emscripten module of mask_tracker_wasm.cc. */
class FakeWasmModule {
  private readonly buffer = new ArrayBuffer(1 << 16);
  readonly HEAPU8 = new Uint8Array(this.buffer);
  readonly HEAP32 = new Int32Array(this.buffer);
  readonly HEAPF32 = new Float32Array(this.buffer);
  preinitializedWebGPUDevice?: GPUDevice;
  // Set by the tracker. The exports that fail call it before they return.
  errorListener?: (code: number, message: string) => void;

  readonly calls: WasmCall[] = [];
  readonly freed: number[] = [];
  private nextPtr = 1024;

  // What the exports return. An export that returns 0 first reports
  // `lastError`, or `lastTrackError` for mask_tracker_track_for_video, to the
  // error listener.
  lastError = '';
  lastTrackError = '';
  // Whether _malloc() fails.
  failMalloc = false;
  createResult = HANDLE;
  addObjectResult = 1;
  updateObjectResult = 1;
  supportsStrokes = false;
  trackResult = 1;
  objects: FakeObject[] = [];
  maskWidth = 0;
  maskHeight = 0;
  hasCategoryMask = false;

  // What the exports found in the heap when they were called.
  modelBytes: number[] = [];
  maskColors: number[] = [];
  points: number[] = [];
  // The number of points of each stroke, and the [x, y] of all stroke points.
  strokeCounts: number[] = [];
  strokePoints: number[] = [];
  // Copies of the RGBA pixel buffers seen by each track_for_video call.
  readonly trackedFrames: number[][] = [];

  // With `holdTracks`, a mask_tracker_track_for_video call stays suspended
  // until its entry in `releaseTrack` is called.
  holdTracks = false;
  readonly releaseTrack: Array<() => void> = [];
  // If set, mask_tracker_track_for_video pushes `lastTrackError` and rejects.
  rejectTrackWith?: Error;
  // If true, mask_tracker_close throws an error.
  throwOnClose = false;

  malloc(size: number): number {
    if (this.failMalloc) return 0;
    const ptr = this.nextPtr;
    this.nextPtr += (size + 7) & ~7;
    return ptr;
  }

  free(ptr: number): void {
    this.freed.push(ptr);
  }

  // Returns `result`, after reporting `error` if `result` is 0.
  private report(result: number, error: string): number {
    if (!result) {
      this.errorListener?.(INVALID_ARGUMENT, error);
    }
    return result;
  }

  /**
   * Returns this module with the functions under their Emscripten names, which
   * do not follow the TypeScript naming style.
   */
  asEmscriptenModule(): FakeWasmModule {
    return Object.assign(this, {
      '_malloc': (size: number) => this.malloc(size),
      '_free': (ptr: number) => {
        this.free(ptr);
      },
    });
  }

  callsOf(ident: string): WasmCall[] {
    return this.calls.filter((call) => call.ident === ident);
  }

  ccall(
    ident: string,
    returnType: string | null,
    argTypes: string[],
    args: unknown[],
    opts?: {async?: boolean},
  ): unknown {
    const a = args as number[];
    this.calls.push({ident, args: [...a]});
    switch (ident) {
      case 'mask_tracker_create':
        this.modelBytes = Array.from(this.HEAPU8.subarray(a[0], a[0] + a[1]));
        this.maskColors = Array.from(
          this.HEAPF32.subarray(a[5] >> 2, (a[5] >> 2) + a[6] * 4),
        );
        return Promise.resolve(this.report(this.createResult, this.lastError));
      case 'mask_tracker_add_object':
      case 'mask_tracker_update_object':
        this.points = Array.from(
          this.HEAPF32.subarray(a[2] >> 2, (a[2] >> 2) + a[3] * 3),
        );
        return this.report(
          ident === 'mask_tracker_add_object'
            ? this.addObjectResult
            : this.updateObjectResult,
          this.lastError,
        );
      case 'mask_tracker_add_object_from_strokes':
      case 'mask_tracker_update_object_from_strokes': {
        this.strokeCounts = Array.from(
          this.HEAP32.subarray(a[3] >> 2, (a[3] >> 2) + a[4] + a[5]),
        );
        let pointCount = 0;
        for (const count of this.strokeCounts) {
          pointCount += count;
        }
        this.strokePoints = Array.from(
          this.HEAPF32.subarray(a[2] >> 2, (a[2] >> 2) + pointCount * 2),
        );
        return this.report(
          ident === 'mask_tracker_add_object_from_strokes'
            ? this.addObjectResult
            : this.updateObjectResult,
          this.lastError,
        );
      }
      case 'mask_tracker_supports_strokes':
        return this.supportsStrokes ? 1 : 0;
      case 'mask_tracker_remove_object':
      case 'mask_tracker_reset':
        return 1;
      case 'mask_tracker_track_for_video':
        this.trackedFrames.push(
          Array.from(this.HEAPU8.subarray(a[1], a[1] + a[2])),
        );
        if (this.rejectTrackWith) {
          const error = this.rejectTrackWith;
          this.rejectTrackWith = undefined;
          if (this.lastTrackError) {
            this.errorListener?.(INVALID_ARGUMENT, this.lastTrackError);
          }
          return Promise.reject(error);
        }
        if (!this.holdTracks) {
          return Promise.resolve(
            this.report(this.trackResult, this.lastTrackError),
          );
        }
        return new Promise<number>((resolve) => {
          this.releaseTrack.push(() => {
            resolve(this.report(this.trackResult, this.lastTrackError));
          });
        });
      case 'mask_tracker_result_object_count':
        return this.objects.length;
      case 'mask_tracker_result_object_meta': {
        const object = this.objects[a[1]];
        this.HEAP32[a[2] >> 2] = object.id;
        this.HEAPF32.set(
          [object.score, object.iouPrediction, ...object.box],
          a[3] >> 2,
        );
        return 1;
      }
      case 'mask_tracker_result_mask_width':
        return this.maskWidth;
      case 'mask_tracker_result_mask_height':
        return this.maskHeight;
      case 'mask_tracker_result_category_mask_ptr':
        return this.hasCategoryMask ? CATEGORY_MASK_PTR : 0;
      case 'mask_tracker_result_object_mask_ptr':
        return 0;
      case 'mask_tracker_close':
        if (this.throwOnClose) {
          throw new Error('Wasm close trap');
        }
        return undefined;
      default:
        throw new Error(`Unexpected Wasm export: ${ident}`);
    }
  }
}

/** Minimal ImageData for NodeJS. */
class FakeImageData {
  constructor(
    readonly data: Uint8ClampedArray,
    readonly width: number,
    readonly height: number,
  ) {}
}

const FILESET: WasmFileset = {
  wasmLoaderPath: `fake_mask_tracker_wasm_internal.js`,
  wasmBinaryPath: `fake_mask_tracker_wasm_internal.wasm`,
};

/** Lets pending promise callbacks and timers run. */
function flush(): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });
}

function frame(): ImageData {
  return new ImageData(new Uint8ClampedArray(2 * 1 * 4), 2, 1);
}

/** Temporarily overrides `globalThis.navigator` (a getter in NodeJS). */
async function withFakeNavigator(
  navigatorValue: unknown,
  fn: () => Promise<void>,
): Promise<void> {
  const originalDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: navigatorValue,
    configurable: true,
    writable: true,
  });
  try {
    await fn();
  } finally {
    if (originalDesc) {
      Object.defineProperty(globalThis, 'navigator', originalDesc);
    } else {
      delete globals['navigator'];
    }
  }
}

describe('MaskTracker', () => {
  let wasm: FakeWasmModule;
  // The loader scripts that the tracker ran.
  let loadedScripts: string[];
  // The file locator that the tracker passed to the Emscripten module factory.
  let fileLocator: {
    locateFile(file: string): string;
    crossOriginStorage?: unknown;
  };
  const savedGlobals = new Map<string, unknown>();

  beforeAll(() => {
    for (const name of ['self', 'importScripts', 'ImageData']) {
      savedGlobals.set(name, globals[name]);
    }
    // createMediaPipeLib() runs the Emscripten loader script, with
    // importScripts() where it exists, as in a worker, and then finds the
    // module factory in `self.ModuleFactory`.
    globals['self'] = globalThis;
    globals['ImageData'] = FakeImageData;
    globals['importScripts'] = (url: string) => {
      loadedScripts.push(url);
      globals['ModuleFactory'] = (locator: {
        locateFile(file: string): string;
      }) => {
        fileLocator = locator;
        return Promise.resolve(wasm.asEmscriptenModule());
      };
    };
  });

  afterAll(() => {
    for (const [name, value] of savedGlobals) {
      if (value === undefined) {
        delete globals[name];
      } else {
        globals[name] = value;
      }
    }
    delete globals['ModuleFactory'];
  });

  beforeEach(() => {
    wasm = new FakeWasmModule();
    loadedScripts = [];
  });

  function createCpuTracker(): Promise<MaskTracker> {
    return MaskTracker.createFromOptions(FILESET, {
      baseOptions: {
        modelAssetBuffer: new Uint8Array([1, 2, 3]),
        delegate: 'CPU',
      },
    });
  }

  describe('createFromOptions', () => {
    it('passes the model and the default options to Wasm', async () => {
      await createCpuTracker();

      const creates = wasm.callsOf('mask_tracker_create');
      expect(creates.length).toBe(1);
      const [modelPtr, modelSize, delegate, maskType, roi, colorsPtr, colors] =
        creates[0].args;
      expect(wasm.modelBytes).toEqual([1, 2, 3]);
      expect(modelSize).toBe(3);
      expect(delegate).toBe(0); // CPU
      expect(maskType).toBe(1); // OBJECT_MASKS, as in C++
      expect(roi).toBe(1);
      expect(colorsPtr).toBe(0);
      expect(colors).toBe(0);
      expect(wasm.freed).toContain(modelPtr);
      expect(wasm.preinitializedWebGPUDevice).toBeUndefined();
    });

    it('loads the Wasm files of the fileset', async () => {
      await createCpuTracker();

      expect(loadedScripts).toEqual(['fake_mask_tracker_wasm_internal.js']);
      expect(fileLocator.locateFile('mask_tracker_wasm_internal.wasm')).toBe(
        'fake_mask_tracker_wasm_internal.wasm',
      );
      expect(fileLocator.locateFile('other.data')).toBe('other.data');
      expect(fileLocator.crossOriginStorage).toBeUndefined();
    });

    it('forwards crossOriginStorage from the fileset to fileLocator', async () => {
      await MaskTracker.createFromOptions(
        {...FILESET, crossOriginStorage: '*'},
        {
          baseOptions: {
            modelAssetBuffer: new Uint8Array([1, 2, 3]),
            delegate: 'CPU',
          },
        },
      );

      expect(fileLocator.crossOriginStorage).toBe('*');
    });

    it('defaults to FilesetResolver.forMaskTracker() when fileset is omitted in createFromOptions()', async () => {
      await MaskTracker.createFromOptions({
        baseOptions: {
          modelAssetBuffer: new Uint8Array([1, 2, 3]),
          delegate: 'CPU',
        },
      });

      expect(loadedScripts.length).toBe(1);
      expect(loadedScripts[0]).toMatch(
        /^(\/|https:\/\/www\.gstatic\.com\/mediapipe\/tasks-vision\/\d+\.\d+\.\d+\/)mask_tracker_wasm_internal\.js$/,
      );
      expect(fileLocator.locateFile('mask_tracker_wasm_internal.wasm')).toBe(
        loadedScripts[0].replace(/\.js$/, '.wasm'),
      );
      expect(fileLocator.crossOriginStorage).toBe(
        loadedScripts[0].startsWith('https://www.gstatic.com/')
          ? '*'
          : undefined,
      );
    });

    it('reads the model from a stream', async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2]));
          controller.enqueue(new Uint8Array([3]));
          controller.close();
        },
      });

      await MaskTracker.createFromOptions(FILESET, {
        baseOptions: {modelAssetBuffer: stream.getReader(), delegate: 'CPU'},
      });

      expect(wasm.modelBytes).toEqual([1, 2, 3]);
    });

    it('passes explicit options and the WebGPU device to Wasm', async () => {
      const device = jasmine.createSpyObj<GPUDevice>('device', ['destroy']);

      const tracker = await MaskTracker.createFromOptions(FILESET, {
        baseOptions: {
          modelAssetBuffer: new Uint8Array([7]),
          delegate: 'GPU',
        },
        gpuOptions: {device},
        maskType: 'CATEGORY_MASK',
        maskColors: [
          [1, 0, 0, 1],
          [0, 0.5, 0.25, 1],
        ],
        enableRoiTracking: false,
      });

      const args = wasm.callsOf('mask_tracker_create')[0].args;
      expect(args[2]).toBe(1); // GPU
      expect(args[3]).toBe(2); // CATEGORY_MASK
      expect(args[4]).toBe(0);
      expect(args[6]).toBe(2);
      expect(wasm.maskColors).toEqual([1, 0, 0, 1, 0, 0.5, 0.25, 1]);
      expect(wasm.freed).toContain(args[5]);
      expect(wasm.preinitializedWebGPUDevice).toBe(device);

      // The caller keeps ownership of a device that it passed in.
      tracker.close();
      await flush();
      expect(device.destroy).not.toHaveBeenCalled();
    });

    it('rejects with the Wasm error when creation fails', async () => {
      wasm.createResult = 0;
      wasm.lastError = 'The model asset is empty.';

      await expectAsync(createCpuTracker()).toBeRejectedWithError(
        /The model asset is empty\./,
      );
    });

    it('rejects an empty model', async () => {
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {
          baseOptions: {modelAssetBuffer: new Uint8Array(0)},
        }),
      ).toBeRejectedWithError(/The model asset is empty\./);
      expect(wasm.calls).toEqual([]);
    });

    it('rejects when Wasm memory cannot be allocated', async () => {
      wasm.failMalloc = true;

      await expectAsync(createCpuTracker()).toBeRejectedWithError(
        /Failed to allocate 3 bytes/,
      );
      expect(wasm.callsOf('mask_tracker_create')).toEqual([]);
    });

    it('rejects a missing model', async () => {
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {baseOptions: {}}),
      ).toBeRejectedWithError(/modelAssetPath or modelAssetBuffer/);
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {}),
      ).toBeRejectedWithError(/modelAssetPath or modelAssetBuffer/);
      expect(wasm.calls).toEqual([]);
    });

    it('rejects a model given both as a path and as a buffer', async () => {
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {
          baseOptions: {
            modelAssetPath: `model.task`,
            modelAssetBuffer: new Uint8Array([1]),
          },
        }),
      ).toBeRejectedWithError(/Cannot set both/);
      expect(wasm.calls).toEqual([]);
    });

    it('rejects a mask color without four components', async () => {
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {
          baseOptions: {modelAssetBuffer: new Uint8Array([1])},
          maskColors: [
            [1, 0, 0] as unknown as [number, number, number, number],
          ],
        }),
      ).toBeRejectedWithError(/\[r, g, b, a\]/);
      expect(wasm.calls).toEqual([]);
    });

    it('rejects an unsupported delegate', async () => {
      await expectAsync(
        MaskTracker.createFromOptions(FILESET, {
          baseOptions: {
            modelAssetBuffer: new Uint8Array([1]),
            delegate: 'NPU' as unknown as 'CPU' | 'GPU',
          },
        }),
      ).toBeRejectedWithError(/Unsupported delegate: NPU/);
      expect(wasm.calls).toEqual([]);
    });

    it('creates a tracker via createFromModelBuffer()', async () => {
      await MaskTracker.createFromModelBuffer(
        FILESET,
        new Uint8Array([4, 5, 6]),
        'CPU',
      );

      expect(wasm.modelBytes).toEqual([4, 5, 6]);
      expect(wasm.callsOf('mask_tracker_create')[0].args[2]).toBe(0);
    });

    it('creates a tracker via createFromModelBuffer() without fileset', async () => {
      await MaskTracker.createFromModelBuffer(new Uint8Array([4, 5, 6]), 'CPU');

      expect(wasm.modelBytes).toEqual([4, 5, 6]);
      expect(wasm.callsOf('mask_tracker_create')[0].args[2]).toBe(0);
      expect(loadedScripts[0]).toMatch(/mask_tracker_wasm_internal\.js$/);
    });

    it('creates a tracker via createFromModelPath() without fileset', async () => {
      const originalFetch = globals['fetch'];
      globals['fetch'] = jasmine
        .createSpy<typeof fetch>('fetch')
        .and.resolveTo(new Response(new Uint8Array([9, 8, 7])));
      try {
        await MaskTracker.createFromModelPath(
          `https://example.com/model.task`,
          'CPU',
        );

        expect(wasm.modelBytes).toEqual([9, 8, 7]);
        expect(wasm.callsOf('mask_tracker_create')[0].args[2]).toBe(0);
        expect(loadedScripts[0]).toMatch(/mask_tracker_wasm_internal\.js$/);
      } finally {
        if (originalFetch === undefined) {
          delete globals['fetch'];
        } else {
          globals['fetch'] = originalFetch;
        }
      }
    });

    it('rejects missing or invalid arguments in createFromModelPath() and createFromModelBuffer()', async () => {
      await expectAsync(
        (
          MaskTracker.createFromModelPath as unknown as (
            fileset: WasmFileset,
          ) => Promise<MaskTracker>
        )(FILESET),
      ).toBeRejectedWithError(/Missing required argument after WasmFileset\./);
      await expectAsync(
        (
          MaskTracker.createFromModelBuffer as unknown as (
            fileset: WasmFileset,
          ) => Promise<MaskTracker>
        )(FILESET),
      ).toBeRejectedWithError(/Missing required argument after WasmFileset\./);
    });

    it('destroys and clears an owned WebGPU device on close without clobbering another task', async () => {
      const createdDevice = jasmine.createSpyObj<GPUDevice>('createdDevice', [
        'destroy',
      ]);
      const otherDevice = jasmine.createSpyObj<GPUDevice>('otherDevice', [
        'destroy',
      ]);
      const fakeAdapter = {
        features: new Set<string>(),
        limits: {},
        info: {vendor: 'gpu-vendor', architecture: 'gpu-arch'},
        requestDevice: jasmine
          .createSpy('requestDevice')
          .and.resolveTo(createdDevice),
      };
      const originalModule = globals['Module'];
      const globalModule: Record<string, unknown> = {};
      const fakeGpu = {
        requestAdapter: jasmine
          .createSpy('requestAdapter')
          .and.resolveTo(fakeAdapter),
      };
      const fakeNavigator = {
        get gpu() {
          // Simulate a global Module present when provideWebGpuDevice() runs
          // (createMediaPipeLib() clears self.Module right before that).
          globals['Module'] = globalModule;
          return fakeGpu;
        },
      };

      try {
        await withFakeNavigator(fakeNavigator, async () => {
          const tracker = await MaskTracker.createFromOptions(FILESET, {
            baseOptions: {
              modelAssetBuffer: new Uint8Array([7]),
              delegate: 'GPU',
            },
          });
          expect(wasm.preinitializedWebGPUDevice).toBe(createdDevice);
          expect(globalModule['preinitializedWebGPUDevice']).toBe(
            createdDevice,
          );

          // Closing clears both wasm and global Module when still matching.
          tracker.close();

          expect(createdDevice.destroy).toHaveBeenCalledTimes(1);
          expect(wasm.preinitializedWebGPUDevice).toBeUndefined();
          expect(globalModule['preinitializedWebGPUDevice']).toBeUndefined();

          // When another task replaces global Module's device before close(),
          // closing this tracker must not clear the other task's device.
          const secondWasm = new FakeWasmModule();
          wasm = secondWasm;
          const secondDevice = jasmine.createSpyObj<GPUDevice>('secondDevice', [
            'destroy',
          ]);
          fakeAdapter.requestDevice.and.resolveTo(secondDevice);
          const secondTracker = await MaskTracker.createFromOptions(FILESET, {
            baseOptions: {
              modelAssetBuffer: new Uint8Array([8]),
              delegate: 'GPU',
            },
          });
          globalModule['preinitializedWebGPUDevice'] = otherDevice;

          secondTracker.close();

          expect(secondDevice.destroy).toHaveBeenCalledTimes(1);
          expect(secondWasm.preinitializedWebGPUDevice).toBeUndefined();
          expect(globalModule['preinitializedWebGPUDevice']).toBe(otherDevice);
        });
      } finally {
        if (originalModule === undefined) {
          delete globals['Module'];
        } else {
          globals['Module'] = originalModule;
        }
      }
    });

    it('clears and destroys an owned WebGPU device when creation fails', async () => {
      const createdDevice = jasmine.createSpyObj<GPUDevice>('createdDevice', [
        'destroy',
      ]);
      const fakeAdapter = {
        features: new Set<string>(),
        limits: {},
        info: {vendor: 'gpu-vendor', architecture: 'gpu-arch'},
        requestDevice: jasmine
          .createSpy('requestDevice')
          .and.resolveTo(createdDevice),
      };
      const originalModule = globals['Module'];
      const globalModule: Record<string, unknown> = {};
      const fakeGpu = {
        requestAdapter: jasmine
          .createSpy('requestAdapter')
          .and.resolveTo(fakeAdapter),
      };
      const fakeNavigator = {
        get gpu() {
          globals['Module'] = globalModule;
          return fakeGpu;
        },
      };
      wasm.createResult = 0;
      wasm.lastError = 'Shader compilation failed.';

      try {
        await withFakeNavigator(fakeNavigator, async () => {
          await expectAsync(
            MaskTracker.createFromOptions(FILESET, {
              baseOptions: {
                modelAssetBuffer: new Uint8Array([7]),
                delegate: 'GPU',
              },
            }),
          ).toBeRejectedWithError(/Shader compilation failed\./);

          expect(createdDevice.destroy).toHaveBeenCalledTimes(1);
          expect(wasm.preinitializedWebGPUDevice).toBeUndefined();
          expect(globalModule['preinitializedWebGPUDevice']).toBeUndefined();
        });
      } finally {
        if (originalModule === undefined) {
          delete globals['Module'];
        } else {
          globals['Module'] = originalModule;
        }
      }
    });

    it('does not destroy a pre-existing WebGPU device on the Wasm module', async () => {
      const preExistingDevice = jasmine.createSpyObj<GPUDevice>(
        'preExistingDevice',
        ['destroy'],
      );
      wasm.preinitializedWebGPUDevice = preExistingDevice;

      const tracker = await MaskTracker.createFromOptions(FILESET, {
        baseOptions: {
          modelAssetBuffer: new Uint8Array([7]),
          delegate: 'GPU',
        },
      });
      tracker.close();

      expect(preExistingDevice.destroy).not.toHaveBeenCalled();
      expect(wasm.preinitializedWebGPUDevice).toBe(preExistingDevice);
    });
  });

  describe('addObject', () => {
    it('passes points and box to Wasm', async () => {
      const tracker = await createCpuTracker();

      tracker.addObject(5, {
        positivePoints: [{x: 0.25, y: 0.5}],
        negativePoints: [{x: 0.75, y: 0.125}],
        box: {left: 0.125, top: 0.25, right: 0.5, bottom: 0.75},
      });

      const adds = wasm.callsOf('mask_tracker_add_object');
      expect(adds.length).toBe(1);
      const [handle, id, pointsPtr, numPoints, hasBox, ...box] = adds[0].args;
      expect(handle).toBe(HANDLE);
      expect(id).toBe(5);
      expect(numPoints).toBe(2);
      // [x, y, 1 for a positive point and 0 for a negative point].
      expect(wasm.points).toEqual([0.25, 0.5, 1, 0.75, 0.125, 0]);
      expect(hasBox).toBe(1);
      expect(box).toEqual([0.125, 0.25, 0.5, 0.75]);
      expect(wasm.freed).toContain(pointsPtr);
    });

    it('passes a box without points to Wasm', async () => {
      const tracker = await createCpuTracker();

      tracker.addObject(1, {box: {left: 0, top: 0, right: 1, bottom: 1}});

      const args = wasm.callsOf('mask_tracker_add_object')[0].args;
      expect(args.slice(2, 5)).toEqual([0, 0, 1]);
    });

    it('throws the Wasm error', async () => {
      const tracker = await createCpuTracker();
      wasm.addObjectResult = 0;
      wasm.lastError = 'Object 5 is already tracked.';

      expect(() => {
        tracker.addObject(5, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/Object 5 is already tracked\./);
    });

    it('rejects an id that is not a 32-bit integer', async () => {
      const tracker = await createCpuTracker();

      expect(() => {
        tracker.addObject(1.5, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/32-bit integer/);
      expect(() => {
        tracker.addObject(2 ** 31, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/32-bit integer/);
      expect(wasm.callsOf('mask_tracker_add_object')).toEqual([]);
    });
  });

  describe('addObjectFromStrokes', () => {
    it('passes the strokes to Wasm, positive strokes first', async () => {
      const tracker = await createCpuTracker();

      tracker.addObjectFromStrokes(5, {
        positiveStrokes: [
          {
            points: [
              {x: 0.25, y: 0.5},
              {x: 0.5, y: 0.75},
            ],
          },
          {points: [{x: 0.125, y: 0.25}]},
        ],
        negativeStrokes: [{points: [{x: 0.875, y: 0.0625}]}],
      });

      const adds = wasm.callsOf('mask_tracker_add_object_from_strokes');
      expect(adds.length).toBe(1);
      const [handle, id, pointsPtr, countsPtr, positives, negatives] =
        adds[0].args;
      expect(handle).toBe(HANDLE);
      expect(id).toBe(5);
      expect(positives).toBe(2);
      expect(negatives).toBe(1);
      expect(wasm.strokeCounts).toEqual([2, 1, 1]);
      expect(wasm.strokePoints).toEqual([
        0.25, 0.5, 0.5, 0.75, 0.125, 0.25, 0.875, 0.0625,
      ]);
      expect(wasm.freed).toContain(pointsPtr);
      expect(wasm.freed).toContain(countsPtr);
    });

    it('passes a selection without strokes to Wasm', async () => {
      const tracker = await createCpuTracker();

      tracker.addObjectFromStrokes(1, {});

      const args = wasm.callsOf('mask_tracker_add_object_from_strokes')[0].args;
      // No points, no point counts, no positive and no negative strokes.
      expect(args.slice(2)).toEqual([0, 0, 0, 0]);
    });

    it('throws the Wasm error', async () => {
      const tracker = await createCpuTracker();
      wasm.addObjectResult = 0;
      wasm.lastError = 'The stroke selection must contain a positive stroke.';

      expect(() => {
        tracker.addObjectFromStrokes(5, {
          negativeStrokes: [{points: [{x: 0.5, y: 0.5}]}],
        });
      }).toThrowError(/must contain a positive stroke\./);
    });

    it('rejects an id that is not a 32-bit integer', async () => {
      const tracker = await createCpuTracker();

      expect(() => {
        tracker.addObjectFromStrokes(1.5, {
          positiveStrokes: [{points: [{x: 0.5, y: 0.5}]}],
        });
      }).toThrowError(/32-bit integer/);
      expect(wasm.callsOf('mask_tracker_add_object_from_strokes')).toEqual([]);
    });
  });

  describe('updateObject', () => {
    it('passes points and box to Wasm', async () => {
      const tracker = await createCpuTracker();

      tracker.updateObject(5, {
        positivePoints: [{x: 0.25, y: 0.5}],
        box: {left: 0.125, top: 0.25, right: 0.5, bottom: 0.75},
      });

      const updates = wasm.callsOf('mask_tracker_update_object');
      expect(updates.length).toBe(1);
      const [handle, id, pointsPtr, numPoints, hasBox, ...box] =
        updates[0].args;
      expect(handle).toBe(HANDLE);
      expect(id).toBe(5);
      expect(numPoints).toBe(1);
      expect(wasm.points).toEqual([0.25, 0.5, 1]);
      expect(hasBox).toBe(1);
      expect(box).toEqual([0.125, 0.25, 0.5, 0.75]);
      expect(wasm.freed).toContain(pointsPtr);
      expect(wasm.callsOf('mask_tracker_add_object')).toEqual([]);
    });

    it('throws the Wasm error', async () => {
      const tracker = await createCpuTracker();
      wasm.updateObjectResult = 0;
      wasm.lastError = 'Object 5 is not tracked.';

      expect(() => {
        tracker.updateObject(5, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/Object 5 is not tracked\./);
    });
  });

  describe('updateObjectFromStrokes', () => {
    it('passes the strokes to Wasm', async () => {
      const tracker = await createCpuTracker();

      tracker.updateObjectFromStrokes(5, {
        negativeStrokes: [
          {
            points: [
              {x: 0.25, y: 0.5},
              {x: 0.5, y: 0.75},
            ],
          },
        ],
      });

      const updates = wasm.callsOf('mask_tracker_update_object_from_strokes');
      expect(updates.length).toBe(1);
      expect(updates[0].args[0]).toBe(HANDLE);
      expect(updates[0].args[1]).toBe(5);
      // No positive stroke, one negative stroke.
      expect(updates[0].args.slice(4)).toEqual([0, 1]);
      expect(wasm.strokeCounts).toEqual([2]);
      expect(wasm.strokePoints).toEqual([0.25, 0.5, 0.5, 0.75]);
      expect(wasm.callsOf('mask_tracker_add_object_from_strokes')).toEqual([]);
    });

    it('throws the Wasm error', async () => {
      const tracker = await createCpuTracker();
      wasm.updateObjectResult = 0;
      wasm.lastError = 'Object 5 is not tracked.';

      expect(() => {
        tracker.updateObjectFromStrokes(5, {
          positiveStrokes: [{points: [{x: 0.5, y: 0.5}]}],
        });
      }).toThrowError(/Object 5 is not tracked\./);
    });
  });

  describe('supportsStrokes', () => {
    it('returns what the Wasm tracker reports', async () => {
      const tracker = await createCpuTracker();

      expect(tracker.supportsStrokes()).toBeFalse();
      wasm.supportsStrokes = true;
      expect(tracker.supportsStrokes()).toBeTrue();

      const queries = wasm.callsOf('mask_tracker_supports_strokes');
      expect(queries.length).toBe(2);
      expect(queries[0].args).toEqual([HANDLE]);
    });
  });

  describe('trackForVideo', () => {
    it('passes the frame to Wasm and returns the tracked objects', async () => {
      const tracker = await createCpuTracker();
      // An id above 2^24, which a float32 cannot hold.
      wasm.objects = [
        {id: 16777217, score: 2.5, iouPrediction: 0.75, box: [0, 0.25, 0.5, 1]},
        {id: -3, score: -1, iouPrediction: 0.5, box: [0, 0, 0, 0]},
      ];

      const result = await tracker.trackForVideo(frame(), 40);

      const tracks = wasm.callsOf('mask_tracker_track_for_video');
      expect(tracks.length).toBe(1);
      expect(tracks[0].args[0]).toBe(HANDLE);
      // The size of the frame in bytes, its width and height, the timestamp.
      expect(tracks[0].args.slice(2)).toEqual([8, 2, 1, 40]);
      expect(result.timestampMs).toBe(40);
      expect(result.categoryMask).toBeUndefined();
      expect(result.objects).toEqual([
        {
          id: 16777217,
          score: 2.5,
          iouPrediction: 0.75,
          boundingBox: {left: 0, top: 0.25, right: 0.5, bottom: 1},
          mask: undefined,
        },
        {
          id: -3,
          score: -1,
          iouPrediction: 0.5,
          boundingBox: {left: 0, top: 0, right: 0, bottom: 0},
          mask: undefined,
        },
      ]);
    });

    it('returns a copy of the category mask', async () => {
      const tracker = await createCpuTracker();
      wasm.maskWidth = 2;
      wasm.maskHeight = 1;
      wasm.hasCategoryMask = true;
      wasm.HEAPU8.set([255, 0, 0, 255, 0, 0, 0, 255], CATEGORY_MASK_PTR);

      const result = await tracker.trackForVideo(frame(), 0);
      wasm.HEAPU8.fill(9, CATEGORY_MASK_PTR, CATEGORY_MASK_PTR + 8);

      expect(result.categoryMask?.width).toBe(2);
      expect(result.categoryMask?.height).toBe(1);
      expect(Array.from(result.categoryMask!.data)).toEqual([
        255, 0, 0, 255, 0, 0, 0, 255,
      ]);
    });

    it('rejects with the Wasm error', async () => {
      const tracker = await createCpuTracker();
      wasm.trackResult = 0;
      wasm.lastTrackError = 'Input timestamp must be monotonically increasing.';

      await expectAsync(
        tracker.trackForVideo(frame(), 0),
      ).toBeRejectedWithError(/monotonically increasing/);
    });

    it('reports its own error when addObject() fails meanwhile', async () => {
      const tracker = await createCpuTracker();
      wasm.holdTracks = true;
      wasm.trackResult = 0;
      wasm.lastTrackError = 'Failed to track.';

      const failed = tracker.trackForVideo(frame(), 0);
      await flush();
      wasm.addObjectResult = 0;
      wasm.lastError = 'Object 5 is already tracked.';
      expect(() => {
        tracker.addObject(5, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/Object 5 is already tracked\./);
      wasm.releaseTrack[0]();

      await expectAsync(failed).toBeRejectedWithError(/Failed to track\./);
    });

    it('keeps its error when addObject() fails before it rejects', async () => {
      const tracker = await createCpuTracker();
      wasm.holdTracks = true;
      wasm.trackResult = 0;
      wasm.lastTrackError = 'Failed to track.';

      const failed = tracker.trackForVideo(frame(), 0);
      await flush();
      // The Wasm call reports its error and returns here. The tracker only
      // sees that it returned, and rejects, in a later promise callback.
      wasm.releaseTrack[0]();
      wasm.addObjectResult = 0;
      wasm.lastError = 'Object 5 is already tracked.';
      expect(() => {
        tracker.addObject(5, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/addObject\(5\) failed: Object 5 is already tracked\.$/);

      await expectAsync(failed).toBeRejectedWithError(
        /trackForVideo\(\) failed: Failed to track\.$/,
      );
    });

    it('rejects a timestamp that is not finite', async () => {
      const tracker = await createCpuTracker();

      await expectAsync(
        tracker.trackForVideo(frame(), NaN),
      ).toBeRejectedWithError(/timestampMs must be a finite number/);
      await expectAsync(
        tracker.trackForVideo(frame(), Infinity),
      ).toBeRejectedWithError(/timestampMs must be a finite number/);
      expect(wasm.callsOf('mask_tracker_track_for_video')).toEqual([]);
    });

    it('rejects an image whose data does not match its size', async () => {
      const tracker = await createCpuTracker();
      const image = new ImageData(new Uint8ClampedArray(4), 2, 1);

      await expectAsync(tracker.trackForVideo(image, 0)).toBeRejectedWithError(
        /8-bit RGBA pixels/,
      );
      expect(wasm.callsOf('mask_tracker_track_for_video')).toEqual([]);
    });

    it('enters Wasm for one frame at a time, in call order', async () => {
      const tracker = await createCpuTracker();
      wasm.holdTracks = true;

      const first = tracker.trackForVideo(frame(), 10);
      const second = tracker.trackForVideo(frame(), 20);
      await flush();
      // The second call waits while the first one is suspended in Wasm.
      expect(wasm.callsOf('mask_tracker_track_for_video').length).toBe(1);

      wasm.releaseTrack[0]();
      await first;
      await flush();
      expect(wasm.callsOf('mask_tracker_track_for_video').length).toBe(2);
      wasm.releaseTrack[1]();
      await second;

      const timestamps = wasm
        .callsOf('mask_tracker_track_for_video')
        .map((call) => call.args[5]);
      expect(timestamps).toEqual([10, 20]);
    });

    it('still processes the next frame after a failed one', async () => {
      const tracker = await createCpuTracker();
      wasm.trackResult = 0;
      const failed = tracker.trackForVideo(frame(), 10);
      await expectAsync(failed).toBeRejected();

      wasm.trackResult = 1;
      const result = await tracker.trackForVideo(frame(), 20);

      expect(result.timestampMs).toBe(20);
    });

    it('discards listener errors when trackForVideo() rejects with a Wasm trap', async () => {
      const tracker = await createCpuTracker();
      wasm.lastTrackError = 'Stale error before trap.';
      wasm.rejectTrackWith = new Error('RuntimeError: unreachable');

      await expectAsync(
        tracker.trackForVideo(frame(), 10),
      ).toBeRejectedWithError(/RuntimeError: unreachable/);

      wasm.trackResult = 0;
      wasm.lastTrackError = 'Fresh error.';
      await expectAsync(
        tracker.trackForVideo(frame(), 20),
      ).toBeRejectedWithError(/^trackForVideo\(\) failed: Fresh error\.$/);
    });

    it('snapshots live canvas frames synchronously when calls are queued', async () => {
      const tracker = await createCpuTracker();
      wasm.holdTracks = true;
      let currentPixels = new Uint8ClampedArray([
        10, 20, 30, 255, 1, 2, 3, 255,
      ]);
      const fakeSourceCanvas: HTMLCanvasElement = {
        width: 2,
        height: 1,
      } as HTMLCanvasElement;
      const originalDocument = globals['document'];
      const originalOffscreen = globals['OffscreenCanvas'];
      let drawnPixels = new Uint8ClampedArray(8);
      const fakeScratchCanvas = {
        width: 0,
        height: 0,
        getContext: () => ({
          clearRect: () => {},
          drawImage: () => {
            drawnPixels = new Uint8ClampedArray(currentPixels);
          },
          getImageData: (_x: number, _y: number, w: number, h: number) =>
            new ImageData(new Uint8ClampedArray(drawnPixels), w, h),
        }),
      };
      globals['document'] = {createElement: () => fakeScratchCanvas};
      delete globals['OffscreenCanvas'];

      try {
        const first = tracker.trackForVideo(fakeSourceCanvas, 10);
        // Mutate the canvas before queueing the second frame while frame 1 is
        // still suspended inside Wasm.
        currentPixels = new Uint8ClampedArray([
          200, 210, 220, 255, 4, 5, 6, 255,
        ]);
        const second = tracker.trackForVideo(fakeSourceCanvas, 20);

        wasm.releaseTrack[0]();
        await first;
        await flush();
        wasm.releaseTrack[1]();
        await second;

        expect(wasm.trackedFrames).toEqual([
          [10, 20, 30, 255, 1, 2, 3, 255],
          [200, 210, 220, 255, 4, 5, 6, 255],
        ]);
      } finally {
        if (originalDocument === undefined) {
          delete globals['document'];
        } else {
          globals['document'] = originalDocument;
        }
        if (originalOffscreen === undefined) {
          delete globals['OffscreenCanvas'];
        } else {
          globals['OffscreenCanvas'] = originalOffscreen;
        }
      }
    });

    it('falls back to OffscreenCanvas when document is unavailable', async () => {
      const tracker = await createCpuTracker();
      const expectedPixels = new Uint8ClampedArray([
        11, 22, 33, 255, 44, 55, 66, 255,
      ]);
      const originalDocument = globals['document'];
      const originalOffscreen = globals['OffscreenCanvas'];
      class FakeOffscreenCanvas {
        constructor(
          public width: number,
          public height: number,
        ) {}
        getContext() {
          return {
            clearRect: () => {},
            drawImage: () => {},
            getImageData: (_x: number, _y: number, w: number, h: number) =>
              new ImageData(new Uint8ClampedArray(expectedPixels), w, h),
          };
        }
      }
      delete globals['document'];
      globals['OffscreenCanvas'] = FakeOffscreenCanvas;

      try {
        const result = await tracker.trackForVideo(
          {width: 2, height: 1} as ImageBitmap,
          15,
        );

        expect(result.timestampMs).toBe(15);
        expect(wasm.trackedFrames).toEqual([Array.from(expectedPixels)]);
      } finally {
        if (originalDocument === undefined) {
          delete globals['document'];
        } else {
          globals['document'] = originalDocument;
        }
        if (originalOffscreen === undefined) {
          delete globals['OffscreenCanvas'];
        } else {
          globals['OffscreenCanvas'] = originalOffscreen;
        }
      }
    });
  });

  describe('close', () => {
    it('releases the Wasm tracker synchronously when idle', async () => {
      const tracker = await createCpuTracker();

      tracker.close();

      expect(wasm.callsOf('mask_tracker_close')).toEqual([
        {ident: 'mask_tracker_close', args: [HANDLE]},
      ]);
    });

    it('preserves in-flight result and destroys owned device if deferred close throws', async () => {
      const createdDevice = jasmine.createSpyObj<GPUDevice>('createdDevice', [
        'destroy',
      ]);
      const fakeAdapter = {
        features: new Set<string>(),
        limits: {},
        info: {vendor: 'gpu-vendor', architecture: 'gpu-arch'},
        requestDevice: jasmine
          .createSpy('requestDevice')
          .and.resolveTo(createdDevice),
      };
      const fakeGpu = {
        requestAdapter: jasmine
          .createSpy('requestAdapter')
          .and.resolveTo(fakeAdapter),
      };
      const consoleErrorSpy = spyOn(console, 'error');

      await withFakeNavigator({gpu: fakeGpu}, async () => {
        const tracker = await MaskTracker.createFromOptions(FILESET, {
          baseOptions: {
            modelAssetBuffer: new Uint8Array([7]),
            delegate: 'GPU',
          },
        });
        wasm.holdTracks = true;
        wasm.throwOnClose = true;
        wasm.objects = [{id: 1, score: 1, iouPrediction: 1, box: [0, 0, 1, 1]}];

        const pending = tracker.trackForVideo(frame(), 10);
        tracker.close();
        wasm.releaseTrack[0]();
        const result = await pending;

        expect(result.objects.length).toBe(1);
        expect(createdDevice.destroy).toHaveBeenCalledTimes(1);
        expect(consoleErrorSpy).toHaveBeenCalled();
      });
    });

    it('waits for a pending trackForVideo(), drops queued ones', async () => {
      const tracker = await createCpuTracker();
      wasm.holdTracks = true;
      wasm.objects = [{id: 1, score: 1, iouPrediction: 1, box: [0, 0, 1, 1]}];

      const pending = tracker.trackForVideo(frame(), 10);
      const queued = tracker.trackForVideo(frame(), 20);
      await flush();
      tracker.close();
      await flush();
      // The tracker is not closed while a call is suspended in Wasm.
      expect(wasm.callsOf('mask_tracker_close')).toEqual([]);

      wasm.releaseTrack[0]();
      const result = await pending;
      await expectAsync(queued).toBeRejectedWithError(/closed/);
      await flush();

      expect(result.objects.length).toBe(1);
      expect(wasm.callsOf('mask_tracker_track_for_video').length).toBe(1);
      const idents = wasm.calls.map((call) => call.ident);
      expect(idents[idents.length - 1]).toBe('mask_tracker_close');
    });

    it('makes later calls fail', async () => {
      const tracker = await createCpuTracker();

      tracker.close();
      // A second close() does nothing.
      tracker.close();
      await flush();

      expect(() => {
        tracker.addObject(1, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/closed/);
      expect(() => {
        tracker.addObjectFromStrokes(1, {
          positiveStrokes: [{points: [{x: 0.5, y: 0.5}]}],
        });
      }).toThrowError(/closed/);
      expect(() => {
        tracker.updateObject(1, {positivePoints: [{x: 0.5, y: 0.5}]});
      }).toThrowError(/closed/);
      expect(() => {
        tracker.updateObjectFromStrokes(1, {
          positiveStrokes: [{points: [{x: 0.5, y: 0.5}]}],
        });
      }).toThrowError(/closed/);
      expect(() => tracker.supportsStrokes()).toThrowError(/closed/);
      expect(() => {
        tracker.removeObject(1);
      }).toThrowError(/closed/);
      expect(() => {
        tracker.reset();
      }).toThrowError(/closed/);
      await expectAsync(
        tracker.trackForVideo(frame(), 0),
      ).toBeRejectedWithError(/closed/);
      expect(wasm.callsOf('mask_tracker_close').length).toBe(1);
    });
  });
});
