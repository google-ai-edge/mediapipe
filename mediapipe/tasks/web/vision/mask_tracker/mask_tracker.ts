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

import {AsyncMutex} from '../../../../tasks/web/core/async_mutex';
import {FilesetResolver} from '../../../../tasks/web/core/fileset_resolver';
import {
  isWasmFileset,
  resolveOptionalFileset,
} from '../../../../tasks/web/core/fileset_utils';
import {TaskLogger} from '../../../../tasks/web/core/task_logger';
import {createTasksLogger} from '../../../../tasks/web/core/task_logger_factory';
import {BaseOptions} from '../../../../tasks/web/core/task_runner_options';
import {WasmFileset} from '../../../../tasks/web/core/wasm_fileset';
import {provideWebGpuDevice} from '../../../../tasks/web/core/webgpu_device';
import {
  createMediaPipeLib,
  FileLocator,
  WasmModule,
} from '../../../../web/graph_runner/graph_runner';
// Placeholder for internal dependency on trusted resource url

import {
  MaskTrackerImageSource,
  MaskTrackerMaskType,
  MaskTrackerOptions,
  MaskTrackerResult,
  ObjectSelection,
  StrokeSelection,
  TrackedObject,
} from './mask_tracker_options';

export type {
  MaskTrackerGpuOptions,
  MaskTrackerImageSource,
  MaskTrackerMaskColor,
  MaskTrackerMaskType,
  MaskTrackerOptions,
  MaskTrackerResult,
  MaskTrackerStroke,
  NormalizedKeypoint,
  ObjectSelection,
  RectF,
  StrokeSelection,
  TrackedObject,
} from './mask_tracker_options';
export type {BaseOptions, WasmFileset};

declare interface MaskTrackerWasmModule {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPF32: Float32Array;
  preinitializedWebGPUDevice?: GPUDevice;
  // Called by the Wasm exports with the status code and message of an error.
  errorListener?: (code: number, message: string) => void;
  _malloc(size: number): number;
  _free(ptr: number): void;
  UTF8ToString(ptr: number): string;
  _mediapipeLoggerGetEncodedApiKey?: () => number;
  // Calls an export that can suspend the Wasm stack (JSPI).
  ccall(
    ident: string,
    returnType: 'number',
    argTypes: string[],
    args: unknown[],
    opts: {async: true},
  ): Promise<number>;
  ccall(
    ident: string,
    returnType: 'number',
    argTypes: string[],
    args: unknown[],
  ): number;
  ccall(
    ident: string,
    returnType: null,
    argTypes: string[],
    args: unknown[],
  ): void;
}

// Reads `reader` to its end.
async function readAll(
  reader: ReadableStreamDefaultReader<Uint8Array>,
): Promise<Uint8Array> {
  const chunks: Uint8Array[] = [];
  let byteLength = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value);
    byteLength += value.byteLength;
  }
  const bytes = new Uint8Array(byteLength);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function loadModel(baseOptions: BaseOptions): Promise<Uint8Array> {
  const {modelAssetBuffer, modelAssetPath} = baseOptions;
  if (modelAssetBuffer && modelAssetPath) {
    throw new Error(
      'Cannot set both baseOptions.modelAssetPath and ' +
        'baseOptions.modelAssetBuffer.',
    );
  }
  if (modelAssetBuffer instanceof Uint8Array) {
    return modelAssetBuffer;
  }
  if (modelAssetBuffer) {
    return readAll(modelAssetBuffer as ReadableStreamDefaultReader<Uint8Array>);
  }
  if (!modelAssetPath) {
    throw new Error(
      'Specify either baseOptions.modelAssetPath or modelAssetBuffer.',
    );
  }
  const resp = await fetch(modelAssetPath.toString());
  if (!resp.ok) {
    throw new Error(
      `Failed to fetch model (${resp.status}): ${modelAssetPath}`,
    );
  }
  return new Uint8Array(await resp.arrayBuffer());
}

/**
 * Emscripten global `Module` slot mirrored by `provideWebGpuDevice()` for
 * legacy loaders (browser/Wasm interop; not a proto/JSPB payload).
 */
declare interface GlobalModuleWithWebGpu {
  preinitializedWebGPUDevice?: GPUDevice;
}

function getGlobalWebGpuModule(): GlobalModuleWithWebGpu | null {
  const globalModule = (globalThis as unknown as Record<string, unknown>)[
    'Module'
  ];
  return typeof globalModule === 'object' && globalModule !== null
    ? (globalModule as GlobalModuleWithWebGpu)
    : null;
}

// Clears `device` from `wasm` and `globalThis.Module` only when it is still the
// attached device, so closing one tracker never clobbers another task's device.
function clearOwnedWebGpuDevice(
  wasm: MaskTrackerWasmModule,
  device: GPUDevice,
): void {
  if (wasm.preinitializedWebGPUDevice === device) {
    wasm.preinitializedWebGPUDevice = undefined;
  }
  const globalModule = getGlobalWebGpuModule();
  if (globalModule?.preinitializedWebGPUDevice === device) {
    globalModule.preinitializedWebGPUDevice = undefined;
  }
}

function isImageData(image: MaskTrackerImageSource): image is ImageData {
  if (typeof ImageData !== 'undefined') {
    return image instanceof ImageData;
  }
  return 'data' in image;
}

// Validates the delegate option, which may come from untyped JS callers.
function resolveDelegate(delegate: 'CPU' | 'GPU' | undefined): 'CPU' | 'GPU' {
  const resolved = delegate ?? 'GPU';
  if (resolved !== 'CPU' && resolved !== 'GPU') {
    throw new Error(`Unsupported delegate: ${String(resolved)}`);
  }
  return resolved;
}

// The values that mask_tracker_create() in mask_tracker_wasm.cc expects.
function maskTypeToInt(maskType: MaskTrackerMaskType): number {
  switch (maskType) {
    case 'NONE':
      return 0;
    case 'OBJECT_MASKS':
      return 1;
    case 'CATEGORY_MASK':
      return 2;
    default:
      throw new Error(`Unsupported maskType: ${maskType}`);
  }
}

// Allocates `byteLength` bytes of Wasm memory. _malloc() returns 0 when it
// fails, and takes a 32-bit size.
function malloc(wasm: MaskTrackerWasmModule, byteLength: number): number {
  if (
    !Number.isInteger(byteLength) ||
    byteLength <= 0 ||
    byteLength > 2 ** 31 - 1
  ) {
    throw new Error(`Cannot allocate ${byteLength} bytes of Wasm memory.`);
  }
  const ptr = wasm._malloc(byteLength);
  if (!ptr) {
    throw new Error(`Failed to allocate ${byteLength} bytes of Wasm memory.`);
  }
  return ptr;
}

// Object ids are `int` in C++.
function checkObjectId(id: number): void {
  if (!Number.isInteger(id) || id < -(2 ** 31) || id > 2 ** 31 - 1) {
    throw new Error(`The object id must be a 32-bit integer, got ${id}.`);
  }
}

/**
 * Performs promptable video object tracking on the Web, with LiteRT on WebGPU
 * or on the CPU (XNNPACK).
 *
 * Experimental. This API has its own Wasm binary, without a MediaPipe graph
 * runner, and so does not use the shared `TaskRunner`. Compared with the C++ `MaskTracker`, it does not
 * cover:
 * - mask prompts (`AddObject()` and `UpdateObject()` with a mask);
 * - the LIVE_STREAM running mode and its result callback;
 * - the `kPackedBinaryMasks` and `kRawLogits` mask types;
 * - `roi` and `prev_roi` of the result.
 */
export class MaskTracker {
  private handle = 0;
  private delegate: 'CPU' | 'GPU' = 'GPU';
  private logger?: TaskLogger;
  private loggerTimestamp = 0;
  // A WebGPU device created by this tracker, destroyed in close().
  private ownedDevice: GPUDevice | null = null;
  // Serializes trackForVideo() calls so only one call is inside Wasm (where it
  // suspends the JSPI stack while waiting for the GPU) at a time. Calls that
  // add, update or remove objects, and reset(), are not queued and can run
  // while a trackForVideo() call is suspended: they only record the change for
  // the next frame, under C++ locks that the suspended call does not hold.
  private readonly trackMutex = new AsyncMutex();
  // True while mask_tracker_track_for_video is actively running or suspended
  // in Wasm. If close() is called while true, native teardown is deferred
  // until the in-flight call returns; otherwise close() runs synchronously.
  private wasmInFlight = false;
  private closeRequested = false;
  private closed = false;
  private pixelBufPtr = 0;
  private pixelBufSize = 0;
  private scratchCanvas: HTMLCanvasElement | OffscreenCanvas | null = null;
  private scratchCtx:
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null = null;
  private readonly wasm: MaskTrackerWasmModule;
  // The errors that the Wasm exports reported to the error listener, and that
  // were not thrown yet.
  private readonly errors: string[] = [];

  /**
   * Called by `createMediaPipeLib()`. Use `createFromOptions()` or
   * `createFromModelPath()` instead.
   * @hideconstructor
   */
  constructor(wasmModule: WasmModule) {
    // The module of mask_tracker_wasm.cc. It has the Emscripten runtime of
    // `WasmModule`, and the MaskTracker exports instead of the graph runner.
    this.wasm = wasmModule as unknown as MaskTrackerWasmModule;
    this.wasm.errorListener = (code: number, message: string) => {
      this.errors.push(message);
    };
  }

  /**
   * Creates a MaskTracker using the default MaskTracker fileset and the
   * provided options. With the GPU delegate and no `gpuOptions.device`, the
   * tracker creates a WebGPU device on a hardware GPU and destroys it in
   * `close()`.
   *
   * Like other MediaPipe Web tasks using `createMediaPipeLib()`, avoid calling
   * `createFromOptions()` concurrently with another MediaPipe task's creation
   * because the Emscripten loader exchanges its factory via global `Module`.
   */
  static createFromOptions(options: MaskTrackerOptions): Promise<MaskTracker>;
  /**
   * Creates a MaskTracker from the provided fileset and options. With the GPU
   * delegate and no `gpuOptions.device`, the tracker creates a WebGPU device on
   * a hardware GPU and destroys it in `close()`.
   *
   * Like other MediaPipe Web tasks using `createMediaPipeLib()`, avoid calling
   * `createFromOptions()` concurrently with another MediaPipe task's creation
   * because the Emscripten loader exchanges its factory via global `Module`.
   */
  static createFromOptions(
    fileset: WasmFileset,
    options: MaskTrackerOptions,
  ): Promise<MaskTracker>;
  /** @export */
  static async createFromOptions(
    filesetOrOptions: WasmFileset | MaskTrackerOptions,
    maybeOptions?: MaskTrackerOptions,
  ): Promise<MaskTracker> {
    const {fileset, value: options} = await resolveOptionalFileset(
      filesetOrOptions,
      maybeOptions,
      () => FilesetResolver.forMaskTracker(),
    );
    const baseOptions = options.baseOptions ?? {};
    const delegate = resolveDelegate(baseOptions.delegate);
    const device = options.gpuOptions?.device;
    const maskTypeInt = maskTypeToInt(options.maskType ?? 'OBJECT_MASKS');
    const maskColors = options.maskColors ?? [];
    for (const color of maskColors) {
      if (color.length !== 4) {
        throw new Error('Each maskColors entry must be [r, g, b, a].');
      }
    }
    const modelBytes = await loadModel(baseOptions);
    if (modelBytes.byteLength === 0) {
      throw new Error('The model asset is empty.');
    }
    const fileLocator: FileLocator = {
      locateFile(file: string): string {
        return file.endsWith('.wasm')
          ? fileset.wasmBinaryPath.toString()
          : file;
      },
      ...(fileset.crossOriginStorage !== undefined
        ? {crossOriginStorage: fileset.crossOriginStorage}
        : {}),
    };
    // Loads the Wasm loader script and instantiates the Wasm module, as the
    // other MediaPipe Web tasks do.
    const tracker = await createMediaPipeLib(
      MaskTracker,
      fileset.wasmLoaderPath,
      /* assetLoaderScript= */ null,
      /* glCanvas= */ null,
      fileLocator,
    );
    tracker.delegate = delegate;
    tracker.logger = createTasksLogger(
      'MaskTracker',
      'VIDEO',
      tracker.getMediapipeApiKey(),
    );
    const wasm = tracker.wasm;
    let modelPtr = 0;
    let colorsPtr = 0;
    try {
      if (delegate === 'GPU' && device) {
        // The Wasm code takes its WebGPU device from here.
        wasm.preinitializedWebGPUDevice = device;
      } else if (delegate === 'GPU') {
        const hadDevice = wasm.preinitializedWebGPUDevice !== undefined;
        // provideWebGpuDevice() only uses the module to hold the device, in
        // `preinitializedWebGPUDevice`. It is declared for the modules of
        // graph_runner, which have exports that this module does not have.
        if (!(await provideWebGpuDevice(wasm as unknown as WasmModule))) {
          throw new Error(
            'The GPU delegate needs WebGPU on a hardware GPU, which is not ' +
              'available.',
          );
        }
        // Only take ownership if provideWebGpuDevice() created a new device.
        if (!hadDevice) {
          tracker.ownedDevice = wasm.preinitializedWebGPUDevice ?? null;
        }
      }

      modelPtr = malloc(wasm, modelBytes.byteLength);
      wasm.HEAPU8.set(modelBytes, modelPtr);
      if (maskColors.length > 0) {
        colorsPtr = malloc(wasm, maskColors.length * 4 * 4);
        for (let i = 0; i < maskColors.length; ++i) {
          wasm.HEAPF32.set(maskColors[i], (colorsPtr >> 2) + i * 4);
        }
      }
      const handle = await wasm.ccall(
        'mask_tracker_create',
        'number',
        [
          'number', // const uint8_t* model_ptr
          'number', // int model_size
          'number', // int delegate
          'number', // int mask_type
          'number', // int enable_roi_tracking
          'number', // const float* mask_colors_rgba
          'number', // int num_mask_colors
        ],
        [
          /* modelPtr= */ modelPtr,
          /* modelSize= */ modelBytes.byteLength,
          /* delegate= */ delegate === 'GPU' ? 1 : 0,
          /* maskType= */ maskTypeInt,
          /* enableRoiTracking= */ options.enableRoiTracking === false ? 0 : 1,
          // [r0, g0, b0, a0, r1, ...], or 0 for the default colors.
          /* maskColorsRgba= */ colorsPtr,
          /* numMaskColors= */ maskColors.length,
        ],
        {async: true},
      );
      if (!handle) {
        throw new Error(`MaskTracker.create failed: ${tracker.takeErrors()}`);
      }
      tracker.handle = handle;
      tracker.logger.logSessionStart();
      return tracker;
    } catch (e) {
      try {
        tracker.logger.close();
      } finally {
        tracker.destroyOwnedDevice();
      }
      throw e;
    } finally {
      if (modelPtr) wasm._free(modelPtr);
      if (colorsPtr) wasm._free(colorsPtr);
    }
  }

  /**
   * Creates a MaskTracker using the default MaskTracker fileset from a model
   * URL.
   */
  static createFromModelPath(
    modelAssetPath: string,
    delegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker>;
  /**
   * Creates a MaskTracker from the provided fileset and a model URL.
   */
  static createFromModelPath(
    fileset: WasmFileset,
    modelAssetPath: string,
    delegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker>;
  /** @export */
  static async createFromModelPath(
    filesetOrPath: WasmFileset | string,
    modelAssetPathOrDelegate?: string | 'CPU' | 'GPU',
    maybeDelegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker> {
    if (isWasmFileset(filesetOrPath)) {
      if (
        modelAssetPathOrDelegate === undefined ||
        modelAssetPathOrDelegate === 'CPU' ||
        modelAssetPathOrDelegate === 'GPU'
      ) {
        throw new Error('Missing required argument after WasmFileset.');
      }
      return MaskTracker.createFromOptions(filesetOrPath, {
        baseOptions: {
          modelAssetPath: modelAssetPathOrDelegate,
          delegate: maybeDelegate ?? 'GPU',
        },
      });
    }
    if (
      modelAssetPathOrDelegate !== undefined &&
      modelAssetPathOrDelegate !== 'CPU' &&
      modelAssetPathOrDelegate !== 'GPU'
    ) {
      throw new Error('Expected delegate to be "CPU" or "GPU".');
    }
    const delegate = modelAssetPathOrDelegate ?? 'GPU';
    return MaskTracker.createFromOptions({
      baseOptions: {modelAssetPath: filesetOrPath, delegate},
    });
  }

  /**
   * Creates a MaskTracker using the default MaskTracker fileset from a model
   * asset buffer or stream.
   */
  static createFromModelBuffer(
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
    delegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker>;
  /**
   * Creates a MaskTracker from the provided fileset and a model asset buffer or
   * stream.
   */
  static createFromModelBuffer(
    fileset: WasmFileset,
    modelAssetBuffer: Uint8Array | ReadableStreamDefaultReader,
    delegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker>;
  /** @export */
  static async createFromModelBuffer(
    filesetOrBuffer: WasmFileset | Uint8Array | ReadableStreamDefaultReader,
    modelAssetBufferOrDelegate?:
      | Uint8Array
      | ReadableStreamDefaultReader
      | 'CPU'
      | 'GPU',
    maybeDelegate?: 'CPU' | 'GPU',
  ): Promise<MaskTracker> {
    if (isWasmFileset(filesetOrBuffer)) {
      if (
        modelAssetBufferOrDelegate === undefined ||
        modelAssetBufferOrDelegate === 'CPU' ||
        modelAssetBufferOrDelegate === 'GPU'
      ) {
        throw new Error('Missing required argument after WasmFileset.');
      }
      return MaskTracker.createFromOptions(filesetOrBuffer, {
        baseOptions: {
          modelAssetBuffer: modelAssetBufferOrDelegate,
          delegate: maybeDelegate ?? 'GPU',
        },
      });
    }
    if (
      modelAssetBufferOrDelegate !== undefined &&
      modelAssetBufferOrDelegate !== 'CPU' &&
      modelAssetBufferOrDelegate !== 'GPU'
    ) {
      throw new Error('Expected delegate to be "CPU" or "GPU".');
    }
    const delegate = modelAssetBufferOrDelegate ?? 'GPU';
    return MaskTracker.createFromOptions({
      baseOptions: {modelAssetBuffer: filesetOrBuffer, delegate},
    });
  }

  // Removes and returns the errors that the Wasm exports reported since there
  // were `firstError` of them.
  private takeErrors(firstError = 0): string {
    return this.errors.splice(firstError).join(' ') || 'Unknown error';
  }

  // Calls the Wasm export `ident`, which returns 0 when it fails and does not
  // suspend. Throws the error that it reported, prefixed with `what`.
  private callOrThrow(
    what: string,
    ident: string,
    argTypes: string[],
    args: unknown[],
  ): void {
    // This can run between the moment a trackForVideo() call reports an error
    // and the moment it throws it. That error stays in `errors`: only the
    // errors that `ident` reports are taken here.
    const firstError = this.errors.length;
    const ok = this.wasm.ccall(ident, 'number', argTypes, args);
    const error = this.takeErrors(firstError);
    if (!ok) {
      throw new Error(`${what} failed: ${error}`);
    }
  }

  private checkOpen(): void {
    if (!this.handle || this.closeRequested) {
      throw new Error('MaskTracker is closed.');
    }
  }

  // Calls the Wasm export `ident`, which takes an object id and a selection of
  // points and a box. Throws its error, prefixed with `what`.
  private callWithSelection(
    what: string,
    ident: string,
    id: number,
    selection: ObjectSelection,
  ): void {
    const fgPts = selection.positivePoints ?? [];
    const bgPts = selection.negativePoints ?? [];
    const totalPts = fgPts.length + bgPts.length;
    let ptsPtr = 0;
    try {
      if (totalPts > 0) {
        ptsPtr = malloc(this.wasm, totalPts * 3 * 4);
        let base = ptsPtr >> 2;
        for (let i = 0; i < fgPts.length; ++i) {
          this.wasm.HEAPF32[base] = fgPts[i].x;
          this.wasm.HEAPF32[base + 1] = fgPts[i].y;
          this.wasm.HEAPF32[base + 2] = 1;
          base += 3;
        }
        for (let i = 0; i < bgPts.length; ++i) {
          this.wasm.HEAPF32[base] = bgPts[i].x;
          this.wasm.HEAPF32[base + 1] = bgPts[i].y;
          this.wasm.HEAPF32[base + 2] = 0;
          base += 3;
        }
      }
      const box = selection.box;
      this.callOrThrow(
        what,
        ident,
        [
          'number', // intptr_t handle_ptr
          'number', // int id
          'number', // const float* points_xy_pos
          'number', // int num_points
          'number', // int has_box
          'number', // float left
          'number', // float top
          'number', // float right
          'number', // float bottom
        ],
        [
          /* handlePtr= */ this.handle,
          /* id= */ id,
          // [x0, y0, pos0, x1, ...], with pos 1 for a positive point and 0
          // for a negative one, or 0 without points.
          /* pointsXyPos= */ ptsPtr,
          /* numPoints= */ totalPts,
          /* hasBox= */ box ? 1 : 0,
          /* left= */ box ? box.left : 0,
          /* top= */ box ? box.top : 0,
          /* right= */ box ? box.right : 0,
          /* bottom= */ box ? box.bottom : 0,
        ],
      );
    } finally {
      if (ptsPtr) this.wasm._free(ptsPtr);
    }
  }

  // Calls the Wasm export `ident`, which takes an object id and a selection of
  // strokes. Throws its error, prefixed with `what`.
  private callWithStrokes(
    what: string,
    ident: string,
    id: number,
    selection: StrokeSelection,
  ): void {
    const positiveStrokes = selection.positiveStrokes ?? [];
    const negativeStrokes = selection.negativeStrokes ?? [];
    // The positive strokes come first, as the Wasm export expects.
    const strokes = [...positiveStrokes, ...negativeStrokes];
    let pointCount = 0;
    for (const stroke of strokes) {
      pointCount += stroke.points.length;
    }
    let countsPtr = 0;
    let pointsPtr = 0;
    try {
      if (strokes.length > 0) {
        // An int32 point count per stroke.
        countsPtr = malloc(this.wasm, strokes.length * 4);
      }
      if (pointCount > 0) {
        // Two floats, x and y, per point.
        pointsPtr = malloc(this.wasm, pointCount * 2 * 4);
      }
      let pointIndex = pointsPtr >> 2;
      for (let i = 0; i < strokes.length; ++i) {
        const points = strokes[i].points;
        this.wasm.HEAP32[(countsPtr >> 2) + i] = points.length;
        for (const point of points) {
          this.wasm.HEAPF32[pointIndex] = point.x;
          this.wasm.HEAPF32[pointIndex + 1] = point.y;
          pointIndex += 2;
        }
      }
      this.callOrThrow(
        what,
        ident,
        [
          'number', // intptr_t handle_ptr
          'number', // int id
          'number', // const float* points_xy
          'number', // const int32_t* stroke_point_counts
          'number', // int num_positive_strokes
          'number', // int num_negative_strokes
        ],
        [
          /* handlePtr= */ this.handle,
          /* id= */ id,
          // [x0, y0, x1, ...] of all strokes, positive strokes first.
          /* pointsXy= */ pointsPtr,
          // The number of points of each stroke, in the same order.
          /* strokePointCounts= */ countsPtr,
          /* numPositiveStrokes= */ positiveStrokes.length,
          /* numNegativeStrokes= */ negativeStrokes.length,
        ],
      );
    } finally {
      if (countsPtr) this.wasm._free(countsPtr);
      if (pointsPtr) this.wasm._free(pointsPtr);
    }
  }

  /**
   * Starts tracking an object with `id` from the next frame onward. `id` must
   * be a 32-bit integer that is not in use by another tracked object.
   * @export
   */
  addObject(id: number, selection: ObjectSelection): void {
    this.checkOpen();
    checkObjectId(id);
    this.callWithSelection(
      `addObject(${id})`,
      'mask_tracker_add_object',
      id,
      selection,
    );
  }

  /**
   * Starts tracking an object with `id`, selected with strokes, from the next
   * frame onward. `id` must be a 32-bit integer that is not in use by another
   * tracked object, and `strokes` must have a positive stroke with a point.
   *
   * Models without stroke inputs, including EdgeTAM, emulate strokes with
   * points sampled along the positive strokes, and ignore negative strokes
   * (see `supportsStrokes()`).
   * @export
   */
  addObjectFromStrokes(id: number, strokes: StrokeSelection): void {
    this.checkOpen();
    checkObjectId(id);
    this.callWithStrokes(
      `addObjectFromStrokes(${id})`,
      'mask_tracker_add_object_from_strokes',
      id,
      strokes,
    );
  }

  /**
   * Restarts tracking the object with `id` from a new selection, from the next
   * frame onward. The object keeps its `id` and its place in the results.
   * @export
   */
  updateObject(id: number, selection: ObjectSelection): void {
    this.checkOpen();
    checkObjectId(id);
    this.callWithSelection(
      `updateObject(${id})`,
      'mask_tracker_update_object',
      id,
      selection,
    );
  }

  /**
   * Updates the object with `id` with strokes, from the next frame onward. The
   * object keeps its `id` and its place in the results.
   *
   * With a model that has stroke inputs (see `supportsStrokes()`), the strokes
   * refine the latest mask of the object: positive strokes add to it, negative
   * strokes remove from it. Pass all strokes of the current gesture, e.g. a
   * stroke as it grows while the user draws it, not only its new part.
   *
   * Models without stroke inputs, including EdgeTAM, restart tracking from
   * points sampled along the positive strokes, and ignore negative strokes.
   * @export
   */
  updateObjectFromStrokes(id: number, strokes: StrokeSelection): void {
    this.checkOpen();
    checkObjectId(id);
    this.callWithStrokes(
      `updateObjectFromStrokes(${id})`,
      'mask_tracker_update_object_from_strokes',
      id,
      strokes,
    );
  }

  /**
   * Returns whether the model has stroke inputs. If so, strokes are used as
   * drawn, and `updateObjectFromStrokes()` refines the latest mask of the
   * object. Otherwise strokes are emulated with points sampled along the
   * positive strokes.
   * @export
   */
  supportsStrokes(): boolean {
    this.checkOpen();
    const supported = this.wasm.ccall(
      'mask_tracker_supports_strokes',
      'number',
      ['number'],
      [this.handle],
    );
    return supported !== 0;
  }

  /**
   * Stops tracking the object with `id`.
   * @export
   */
  removeObject(id: number): void {
    this.checkOpen();
    checkObjectId(id);
    this.callOrThrow(
      `removeObject(${id})`,
      'mask_tracker_remove_object',
      ['number', 'number'],
      [this.handle, id],
    );
  }

  /**
   * Clears all tracked objects and resets internal tracking state.
   * @export
   */
  reset(): void {
    this.checkOpen();
    this.callOrThrow(
      'reset()',
      'mask_tracker_reset',
      ['number'],
      [this.handle],
    );
  }

  /**
   * Tracks objects in the provided video frame. Calls are processed one after
   * the other, in the order they were made.
   *
   * Pixels from `HTMLVideoElement`, `HTMLCanvasElement`, `OffscreenCanvas`,
   * and `ImageBitmap` inputs are snapshotted synchronously when called. For an
   * `ImageData` input, do not mutate its pixel buffer until the returned
   * promise settles. `timestampMs` is truncated to a 64-bit integer in C++ and
   * must increase monotonically across frames.
   *
   * @export
   */
  async trackForVideo(
    image: MaskTrackerImageSource,
    timestampMs: number,
  ): Promise<MaskTrackerResult> {
    this.checkOpen();
    // The timestamp is a 64-bit integer in C++.
    if (
      !Number.isFinite(timestampMs) ||
      Math.abs(timestampMs) > Number.MAX_SAFE_INTEGER
    ) {
      throw new Error(
        `timestampMs must be a finite number, got ${timestampMs}.`,
      );
    }
    // Snapshot live video/canvas frames synchronously before waiting on the
    // mutex so queued calls process the pixels from the moment they were made.
    const imageData = this.extractImageData(image);
    const {width, height, data} = imageData;
    const byteLength = data.byteLength;
    if (
      !(data instanceof Uint8ClampedArray) ||
      width <= 0 ||
      height <= 0 ||
      byteLength !== width * height * 4
    ) {
      throw new Error('The input image must hold 8-bit RGBA pixels.');
    }
    return await this.trackMutex.runExclusive(() =>
      this.trackForVideoImpl(imageData, timestampMs),
    );
  }

  private async trackForVideoImpl(
    imageData: ImageData,
    timestampMs: number,
  ): Promise<MaskTrackerResult> {
    this.checkOpen();
    const {width, height, data} = imageData;
    const byteLength = data.byteLength;
    if (byteLength > this.pixelBufSize) {
      if (this.pixelBufPtr) {
        this.wasm._free(this.pixelBufPtr);
        this.pixelBufPtr = 0;
        this.pixelBufSize = 0;
      }
      this.pixelBufPtr = malloc(this.wasm, byteLength);
      this.pixelBufSize = byteLength;
    }
    this.wasm.HEAPU8.set(data, this.pixelBufPtr);

    this.wasmInFlight = true;
    try {
      const loggerTs = this.loggerTimestamp++;
      if (this.delegate === 'GPU') {
        this.logger?.recordGpuInputArrival(loggerTs);
      } else {
        this.logger?.recordCpuInputArrival(loggerTs);
      }
      let ok: number;
      try {
        ok = await this.wasm.ccall(
          'mask_tracker_track_for_video',
          'number',
          [
            'number', // intptr_t handle_ptr
            'number', // const uint8_t* rgba_ptr
            'number', // int rgba_size
            'number', // int width
            'number', // int height
            'number', // double timestamp_ms
          ],
          [
            /* handlePtr= */ this.handle,
            /* rgbaPtr= */ this.pixelBufPtr,
            /* rgbaSize= */ byteLength,
            /* width= */ width,
            /* height= */ height,
            /* timestampMs= */ timestampMs,
          ],
          {async: true},
        );
      } catch (e) {
        // Discard any error pushed before a Wasm trap / JSPI rejection so it
        // cannot leak into a later call.
        this.errors.length = 0;
        throw e;
      }
      if (!ok) {
        throw new Error(`trackForVideo() failed: ${this.takeErrors()}`);
      }
      this.errors.length = 0;
      this.logger?.recordInvocationEnd(loggerTs);

      const objCount = this.wasm.ccall(
        'mask_tracker_result_object_count',
        'number',
        ['number'],
        [this.handle],
      );
      const maskW = this.wasm.ccall(
        'mask_tracker_result_mask_width',
        'number',
        ['number'],
        [this.handle],
      );
      const maskH = this.wasm.ccall(
        'mask_tracker_result_mask_height',
        'number',
        ['number'],
        [this.handle],
      );

      // An int32 id, followed by 6 floats.
      const idPtr = malloc(this.wasm, 4 + 6 * 4);
      const metaPtr = idPtr + 4;
      const objects: TrackedObject[] = [];
      try {
        for (let i = 0; i < objCount; ++i) {
          const hasMeta = this.wasm.ccall(
            'mask_tracker_result_object_meta',
            'number',
            ['number', 'number', 'number', 'number'],
            [this.handle, i, idPtr, metaPtr],
          );
          if (!hasMeta) {
            throw new Error(`trackForVideo() failed to read object ${i}.`);
          }
          const base = metaPtr >> 2;
          const mPtr = this.wasm.ccall(
            'mask_tracker_result_object_mask_ptr',
            'number',
            ['number', 'number'],
            [this.handle, i],
          );
          let mask: ImageData | undefined;
          if (mPtr && maskW > 0 && maskH > 0) {
            const copy = new Uint8ClampedArray(maskW * maskH * 4);
            copy.set(this.wasm.HEAPU8.subarray(mPtr, mPtr + copy.length));
            mask = new ImageData(copy, maskW, maskH);
          }
          objects.push({
            id: this.wasm.HEAP32[idPtr >> 2],
            score: this.wasm.HEAPF32[base],
            iouPrediction: this.wasm.HEAPF32[base + 1],
            boundingBox: {
              left: this.wasm.HEAPF32[base + 2],
              top: this.wasm.HEAPF32[base + 3],
              right: this.wasm.HEAPF32[base + 4],
              bottom: this.wasm.HEAPF32[base + 5],
            },
            mask,
          });
        }
      } finally {
        this.wasm._free(idPtr);
      }

      let categoryMask: ImageData | undefined;
      const catPtr = this.wasm.ccall(
        'mask_tracker_result_category_mask_ptr',
        'number',
        ['number'],
        [this.handle],
      );
      if (catPtr && maskW > 0 && maskH > 0) {
        const copy = new Uint8ClampedArray(maskW * maskH * 4);
        copy.set(this.wasm.HEAPU8.subarray(catPtr, catPtr + copy.length));
        categoryMask = new ImageData(copy, maskW, maskH);
      }

      return {objects, categoryMask, timestampMs};
    } finally {
      this.wasmInFlight = false;
      if (this.closeRequested) {
        try {
          this.closeImpl();
        } catch (e) {
          // Do not replace the in-flight frame's result/error or surface an
          // unhandled rejection during deferred teardown.
          console.error('MaskTracker.close() failed:', e);
        }
      }
    }
  }

  /**
   * Releases all native resources. When no `trackForVideo()` call is in
   * flight, resources are released synchronously; otherwise they are released
   * as soon as the in-flight call returns, and any queued calls are rejected.
   *
   * @export
   */
  close(): void {
    if (this.closeRequested) return;
    this.closeRequested = true;
    if (!this.wasmInFlight) {
      this.closeImpl();
    }
  }

  private closeImpl(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      if (this.pixelBufPtr) {
        this.wasm._free(this.pixelBufPtr);
        this.pixelBufPtr = 0;
        this.pixelBufSize = 0;
      }
      if (this.handle) {
        const handle = this.handle;
        this.handle = 0;
        this.wasm.ccall('mask_tracker_close', null, ['number'], [handle]);
      }
    } finally {
      try {
        this.logger?.logSessionEnd();
        this.logger?.close();
      } finally {
        this.destroyOwnedDevice();
      }
    }
  }

  private getMediapipeApiKey(): string | undefined {
    if (typeof this.wasm._mediapipeLoggerGetEncodedApiKey !== 'function') {
      return undefined;
    }
    try {
      const ptr = this.wasm._mediapipeLoggerGetEncodedApiKey();
      return ptr ? atob(this.wasm.UTF8ToString(ptr)) : undefined;
    } catch {
      return undefined;
    }
  }

  private destroyOwnedDevice(): void {
    const device = this.ownedDevice;
    if (!device) return;
    this.ownedDevice = null;
    clearOwnedWebGpuDevice(this.wasm, device);
    device.destroy();
  }

  private extractImageData(image: MaskTrackerImageSource): ImageData {
    if (isImageData(image)) {
      return image;
    }
    const w =
      typeof HTMLVideoElement !== 'undefined' &&
      image instanceof HTMLVideoElement
        ? image.videoWidth
        : image.width;
    const h =
      typeof HTMLVideoElement !== 'undefined' &&
      image instanceof HTMLVideoElement
        ? image.videoHeight
        : image.height;
    if (w <= 0 || h <= 0) {
      throw new Error('Input video/canvas has zero dimensions.');
    }
    if (!this.scratchCanvas) {
      if (typeof document !== 'undefined') {
        const canvas = document.createElement('canvas');
        this.scratchCanvas = canvas;
        this.scratchCtx = canvas.getContext('2d', {
          willReadFrequently: true,
        });
      } else if (typeof OffscreenCanvas !== 'undefined') {
        const canvas = new OffscreenCanvas(w, h);
        this.scratchCanvas = canvas;
        this.scratchCtx = canvas.getContext('2d', {
          willReadFrequently: true,
        });
      } else {
        throw new Error('Canvas is not supported in this environment.');
      }
    }
    if (this.scratchCanvas.width !== w || this.scratchCanvas.height !== h) {
      this.scratchCanvas.width = w;
      this.scratchCanvas.height = h;
    }
    if (!this.scratchCtx) {
      throw new Error('Failed to obtain 2D canvas context.');
    }
    // Without this, a frame with transparent pixels would be blended with the
    // previous frame.
    this.scratchCtx.clearRect(0, 0, w, h);
    this.scratchCtx.drawImage(image, 0, 0, w, h);
    return this.scratchCtx.getImageData(0, 0, w, h);
  }
}


