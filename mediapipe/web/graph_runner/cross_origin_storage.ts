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

import type {
  CrossOriginStorageFileHandle,
  CrossOriginStorageGetFileHandleOptions,
  CrossOriginStorageManager,
  CrossOriginStorageScope,
  CrossOriginStorageWritable,
  ModelCrossOriginStorageOptionInputs,
  NavigatorWithCrossOriginStorage,
} from './cross_origin_storage_types';

export type {CrossOriginStorageScope, ModelCrossOriginStorageOptionInputs};

/** Validated Cross-Origin Storage options extracted from model options. */
export interface ValidatedModelCrossOriginStorageOptions {
  readonly sha256?: string;
  readonly scope?: CrossOriginStorageScope;
}

/** Result returned by `fetchStreamWithCrossOriginStorage`. */
export interface CrossOriginStorageStreamResult {
  /** Stream reader for the consumer to read bytes from. */
  readonly reader: ReadableStreamDefaultReader<Uint8Array>;
  /**
   * Resolves once any active Cross-Origin Storage write (and browser-side
   * SHA-256 verification) finishes, or immediately when no write verification
   * is running. Rejects if the browser reports a hash mismatch (`DataError`).
   */
  readonly verifyComplete: Promise<void>;
  /** Byte length of the stream if known from the stored file or HTTP headers. */
  readonly contentLength?: number;
}

type LookupResult =
  | {readonly status: 'hit'; readonly file: Blob}
  | {readonly status: 'miss'}
  | {readonly status: 'unavailable'};

/**
 * Validates `modelAssetSha256` and `crossOriginStorage` alongside
 * `modelAssetPath` and `modelAssetBuffer`.
 *
 * Throws synchronously in every browser when options are combined
 * inconsistently.
 */
export function validateModelCrossOriginStorageOptions(
  options: ModelCrossOriginStorageOptionInputs,
): ValidatedModelCrossOriginStorageOptions {
  const scope =
    options.crossOriginStorage === false
      ? undefined
      : options.crossOriginStorage;
  let sha256: string | undefined;
  if (options.modelAssetSha256 !== undefined) {
    if (
      typeof options.modelAssetSha256 !== 'string' ||
      options.modelAssetSha256.length === 0
    ) {
      throw new Error(
        'baseOptions.modelAssetSha256 must be a non-empty string.',
      );
    }
    sha256 = options.modelAssetSha256.toLowerCase();
  }

  const hasPath = Boolean(options.modelAssetPath);
  const hasBuffer = Boolean(options.modelAssetBuffer);

  if (sha256 !== undefined && !hasPath) {
    throw new Error(
      'baseOptions.modelAssetSha256 can only be set together with baseOptions.modelAssetPath.',
    );
  }
  if (scope !== undefined) {
    if (hasBuffer) {
      throw new Error(
        'baseOptions.crossOriginStorage cannot be used with baseOptions.modelAssetBuffer.',
      );
    }
    if (!hasPath) {
      throw new Error(
        'baseOptions.crossOriginStorage requires baseOptions.modelAssetPath and baseOptions.modelAssetSha256.',
      );
    }
    if (sha256 === undefined) {
      throw new Error(
        'baseOptions.crossOriginStorage with baseOptions.modelAssetPath requires baseOptions.modelAssetSha256.',
      );
    }
  }
  return {sha256, scope};
}

/**
 * Returns the browser's `CrossOriginStorageManager` if available and shaped as
 * expected, or `undefined` otherwise.
 */
export function getCrossOriginStorageManager():
  | CrossOriginStorageManager
  | undefined {
  try {
    const nav = (globalThis as {navigator?: NavigatorWithCrossOriginStorage})
      .navigator;
    const manager = nav?.crossOriginStorage;
    if (manager && typeof manager.getFileHandle === 'function') {
      return manager;
    }
  } catch {
    // Restricted contexts may throw when reading navigator properties.
  }
  return undefined;
}

function getErrorName(error: unknown): string | undefined {
  if (typeof error === 'object' && error !== null && 'name' in error) {
    const name = (error as {name?: unknown}).name;
    if (typeof name === 'string') {
      return name;
    }
  }
  return undefined;
}

function buildWriteOptions(
  scope: CrossOriginStorageScope,
): CrossOriginStorageGetFileHandleOptions {
  if (scope === 'same-site') {
    return {create: true};
  }
  if (Array.isArray(scope)) {
    return {create: true, origins: [...scope]};
  }
  return {create: true, origins: scope};
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (
    bytes.buffer instanceof ArrayBuffer &&
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength
  ) {
    return bytes.buffer;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

function isFormatValidationError(errorName: string | undefined): boolean {
  return errorName === 'TypeError' || errorName === 'SyntaxError';
}

async function lookupInCrossOriginStorage(
  manager: CrossOriginStorageManager,
  sha256: string,
): Promise<LookupResult> {
  let handle: CrossOriginStorageFileHandle;
  try {
    handle = await manager.getFileHandle({
      algorithm: 'SHA-256',
      value: sha256,
    });
  } catch (err) {
    const errorName = getErrorName(err);
    if (errorName === 'NotFoundError') {
      return {status: 'miss'};
    }
    if (isFormatValidationError(errorName)) {
      throw err;
    }
    if (errorName === 'SecurityError' || errorName === 'NotAllowedError') {
      return {status: 'unavailable'};
    }
    console.warn(
      `Cross-Origin Storage lookup failed for sha256 ${sha256}; falling back to network:`,
      err,
    );
    return {status: 'unavailable'};
  }
  if (!handle || typeof handle.getFile !== 'function') {
    return {status: 'unavailable'};
  }
  try {
    const file = await handle.getFile();
    return {status: 'hit', file};
  } catch (err) {
    const errorName = getErrorName(err);
    if (errorName === 'NotFoundError') {
      return {status: 'miss'};
    }
    if (errorName === 'SecurityError' || errorName === 'NotAllowedError') {
      return {status: 'unavailable'};
    }
    console.warn(
      `Cross-Origin Storage lookup failed for sha256 ${sha256}; falling back to network:`,
      err,
    );
    return {status: 'unavailable'};
  }
}

async function openWritableForCrossOriginStorage(
  manager: CrossOriginStorageManager,
  url: string,
  sha256: string,
  scope: CrossOriginStorageScope,
): Promise<CrossOriginStorageWritable | undefined> {
  let handle: CrossOriginStorageFileHandle;
  try {
    handle = await manager.getFileHandle(
      {algorithm: 'SHA-256', value: sha256},
      buildWriteOptions(scope),
    );
  } catch (err) {
    const errorName = getErrorName(err);
    if (isFormatValidationError(errorName)) {
      throw err;
    }
    if (errorName !== 'QuotaExceededError') {
      console.warn(
        `Cross-Origin Storage write could not start for ${url} (sha256: ${sha256}); continuing without verification:`,
        err,
      );
    }
    return undefined;
  }
  if (!handle || typeof handle.createWritable !== 'function') {
    return undefined;
  }
  try {
    return await handle.createWritable();
  } catch (err) {
    if (getErrorName(err) !== 'QuotaExceededError') {
      console.warn(
        `Cross-Origin Storage write could not start for ${url} (sha256: ${sha256}); continuing without verification:`,
        err,
      );
    }
    return undefined;
  }
}

async function fetchRawBytes(
  url: string,
  errorPrefix: string,
): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${errorPrefix} ${url} (${response.status})`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function storeBytesInCrossOriginStorage(
  manager: CrossOriginStorageManager,
  url: string,
  sha256: string,
  scope: CrossOriginStorageScope,
  bytes: Uint8Array,
): Promise<void> {
  const writable = await openWritableForCrossOriginStorage(
    manager,
    url,
    sha256,
    scope,
  );
  if (!writable) {
    return;
  }
  let closed = false;
  try {
    await writable.write(toArrayBuffer(bytes));
    closed = true;
    await writable.close();
  } catch (err) {
    if (!closed && typeof writable.abort === 'function') {
      await writable.abort(err).catch(() => {});
    }
    const errorName = getErrorName(err);
    if (errorName === 'DataError') {
      throw new Error(
        `SHA-256 mismatch for ${url}: downloaded bytes did not match expected hash ${sha256}.`,
      );
    }
    if (errorName !== 'QuotaExceededError') {
      console.warn(
        `Cross-Origin Storage write failed for ${url} (sha256: ${sha256}); continuing without verification:`,
        err,
      );
    }
  }
}

/**
 * Fetches a buffered binary asset using Cross-Origin Storage when available.
 *
 * - When COS is unavailable or blocked, fetches from the network without hash
 *   verification.
 * - On a COS hit, returns the stored bytes without network traffic.
 * - On a COS miss, downloads from `url` and writes into COS, relying on the
 *   browser's SHA-256 verification on `writable.close()` (throwing an error
 *   naming `url` and `sha256` on `DataError`, while tolerating
 *   `QuotaExceededError` and other storage write errors).
 */
export async function fetchBytesWithCrossOriginStorage(
  url: string,
  sha256: string,
  scope: CrossOriginStorageScope,
  errorPrefix = 'Failed to fetch:',
): Promise<Uint8Array> {
  const normalizedSha256 = sha256.toLowerCase();
  const manager = getCrossOriginStorageManager();
  if (!manager) {
    return fetchRawBytes(url, errorPrefix);
  }

  const lookup = await lookupInCrossOriginStorage(manager, normalizedSha256);
  if (lookup.status === 'unavailable') {
    return fetchRawBytes(url, errorPrefix);
  }
  if (lookup.status === 'hit') {
    return new Uint8Array(await lookup.file.arrayBuffer());
  }

  const bytes = await fetchRawBytes(url, errorPrefix);
  await storeBytesInCrossOriginStorage(
    manager,
    url,
    normalizedSha256,
    scope,
    bytes,
  );
  return bytes;
}

interface RawStreamResult {
  readonly body: ReadableStream<Uint8Array>;
  readonly contentLength?: number;
}

async function fetchRawStream(
  url: string,
  errorPrefix: string,
): Promise<RawStreamResult> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${errorPrefix} ${url} (${response.status})`);
  }
  if (!response.body) {
    throw new Error(`No response body when fetching ${url}.`);
  }
  const rawLen = Number(response.headers?.get?.('content-length') || 0);
  return {
    body: response.body,
    contentLength: rawLen > 0 ? rawLen : undefined,
  };
}

/**
 * Fetches a streamed model asset using Cross-Origin Storage when available.
 *
 * - When COS is unavailable or blocked, fetches from the network without hash
 *   verification (`verifyComplete` resolves immediately).
 * - On a COS hit, streams from the stored file without network traffic.
 * - On a COS miss, tees the network response between the returned `reader` and
 *   a COS writable. Callers MUST await `verifyComplete` before reporting load
 *   completion and tear down partial state if it rejects (hash mismatch).
 */
export async function fetchStreamWithCrossOriginStorage(
  url: string,
  sha256: string,
  scope: CrossOriginStorageScope,
  errorPrefix = 'Failed to fetch:',
): Promise<CrossOriginStorageStreamResult> {
  const normalizedSha256 = sha256.toLowerCase();
  const manager = getCrossOriginStorageManager();
  if (!manager) {
    const {body, contentLength} = await fetchRawStream(url, errorPrefix);
    return {
      reader: body.getReader(),
      verifyComplete: Promise.resolve(),
      contentLength,
    };
  }

  const lookup = await lookupInCrossOriginStorage(manager, normalizedSha256);
  if (lookup.status === 'unavailable') {
    const {body, contentLength} = await fetchRawStream(url, errorPrefix);
    return {
      reader: body.getReader(),
      verifyComplete: Promise.resolve(),
      contentLength,
    };
  }
  if (lookup.status === 'hit') {
    const fileStream = lookup.file.stream();
    const contentLength = lookup.file.size > 0 ? lookup.file.size : undefined;
    return {
      reader: fileStream.getReader(),
      verifyComplete: Promise.resolve(),
      contentLength,
    };
  }

  const {body, contentLength} = await fetchRawStream(url, errorPrefix);

  let writable: CrossOriginStorageWritable | undefined;
  try {
    writable = await openWritableForCrossOriginStorage(
      manager,
      url,
      normalizedSha256,
      scope,
    );
  } catch (err) {
    await body.cancel().catch(() => {});
    throw err;
  }
  if (!writable) {
    return {
      reader: body.getReader(),
      verifyComplete: Promise.resolve(),
      contentLength,
    };
  }

  const [consumerStream, storeStream] = body.tee();
  const verifyComplete = (async () => {
    try {
      await storeStream.pipeTo(writable);
    } catch (err) {
      void storeStream.cancel().catch(() => {});
      const errorName = getErrorName(err);
      if (errorName === 'DataError') {
        throw new Error(
          `SHA-256 mismatch for ${url}: downloaded bytes did not match expected hash ${normalizedSha256}.`,
        );
      }
      if (errorName === 'QuotaExceededError') {
        // The browser checks the hash before enforcing storage/write limits.
        return;
      }
      console.warn(
        `Cross-Origin Storage write failed for ${url} (sha256: ${normalizedSha256}); continuing without verification:`,
        err,
      );
    }
  })();
  // Prevent unhandledRejection if the consumer aborts before awaiting
  // verifyComplete; callers awaiting verifyComplete still observe rejection.
  void verifyComplete.catch(() => {});

  return {reader: consumerStream.getReader(), verifyComplete, contentLength};
}

/** Result returned by `createCrossOriginStorageWasmInstantiator`. */
export interface CrossOriginStorageWasmInstantiator {
  /** Emscripten `instantiateWasm` callback backed by a pre-compiled module. */
  readonly instantiateWasm: (
    imports: WebAssembly.Imports,
    receiveInstance: (
      instance: WebAssembly.Instance,
      module?: WebAssembly.Module,
    ) => void,
  ) => WebAssembly.Exports;
  /**
   * Rejects if `WebAssembly.instantiate` fails, so callers can race
   * Emscripten's `ModuleFactory` promise (which otherwise hangs when
   * `instantiateWasm` fails asynchronously).
   */
  readonly failure: Promise<never>;
  /**
   * Cancels pending instantiation and drops references to the compiled module
   * and failure promise once module loading settles.
   */
  cancel(): void;
}

/** Options for `createCrossOriginStorageWasmInstantiator`. */
export interface CrossOriginStorageWasmInstantiatorOptions {
  readonly scope?: CrossOriginStorageScope | false;
  readonly wasmHash?: string;
  readonly wasmLoaderScriptUrl?: string;
  readonly locateFile?: (filename: string) => string;
}

function deriveWasmUrl(
  wasmLoaderScriptUrl?: string,
  locateFile?: (filename: string) => string,
): string {
  const loaderPath = wasmLoaderScriptUrl?.split(/[?#]/)[0];
  const basename = loaderPath?.slice(loaderPath.lastIndexOf('/') + 1);
  const wasmFilename =
    basename && /\.m?js$/.test(basename)
      ? basename.replace(/\.m?js$/, '.wasm')
      : 'module.wasm';
  if (locateFile) {
    return locateFile(wasmFilename);
  }
  if (wasmLoaderScriptUrl && loaderPath !== undefined) {
    const suffix = wasmLoaderScriptUrl.slice(loaderPath.length);
    if (basename && /\.m?js$/.test(basename)) {
      return `${loaderPath.replace(/\.m?js$/, '.wasm')}${suffix}`;
    }
    const dir = loaderPath.slice(0, loaderPath.lastIndexOf('/') + 1);
    return `${dir}${wasmFilename}${suffix}`;
  }
  return wasmFilename;
}

/**
 * Fetches and compiles a Wasm binary via Cross-Origin Storage and returns an
 * Emscripten `instantiateWasm` hook, or `undefined` when COS is disabled,
 * unavailable, or missing a hash.
 *
 * Performing fetch, hash verification, and `WebAssembly.compile` upfront
 * ensures those errors reject directly before `ModuleFactory` is invoked.
 */
export async function createCrossOriginStorageWasmInstantiator(
  options: CrossOriginStorageWasmInstantiatorOptions,
): Promise<CrossOriginStorageWasmInstantiator | undefined> {
  const scope = options.scope === false ? undefined : options.scope;
  if (scope === undefined || !getCrossOriginStorageManager()) {
    return undefined;
  }
  if (!options.wasmHash) {
    console.warn(
      'crossOriginStorage is enabled for Wasm fileset, but the Wasm loader ' +
        'script does not carry an embedded wasmHash. Loading Wasm without ' +
        'Cross-Origin Storage.',
    );
    return undefined;
  }
  const wasmUrl = deriveWasmUrl(
    options.wasmLoaderScriptUrl,
    options.locateFile,
  );
  const bytes = await fetchBytesWithCrossOriginStorage(
    wasmUrl,
    options.wasmHash,
    scope,
    'Failed to fetch Wasm binary:',
  );
  let compiledModule: WebAssembly.Module | undefined =
    await WebAssembly.compile(toArrayBuffer(bytes));

  let canceled = false;
  let rejectFailure: ((err: unknown) => void) | undefined;
  const failure = new Promise<never>((_, reject) => {
    rejectFailure = reject;
  });
  // Prevent unhandledRejection if ModuleFactory throws synchronously before
  // Promise.race attaches a handler.
  void failure.catch(() => {});
  const instantiateWasm: CrossOriginStorageWasmInstantiator['instantiateWasm'] =
    (imports, receiveInstance) => {
      const moduleToInstantiate = compiledModule;
      if (canceled || !moduleToInstantiate) {
        return {};
      }
      void (async () => {
        try {
          const instance = await WebAssembly.instantiate(
            moduleToInstantiate,
            imports,
          );
          if (canceled) {
            return;
          }
          receiveInstance(instance, moduleToInstantiate);
        } catch (err) {
          if (!canceled) {
            rejectFailure?.(err);
          }
        } finally {
          rejectFailure = undefined;
          compiledModule = undefined;
        }
      })();
      return {};
    };
  return {
    instantiateWasm,
    failure,
    cancel() {
      canceled = true;
      rejectFailure = undefined;
      compiledModule = undefined;
    },
  };
}
