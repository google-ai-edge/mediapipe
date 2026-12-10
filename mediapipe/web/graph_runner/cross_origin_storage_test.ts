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
  createCrossOriginStorageWasmInstantiator,
  fetchBytesWithCrossOriginStorage,
  fetchStreamWithCrossOriginStorage,
  validateModelCrossOriginStorageOptions,
} from '../../web/graph_runner/cross_origin_storage';
import type {
  CrossOriginStorageFileHandle,
  CrossOriginStorageGetFileHandleOptions,
  CrossOriginStorageHash,
  CrossOriginStorageManager,
  CrossOriginStorageWritable,
} from '../../web/graph_runner/cross_origin_storage_types';
import {
  createMediaPipeLib,
  FileLocator,
  InstantiateWasmCallback,
  WasmModule,
} from '../../web/graph_runner/graph_runner';

const VALID_SHA256 = 'a'.repeat(64);
const VALID_SHA256_UPPER = 'A'.repeat(64);

function makeDomError(name: string, message = name): Error {
  const err = new Error(message);
  err.name = name;
  return err;
}

function makeBlobFromBytes(bytes: Uint8Array): Blob {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return {
    size: copy.byteLength,
    arrayBuffer: async () => copy.buffer,
    stream: () =>
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(copy);
          controller.close();
        },
      }),
  } as unknown as Blob;
}

function makeChunkedStream(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  let index = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(chunks[index++]);
      } else {
        controller.close();
      }
    },
  });
}

async function readAllChunks(
  reader: ReadableStreamDefaultReader<Uint8Array>,
): Promise<Uint8Array> {
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

function mockNavigatorCrossOriginStorage(
  manager: CrossOriginStorageManager | undefined,
): () => void {
  const originalDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    'navigator',
  );
  Object.defineProperty(globalThis, 'navigator', {
    value: manager ? {crossOriginStorage: manager} : {},
    configurable: true,
    writable: true,
  });
  return () => {
    if (originalDescriptor) {
      Object.defineProperty(globalThis, 'navigator', originalDescriptor);
    } else {
      Reflect.deleteProperty(globalThis, 'navigator');
    }
  };
}

interface FakeWritableCapture {
  readonly writable: CrossOriginStorageWritable;
  readonly chunks: Uint8Array[];
  closed: boolean;
  aborted: boolean;
}

function createFakeWritable(
  onClose?: (chunks: Uint8Array[]) => Promise<void> | void,
  onWrite?: () => Promise<void> | void,
  onAbort?: () => Promise<void> | void,
): FakeWritableCapture {
  const chunks: Uint8Array[] = [];
  const capture: FakeWritableCapture = {
    writable: undefined as unknown as CrossOriginStorageWritable,
    chunks,
    closed: false,
    aborted: false,
  };
  const baseStream = new WritableStream<Uint8Array>({
    write(chunk) {
      chunks.push(new Uint8Array(chunk));
    },
    async close() {
      capture.closed = true;
      await onClose?.(chunks);
    },
  });
  const writable = baseStream as unknown as CrossOriginStorageWritable;
  writable.write = async (data: ArrayBuffer | ArrayBufferView | Blob) => {
    await onWrite?.();
    if (data instanceof ArrayBuffer) {
      chunks.push(new Uint8Array(data));
    } else if (ArrayBuffer.isView(data)) {
      chunks.push(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      );
    } else {
      chunks.push(new Uint8Array(await data.arrayBuffer()));
    }
  };
  writable.close = async () => {
    capture.closed = true;
    await onClose?.(chunks);
  };
  writable.abort = async () => {
    capture.aborted = true;
    await onAbort?.();
  };
  (capture as {writable: CrossOriginStorageWritable}).writable = writable;
  return capture;
}

describe('Cross-Origin Storage validation', () => {
  it('validates BaseOptions COS field combinations', () => {
    expect(
      validateModelCrossOriginStorageOptions({
        modelAssetPath: 'https://example.com/model.task',
        modelAssetSha256: VALID_SHA256_UPPER,
      }),
    ).toEqual({sha256: VALID_SHA256, scope: undefined});

    expect(
      validateModelCrossOriginStorageOptions({
        modelAssetPath: 'https://example.com/model.task',
        modelAssetSha256: VALID_SHA256,
        crossOriginStorage: false,
      }),
    ).toEqual({sha256: VALID_SHA256, scope: undefined});

    expect(
      validateModelCrossOriginStorageOptions({
        modelAssetPath: 'https://example.com/model.task',
        modelAssetSha256: VALID_SHA256,
        crossOriginStorage: '*',
      }),
    ).toEqual({sha256: VALID_SHA256, scope: '*'});

    expect(
      validateModelCrossOriginStorageOptions({
        modelAssetBuffer: new Uint8Array([1]),
        crossOriginStorage: false,
      }),
    ).toEqual({sha256: undefined, scope: undefined});

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetSha256: VALID_SHA256,
      }),
    ).toThrowError(/can only be set together with baseOptions\.modelAssetPath/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetBuffer: new Uint8Array([1]),
        modelAssetSha256: VALID_SHA256,
      }),
    ).toThrowError(/can only be set together with baseOptions\.modelAssetPath/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetPath: 'https://example.com/model.task',
        crossOriginStorage: '*',
      }),
    ).toThrowError(/requires baseOptions\.modelAssetSha256/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetBuffer: new Uint8Array([1]),
        crossOriginStorage: '*',
      }),
    ).toThrowError(/cannot be used with baseOptions\.modelAssetBuffer/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        crossOriginStorage: 'same-site',
      }),
    ).toThrowError(
      /requires baseOptions\.modelAssetPath and baseOptions\.modelAssetSha256/,
    );

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetPath: 'https://example.com/model.task',
        modelAssetSha256: '',
      }),
    ).toThrowError(/modelAssetSha256 must be a non-empty string/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetBuffer: new Uint8Array([1]),
        modelAssetSha256: '',
      }),
    ).toThrowError(/modelAssetSha256 must be a non-empty string/);

    expect(() =>
      validateModelCrossOriginStorageOptions({
        modelAssetSha256: 123 as unknown as string,
      }),
    ).toThrowError(/modelAssetSha256 must be a non-empty string/);
  });
});

describe('fetchBytesWithCrossOriginStorage', () => {
  const sampleBytes = new Uint8Array([10, 20, 30, 40]);
  const wrongBytes = new Uint8Array([99, 98, 97, 96]);
  const sampleHash = VALID_SHA256;
  let originalFetch: typeof fetch;
  let restoreNavigator: (() => void) | undefined;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    restoreNavigator?.();
    restoreNavigator = undefined;
  });

  it('fetches from network without checking when COS is unavailable', async () => {
    restoreNavigator = mockNavigatorCrossOriginStorage(undefined);
    const fetchSpy = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => wrongBytes.buffer.slice(0),
    });
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(result).toEqual(wrongBytes);
    expect(fetchSpy).toHaveBeenCalledOnceWith('https://example.com/model.task');
  });

  it('fetches from network without checking when COS is blocked by Permissions Policy', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.rejectWith(makeDomError('SecurityError')),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const fetchSpy = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => wrongBytes.buffer.slice(0),
    });
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(result).toEqual(wrongBytes);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('uses COS hit directly without network fetch or extra writes', async () => {
    const getFileHandleSpy = jasmine
      .createSpy('getFileHandle')
      .and.callFake(async (): Promise<CrossOriginStorageFileHandle> => ({
        getFile: async () => makeBlobFromBytes(sampleBytes),
        createWritable: async () => createFakeWritable().writable,
      }));
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle: getFileHandleSpy,
    });
    const fetchSpy = jasmine.createSpy('fetch');
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      'same-site',
    );
    expect(result).toEqual(sampleBytes);
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(getFileHandleSpy).toHaveBeenCalledOnceWith({
      algorithm: 'SHA-256',
      value: sampleHash,
    });
  });

  it('passes scope options correctly when storing on COS miss', async () => {
    const writeCalls: Array<CrossOriginStorageGetFileHandleOptions | undefined> =
      [];
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ): Promise<CrossOriginStorageFileHandle> => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            writeCalls.push(opts);
            const capture = createFakeWritable();
            return {
              getFile: async () => makeBlobFromBytes(sampleBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.callFake(async () => ({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    })) as unknown as typeof fetch;

    await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      'same-site',
    );
    await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      ['https://partner.example'],
    );
    await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(writeCalls).toEqual([
      {create: true},
      {create: true, origins: ['https://partner.example']},
      {create: true, origins: '*'},
    ]);
  });

  it('downloads and stores into COS on miss', async () => {
    let capture: FakeWritableCapture | undefined;
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ): Promise<CrossOriginStorageFileHandle> => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            capture = createFakeWritable();
            return {
              getFile: async () => makeBlobFromBytes(sampleBytes),
              createWritable: async () => capture!.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(result).toEqual(sampleBytes);
    expect(capture?.closed).toBeTrue();
    expect(capture?.chunks).toEqual([sampleBytes]);
  });

  it('fails load on DataError (SHA-256 mismatch)', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(() => {
              throw makeDomError('DataError');
            });
            return {
              getFile: async () => makeBlobFromBytes(wrongBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => wrongBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    await expectAsync(
      fetchBytesWithCrossOriginStorage(
        'https://example.com/corrupt.task',
        sampleHash,
        '*',
      ),
    ).toBeRejectedWithError(
      new RegExp(`https://example\\.com/corrupt\\.task.*${sampleHash}`),
    );
  });

  it('still succeeds when COS store fails with QuotaExceededError', async () => {
    const warnSpy = spyOn(console, 'warn');
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(() => {
              throw makeDomError('QuotaExceededError');
            });
            return {
              getFile: async () => makeBlobFromBytes(sampleBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(result).toEqual(sampleBytes);
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('warns and continues unchecked when COS store fails with non-quota error', async () => {
    const warnSpy = spyOn(console, 'warn');
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            throw makeDomError('InvalidStateError', 'Too many origins');
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      ['https://a.example'],
    );
    expect(result).toEqual(sampleBytes);
    expect(warnSpy).toHaveBeenCalled();
  });

  it('rethrows TypeError and SyntaxError from getFileHandle', async () => {
    const lookupManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.rejectWith(new TypeError('Invalid hash value')),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(lookupManager);
    const fetchSpy = jasmine.createSpy('fetch');
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    await expectAsync(
      fetchBytesWithCrossOriginStorage(
        'https://example.com/model.task',
        'not-a-hash',
        '*',
      ),
    ).toBeRejectedWithError(TypeError, /Invalid hash value/);
    expect(fetchSpy).not.toHaveBeenCalled();

    restoreNavigator();
    const writeManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            throw makeDomError('SyntaxError', 'Invalid origin');
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(writeManager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    await expectAsync(
      fetchBytesWithCrossOriginStorage(
        'https://example.com/model.task',
        sampleHash,
        ['not-an-origin'],
      ),
    ).toBeRejectedWithError(/Invalid origin/);
  });

  it('aborts writable when writable.write rejects', async () => {
    const warnSpy = spyOn(console, 'warn');
    let capture: FakeWritableCapture | undefined;
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            capture = createFakeWritable(
              undefined,
              () => {
                throw makeDomError('AbortError', 'Write failed');
              },
              () => {
                throw new Error('Secondary abort error');
              },
            );
            return {
              getFile: async () => makeBlobFromBytes(sampleBytes),
              createWritable: async () => capture!.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    }) as unknown as typeof fetch;

    const result = await fetchBytesWithCrossOriginStorage(
      'https://example.com/model.task',
      sampleHash,
      '*',
    );
    expect(result).toEqual(sampleBytes);
    expect(capture?.aborted).toBeTrue();
    expect(capture?.closed).toBeFalse();
    expect(warnSpy).toHaveBeenCalled();
  });

  it('falls back to downloaded bytes when handle lacks createWritable or write throws TypeError', async () => {
    const warnSpy = spyOn(console, 'warn');
    const readOnlyHandleManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            return {} as unknown as CrossOriginStorageFileHandle;
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(readOnlyHandleManager);
    globalThis.fetch = jasmine.createSpy('fetch').and.callFake(async () => ({
      ok: true,
      status: 200,
      arrayBuffer: async () => sampleBytes.buffer.slice(0),
    })) as unknown as typeof fetch;

    expect(
      await fetchBytesWithCrossOriginStorage(
        'https://example.com/model.task',
        sampleHash,
        '*',
      ),
    ).toEqual(sampleBytes);

    restoreNavigator();
    const writeTypeErrorManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(undefined, () => {
              throw new TypeError('Unsupported write payload');
            });
            return {
              getFile: async () => makeBlobFromBytes(sampleBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(writeTypeErrorManager);

    expect(
      await fetchBytesWithCrossOriginStorage(
        'https://example.com/model.task',
        sampleHash,
        '*',
      ),
    ).toEqual(sampleBytes);
    expect(warnSpy).toHaveBeenCalled();
  });
});

describe('fetchStreamWithCrossOriginStorage', () => {
  const chunk1 = new Uint8Array([1, 2, 3]);
  const chunk2 = new Uint8Array([4, 5, 6]);
  const fullBytes = new Uint8Array([1, 2, 3, 4, 5, 6]);
  const fullHash = VALID_SHA256;
  let originalFetch: typeof fetch;
  let restoreNavigator: (() => void) | undefined;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    restoreNavigator?.();
    restoreNavigator = undefined;
  });

  it('streams directly from COS hit with contentLength and no network fetch', async () => {
    const getFileHandleSpy = jasmine
      .createSpy('getFileHandle')
      .and.callFake(async (): Promise<CrossOriginStorageFileHandle> => ({
        getFile: async () => makeBlobFromBytes(fullBytes),
        createWritable: async () => createFakeWritable().writable,
      }));
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle: getFileHandleSpy,
    });
    const fetchSpy = jasmine.createSpy('fetch');
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/llm.task',
      fullHash,
      '*',
    );
    expect(result.contentLength).toEqual(fullBytes.byteLength);
    expect(await readAllChunks(result.reader)).toEqual(fullBytes);
    await result.verifyComplete;
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(getFileHandleSpy).toHaveBeenCalledOnceWith({
      algorithm: 'SHA-256',
      value: fullHash,
    });
  });

  it('tees network stream to COS on miss and resolves verifyComplete on success', async () => {
    let capture: FakeWritableCapture | undefined;
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            capture = createFakeWritable();
            return {
              getFile: async () => makeBlobFromBytes(fullBytes),
              createWritable: async () => capture!.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers({'content-length': String(fullBytes.byteLength)}),
      body: makeChunkedStream([chunk1, chunk2]),
    }) as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/llm.task',
      fullHash,
      'same-site',
    );
    expect(result.contentLength).toEqual(fullBytes.byteLength);
    const [consumed] = await Promise.all([
      readAllChunks(result.reader),
      result.verifyComplete,
    ]);
    expect(consumed).toEqual(fullBytes);
    expect(capture?.closed).toBeTrue();
    expect(capture?.chunks).toEqual([chunk1, chunk2]);
  });

  it('drains write branch to completion even if consumer cancels early', async () => {
    let capture: FakeWritableCapture | undefined;
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            capture = createFakeWritable();
            return {
              getFile: async () => makeBlobFromBytes(fullBytes),
              createWritable: async () => capture!.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: makeChunkedStream([chunk1, chunk2]),
    }) as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/llm.litertlm',
      fullHash,
      '*',
    );
    const first = await result.reader.read();
    expect(first.value).toEqual(chunk1);
    await result.reader.cancel();
    await result.verifyComplete;
    expect(capture?.closed).toBeTrue();
    expect(capture?.chunks).toEqual([chunk1, chunk2]);
  });

  it('rejects verifyComplete on DataError (hash mismatch)', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(() => {
              throw makeDomError('DataError');
            });
            return {
              getFile: async () => makeBlobFromBytes(fullBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: makeChunkedStream([chunk1, chunk2]),
    }) as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/bad.task',
      fullHash,
      '*',
    );
    await readAllChunks(result.reader);
    await expectAsync(result.verifyComplete).toBeRejectedWithError(
      new RegExp(`https://example\\.com/bad\\.task.*${fullHash}`),
    );
  });

  it('resolves verifyComplete unstored on QuotaExceededError', async () => {
    const warnSpy = spyOn(console, 'warn');
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(() => {
              throw makeDomError('QuotaExceededError');
            });
            return {
              getFile: async () => makeBlobFromBytes(fullBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: makeChunkedStream([chunk1, chunk2]),
    }) as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/big.task',
      fullHash,
      '*',
    );
    const [consumed] = await Promise.all([
      readAllChunks(result.reader),
      result.verifyComplete,
    ]);
    expect(consumed).toEqual(fullBytes);
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('warns and continues unchecked when writable cannot start', async () => {
    const warnSpy = spyOn(console, 'warn');
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            throw makeDomError('InvalidStateError', 'Too many origins');
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: makeChunkedStream([chunk1, chunk2]),
    }) as unknown as typeof fetch;

    const result = await fetchStreamWithCrossOriginStorage(
      'https://example.com/model.task',
      fullHash,
      ['https://a.example'],
    );
    expect(warnSpy).toHaveBeenCalled();
    expect(await readAllChunks(result.reader)).toEqual(fullBytes);
    await expectAsync(result.verifyComplete).toBeResolved();
  });

  it('rethrows TypeError and SyntaxError from getFileHandle and cancels body', async () => {
    const lookupManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.rejectWith(new TypeError('Invalid hash value')),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(lookupManager);
    const fetchSpy = jasmine.createSpy('fetch');
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    await expectAsync(
      fetchStreamWithCrossOriginStorage(
        'https://example.com/model.task',
        'not-a-hash',
        '*',
      ),
    ).toBeRejectedWithError(TypeError, /Invalid hash value/);
    expect(fetchSpy).not.toHaveBeenCalled();

    restoreNavigator();
    let canceled = false;
    const cancelableStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.enqueue(chunk1);
      },
      cancel() {
        canceled = true;
      },
    });
    const writeManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            throw makeDomError('SyntaxError', 'Invalid origin');
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(writeManager);
    globalThis.fetch = jasmine.createSpy('fetch').and.resolveTo({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: cancelableStream,
    }) as unknown as typeof fetch;

    await expectAsync(
      fetchStreamWithCrossOriginStorage(
        'https://example.com/model.task',
        fullHash,
        ['not-an-origin'],
      ),
    ).toBeRejectedWithError(/Invalid origin/);
    expect(canceled).toBeTrue();
  });

  it('falls back to network stream when handle lacks createWritable or createWritable throws TypeError', async () => {
    const warnSpy = spyOn(console, 'warn');
    const readOnlyHandleManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            return {} as unknown as CrossOriginStorageFileHandle;
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(readOnlyHandleManager);
    globalThis.fetch = jasmine.createSpy('fetch').and.callFake(async () => ({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: makeChunkedStream([chunk1, chunk2]),
    })) as unknown as typeof fetch;

    const firstResult = await fetchStreamWithCrossOriginStorage(
      'https://example.com/model.task',
      fullHash,
      '*',
    );
    expect(await readAllChunks(firstResult.reader)).toEqual(fullBytes);
    await expectAsync(firstResult.verifyComplete).toBeResolved();

    restoreNavigator();
    const createWritableTypeErrorManager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            return {
              getFile: async () => makeBlobFromBytes(fullBytes),
              createWritable: async () => {
                throw new TypeError('Writable stream unsupported');
              },
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(
      createWritableTypeErrorManager,
    );

    const secondResult = await fetchStreamWithCrossOriginStorage(
      'https://example.com/model.task',
      fullHash,
      '*',
    );
    expect(warnSpy).toHaveBeenCalled();
    expect(await readAllChunks(secondResult.reader)).toEqual(fullBytes);
    await expectAsync(secondResult.verifyComplete).toBeResolved();
  });
});

describe('createMediaPipeLib Wasm Cross-Origin Storage hook', () => {
  // Minimal valid empty WebAssembly module: "\0asm\x01\0\0\0"
  const minimalWasmBytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ]);
  const minimalWasmHash = VALID_SHA256;
  let originalSelfDescriptor: PropertyDescriptor | undefined;
  let originalFetch: typeof fetch;
  let restoreNavigator: (() => void) | undefined;

  class FakeLib {
    constructor(readonly wasmModule: WasmModule) {}
  }

  beforeEach(() => {
    originalSelfDescriptor = Object.getOwnPropertyDescriptor(
      globalThis,
      'self',
    );
    originalFetch = globalThis.fetch;
    Object.defineProperty(globalThis, 'self', {
      value: {},
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    if (originalSelfDescriptor) {
      Object.defineProperty(globalThis, 'self', originalSelfDescriptor);
    } else {
      Reflect.deleteProperty(globalThis, 'self');
    }
    globalThis.fetch = originalFetch;
    restoreNavigator?.();
    restoreNavigator = undefined;
  });

  it('skips silently when COS is unavailable and warns when COS is available without wasmHash', async () => {
    const warnSpy = spyOn(console, 'warn');
    restoreNavigator = mockNavigatorCrossOriginStorage(undefined);
    let receivedLocator: FileLocator | undefined;
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = async (locator?: FileLocator) => {
      receivedLocator = locator;
      return {} as WasmModule;
    };

    await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
    });
    expect(warnSpy).not.toHaveBeenCalled();
    expect(receivedLocator?.instantiateWasm).toBeUndefined();
    expect(selfObj['ModuleFactory']).toBeUndefined();

    restoreNavigator();
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle:
        jasmine.createSpy<CrossOriginStorageManager['getFileHandle']>(
          'getFileHandle',
        ),
    });
    selfObj['ModuleFactory'] = async (locator?: FileLocator) => {
      receivedLocator = locator;
      return {} as WasmModule;
    };

    await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
    });
    expect(warnSpy).toHaveBeenCalled();
    expect(receivedLocator?.instantiateWasm).toBeUndefined();
    expect(selfObj['ModuleFactory']).toBeUndefined();
  });

  it('leaves fileLocator untouched when crossOriginStorage is omitted', async () => {
    const warnSpy = spyOn(console, 'warn');
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle:
        jasmine.createSpy<CrossOriginStorageManager['getFileHandle']>(
          'getFileHandle',
        ),
    });
    const inputLocator: FileLocator = {
      locateFile: () => 'https://example.com/vision.wasm',
    };
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    let receivedLocator: FileLocator | undefined;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        receivedLocator = locator;
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );

    await createMediaPipeLib(FakeLib, null, null, null, inputLocator);

    expect(receivedLocator).toBe(inputLocator);
    expect(receivedLocator?.instantiateWasm).toBeUndefined();
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('leaves fileLocator untouched when crossOriginStorage is false', async () => {
    const warnSpy = spyOn(console, 'warn');
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle:
        jasmine.createSpy<CrossOriginStorageManager['getFileHandle']>(
          'getFileHandle',
        ),
    });
    const inputLocator: FileLocator = {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: false,
    };
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    let receivedLocator: FileLocator | undefined;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        receivedLocator = locator;
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );

    await createMediaPipeLib(FakeLib, null, null, null, inputLocator);

    expect(receivedLocator).toBe(inputLocator);
    expect(receivedLocator?.instantiateWasm).toBeUndefined();
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('preserves caller-supplied instantiateWasm and merges it into self.Module', async () => {
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle:
        jasmine.createSpy<CrossOriginStorageManager['getFileHandle']>(
          'getFileHandle',
        ),
    });
    const callerInstantiateWasm = jasmine
      .createSpy<InstantiateWasmCallback>('instantiateWasm')
      .and.returnValue({});
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    let receivedLocator: FileLocator | undefined;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        receivedLocator = locator;
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );
    selfObj['Module'] = {};

    await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
      instantiateWasm: callerInstantiateWasm,
    });
    expect(receivedLocator?.instantiateWasm).toBe(callerInstantiateWasm);
  });

  it('downloads, stores into COS, and instantiates Wasm on COS miss', async () => {
    let capture: FakeWritableCapture | undefined;
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            capture = createFakeWritable();
            return {
              getFile: async () => makeBlobFromBytes(minimalWasmBytes),
              createWritable: async () => capture!.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const fetchSpy = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.resolveTo(new Response(new Uint8Array(minimalWasmBytes)));
    globalThis.fetch = fetchSpy;

    let instantiatedInstance: WebAssembly.Instance | undefined;
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        await new Promise<void>((resolve) => {
          locator!.instantiateWasm!({}, (inst) => {
            instantiatedInstance = inst;
            resolve();
          });
        });
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );

    const lib = await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
    });
    expect(lib).toBeInstanceOf(FakeLib);
    expect(fetchSpy).toHaveBeenCalledOnceWith('https://example.com/vision.wasm');
    expect(capture?.closed).toBeTrue();
    expect(capture?.chunks).toEqual([minimalWasmBytes]);
    expect(instantiatedInstance).toBeInstanceOf(WebAssembly.Instance);
  });

  it('cancels pending instantiation and cleans up globals on early rejection or sync throw', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.callFake(async () => ({
          getFile: async () => makeBlobFromBytes(minimalWasmBytes),
          createWritable: async () => createFakeWritable().writable,
        })),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);

    let resolveInstantiate: ((inst: WebAssembly.Instance) => void) | undefined;
    const instantiateSpy = spyOn(WebAssembly, 'instantiate').and.callFake((() =>
      new Promise<WebAssembly.Instance>((resolve) => {
        resolveInstantiate = resolve;
      })) as unknown as typeof WebAssembly.instantiate);

    const receiveInstanceSpy =
      jasmine.createSpy<Parameters<InstantiateWasmCallback>[1]>(
        'receiveInstance',
      );
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = Object.assign(
      (locator?: FileLocator) => {
        locator!.instantiateWasm!({}, receiveInstanceSpy);
        return Promise.reject(new Error('Asset load failed'));
      },
      {wasmHash: minimalWasmHash},
    );
    selfObj['Module'] = {};

    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => 'https://example.com/vision.wasm',
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError('Asset load failed');
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();

    resolveInstantiate?.({} as WebAssembly.Instance);
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
    expect(receiveInstanceSpy).not.toHaveBeenCalled();

    // Verify synchronous throw from ModuleFactory after instantiateWasm starts
    // cleans up globals without an unhandled rejection.
    selfObj['ModuleFactory'] = Object.assign(
      (locator?: FileLocator) => {
        locator!.instantiateWasm!({}, receiveInstanceSpy);
        throw new Error('Sync ModuleFactory error');
      },
      {wasmHash: minimalWasmHash},
    );
    selfObj['Module'] = {};
    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => 'https://example.com/vision.wasm',
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError('Sync ModuleFactory error');
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();

    // Verify WebAssembly.instantiate failure rejects via cosHook.failure even
    // when ModuleFactory wraps instantiateWasm in a never-rejecting Promise.
    instantiateSpy.and.rejectWith(new WebAssembly.LinkError('bad import'));
    selfObj['ModuleFactory'] = Object.assign(
      (locator?: FileLocator) =>
        new Promise<WasmModule>((resolve) => {
          locator!.instantiateWasm!({}, () => {
            resolve({} as WasmModule);
          });
        }),
      {wasmHash: minimalWasmHash},
    );
    selfObj['Module'] = {};
    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => 'https://example.com/vision.wasm',
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError(WebAssembly.LinkError, /bad import/);
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();

    // Verify locateFile failure also cleans up self.ModuleFactory / self.Module.
    selfObj['ModuleFactory'] = Object.assign(async () => ({}) as WasmModule, {
      wasmHash: minimalWasmHash,
    });
    selfObj['Module'] = {};
    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => {
          throw new Error('locateFile boom');
        },
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError('locateFile boom');
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();
  });

  const locateFileCases = [
    {
      name: '.js loader with query and hash',
      wasmLoaderScriptUrl: 'https://cdn.example/dir/vision.js?v=1#frag',
      expectedLocateArg: 'vision.wasm',
      expectedUrl: 'https://cdn.example/vision.wasm',
    },
    {
      name: '.mjs loader with query',
      wasmLoaderScriptUrl: 'https://cdn.example/dir/vision.mjs?v=2',
      expectedLocateArg: 'vision.wasm',
      expectedUrl: 'https://cdn.example/vision.wasm',
    },
    {
      name: 'non-.js loader falling back to module.wasm',
      wasmLoaderScriptUrl: 'https://cdn.example/dir/loader.bin',
      expectedLocateArg: 'module.wasm',
      expectedUrl: 'https://cdn.example/module.wasm',
    },
  ];

  for (const tc of locateFileCases) {
    it(`derives Wasm filename via locateFile for ${tc.name}`, async () => {
      const manager: CrossOriginStorageManager = {
        getFileHandle: jasmine
          .createSpy<CrossOriginStorageManager['getFileHandle']>(
            'getFileHandle',
          )
          .and.rejectWith(makeDomError('NotFoundError')),
      };
      restoreNavigator = mockNavigatorCrossOriginStorage(manager);
      const fetchSpy = jasmine
        .createSpy<typeof fetch>('fetch')
        .and.callFake(async () => new Response(new Uint8Array(minimalWasmBytes)));
      globalThis.fetch = fetchSpy;
      const locateSpy = jasmine
        .createSpy<FileLocator['locateFile']>('locateFile')
        .and.callFake((file: string) => `https://cdn.example/${file}`);

      const hook = await createCrossOriginStorageWasmInstantiator({
        scope: '*',
        wasmHash: minimalWasmHash,
        wasmLoaderScriptUrl: tc.wasmLoaderScriptUrl,
        locateFile: locateSpy,
      });

      expect(hook).toBeDefined();
      expect(locateSpy).toHaveBeenCalledOnceWith(tc.expectedLocateArg);
      expect(fetchSpy).toHaveBeenCalledOnceWith(tc.expectedUrl);
    });
  }

  it('derives Wasm URL directly from .mjs loader URL when locateFile is omitted', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.rejectWith(makeDomError('NotFoundError')),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const fetchSpy = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.callFake(async () => new Response(new Uint8Array(minimalWasmBytes)));
    globalThis.fetch = fetchSpy;

    const hook = await createCrossOriginStorageWasmInstantiator({
      scope: '*',
      wasmHash: minimalWasmHash,
      wasmLoaderScriptUrl: 'https://cdn.example/dir/text.mjs?v=3',
    });

    expect(hook).toBeDefined();
    expect(fetchSpy).toHaveBeenCalledOnceWith(
      'https://cdn.example/dir/text.wasm?v=3',
    );
  });

  const omittedLocateFileFallbackCases = [
    {
      name: 'non-.js loader path falls back to module.wasm in same directory',
      wasmLoaderScriptUrl: 'https://cdn.example/dir/loader.bin?v=3',
      expectedUrl: 'https://cdn.example/dir/module.wasm?v=3',
    },
    {
      name: 'query parameter ending in .js is preserved unmodified',
      wasmLoaderScriptUrl: 'https://cdn.example/loader?entry=foo.js',
      expectedUrl: 'https://cdn.example/module.wasm?entry=foo.js',
    },
  ];

  for (const tc of omittedLocateFileFallbackCases) {
    it(`derives fallback Wasm URL without locateFile when ${tc.name}`, async () => {
      const manager: CrossOriginStorageManager = {
        getFileHandle: jasmine
          .createSpy<CrossOriginStorageManager['getFileHandle']>(
            'getFileHandle',
          )
          .and.rejectWith(makeDomError('NotFoundError')),
      };
      restoreNavigator = mockNavigatorCrossOriginStorage(manager);
      const fetchSpy = jasmine
        .createSpy<typeof fetch>('fetch')
        .and.callFake(
          async () => new Response(new Uint8Array(minimalWasmBytes)),
        );
      globalThis.fetch = fetchSpy;

      const hook = await createCrossOriginStorageWasmInstantiator({
        scope: '*',
        wasmHash: minimalWasmHash,
        wasmLoaderScriptUrl: tc.wasmLoaderScriptUrl,
      });

      expect(hook).toBeDefined();
      expect(fetchSpy).toHaveBeenCalledOnceWith(tc.expectedUrl);
    });
  }

  it('preserves this binding and prototype locateFile on class-instance fileLocator', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.rejectWith(makeDomError('NotFoundError')),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const fetchSpy = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.callFake(async () => new Response(new Uint8Array(minimalWasmBytes)));
    globalThis.fetch = fetchSpy;

    class CustomLocator implements FileLocator {
      readonly crossOriginStorage = '*' as const;
      constructor(private readonly prefix: string) {}
      locateFile(filename: string): string {
        return `${this.prefix}/${filename}`;
      }
    }

    let locatedFromModule: string | undefined;
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        locatedFromModule = locator?.locateFile('asset.data');
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );

    await createMediaPipeLib(
      FakeLib,
      null,
      null,
      null,
      new CustomLocator('https://cdn.example/custom'),
    );

    expect(fetchSpy).toHaveBeenCalledOnceWith(
      'https://cdn.example/custom/module.wasm',
    );
    expect(locatedFromModule).toEqual('https://cdn.example/custom/asset.data');
  });

  it('skips COS and preserves pre-seeded self.Module.instantiateWasm', async () => {
    const getFileHandleSpy =
      jasmine.createSpy<CrossOriginStorageManager['getFileHandle']>(
        'getFileHandle',
      );
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle: getFileHandleSpy,
    });
    const preSeededInstantiateWasm = jasmine
      .createSpy<InstantiateWasmCallback>('preSeededInstantiateWasm')
      .and.returnValue({});
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    let receivedLocator: FileLocator | undefined;
    selfObj['ModuleFactory'] = Object.assign(
      async (locator?: FileLocator) => {
        receivedLocator = locator;
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );
    selfObj['Module'] = {instantiateWasm: preSeededInstantiateWasm};

    await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
    });

    expect(getFileHandleSpy).not.toHaveBeenCalled();
    expect(receivedLocator?.instantiateWasm).toBe(preSeededInstantiateWasm);
  });

  it('keeps self.Module alive until ModuleFactory settles and does not clobber concurrent globals', async () => {
    restoreNavigator = mockNavigatorCrossOriginStorage(undefined);
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    const firstModuleSeed = {};
    const secondModuleFactory = async () => ({}) as WasmModule;
    const secondModuleSeed = {};
    let moduleDuringFactory: unknown;
    let resolveFactoryStarted: (() => void) | undefined;
    const factoryStarted = new Promise<void>((resolve) => {
      resolveFactoryStarted = resolve;
    });
    let resolveFirstFactory: ((mod: WasmModule) => void) | undefined;
    selfObj['ModuleFactory'] = () => {
      moduleDuringFactory = selfObj['Module'];
      resolveFactoryStarted?.();
      return new Promise<WasmModule>((resolve) => {
        resolveFirstFactory = resolve;
      });
    };
    selfObj['Module'] = firstModuleSeed;

    const firstCall = createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
    });
    await factoryStarted;
    expect(moduleDuringFactory).toBe(firstModuleSeed);
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBe(firstModuleSeed);

    // Simulate a second concurrent call populating globals before the first
    // call resolves.
    selfObj['ModuleFactory'] = secondModuleFactory;
    selfObj['Module'] = secondModuleSeed;
    resolveFirstFactory?.({} as WasmModule);
    await firstCall;

    expect(selfObj['ModuleFactory']).toBe(secondModuleFactory);
    expect(selfObj['Module']).toBe(secondModuleSeed);
  });

  it('installs instantiateWasm hook on COS hit and merges into self.Module', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.callFake(async () => ({
          getFile: async () => makeBlobFromBytes(minimalWasmBytes),
          createWritable: async () => createFakeWritable().writable,
        })),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const fetchSpy = jasmine.createSpy<typeof fetch>('fetch');
    globalThis.fetch = fetchSpy;

    let instantiatedInstance: WebAssembly.Instance | undefined;
    let instantiatedModule: WebAssembly.Module | undefined;
    const moduleFactory = Object.assign(
      async (locator?: FileLocator) => {
        expect(locator?.instantiateWasm).toBeDefined();
        await new Promise<void>((resolve) => {
          locator!.instantiateWasm!({}, (inst, mod) => {
            instantiatedInstance = inst;
            instantiatedModule = mod;
            resolve();
          });
        });
        return {} as WasmModule;
      },
      {wasmHash: minimalWasmHash},
    );

    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = moduleFactory;
    // Simulate assetLoaderScript populating self.Module.
    selfObj['Module'] = {};

    const lib = await createMediaPipeLib(FakeLib, null, null, null, {
      locateFile: () => 'https://example.com/vision.wasm',
      crossOriginStorage: '*',
    });
    expect(lib).toBeInstanceOf(FakeLib);
    expect(instantiatedInstance).toBeInstanceOf(WebAssembly.Instance);
    expect(instantiatedModule).toBeInstanceOf(WebAssembly.Module);
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();
  });

  it('rejects before calling ModuleFactory when Wasm hash check or compile fails', async () => {
    const manager: CrossOriginStorageManager = {
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.callFake(
          async (
            _hash: CrossOriginStorageHash,
            opts?: CrossOriginStorageGetFileHandleOptions,
          ) => {
            if (!opts?.create) {
              throw makeDomError('NotFoundError');
            }
            const capture = createFakeWritable(() => {
              throw makeDomError('DataError');
            });
            return {
              getFile: async () => makeBlobFromBytes(minimalWasmBytes),
              createWritable: async () => capture.writable,
            };
          },
        ),
    };
    restoreNavigator = mockNavigatorCrossOriginStorage(manager);
    const wrongBytes = new Uint8Array([1, 2, 3, 4]);
    globalThis.fetch = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.resolveTo(new Response(new Uint8Array(wrongBytes)));

    const moduleFactorySpy =
      jasmine.createSpy<(locator?: FileLocator) => Promise<WasmModule>>(
        'ModuleFactory',
      );
    const selfObj = (globalThis as unknown as {self: Record<string, unknown>})
      .self;
    selfObj['ModuleFactory'] = Object.assign(moduleFactorySpy, {
      wasmHash: minimalWasmHash,
    });
    selfObj['Module'] = {};

    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => 'https://example.com/mismatched.wasm',
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError(
      new RegExp(`https://example\\.com/mismatched\\.wasm.*${minimalWasmHash}`),
    );
    expect(moduleFactorySpy).not.toHaveBeenCalled();
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();

    // Verify invalid Wasm bytes fail WebAssembly.compile before ModuleFactory.
    restoreNavigator();
    restoreNavigator = mockNavigatorCrossOriginStorage({
      getFileHandle: jasmine
        .createSpy<CrossOriginStorageManager['getFileHandle']>('getFileHandle')
        .and.callFake(async () => ({
          getFile: async () => makeBlobFromBytes(wrongBytes),
          createWritable: async () => createFakeWritable().writable,
        })),
    });
    selfObj['ModuleFactory'] = Object.assign(moduleFactorySpy, {
      wasmHash: minimalWasmHash,
    });
    selfObj['Module'] = {};

    await expectAsync(
      createMediaPipeLib(FakeLib, null, null, null, {
        locateFile: () => 'https://example.com/corrupt.wasm',
        crossOriginStorage: '*',
      }),
    ).toBeRejectedWithError(WebAssembly.CompileError);
    expect(moduleFactorySpy).not.toHaveBeenCalled();
    expect(selfObj['ModuleFactory']).toBeUndefined();
    expect(selfObj['Module']).toBeUndefined();
  });
});
