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
