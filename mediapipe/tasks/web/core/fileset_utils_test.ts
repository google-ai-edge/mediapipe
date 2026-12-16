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

// Placeholder for internal dependency on trusted resource URL builder

import {
  isWasmFileset,
  resolveOptionalFileset,
  unpackOptionalFileset,
} from './fileset_utils';
import {WasmFileset} from './wasm_fileset';

describe('fileset_utils', () => {
  const explicitFileset: WasmFileset = {
    wasmLoaderPath: `/custom/vision_wasm_internal.js`,
    wasmBinaryPath: `/custom/vision_wasm_internal.wasm`,
  };
  const defaultFileset: WasmFileset = {
    wasmLoaderPath: `/default/vision_wasm_internal.js`,
    wasmBinaryPath: `/default/vision_wasm_internal.wasm`,
  };

  it('identifies WasmFileset objects', () => {
    expect(isWasmFileset(explicitFileset)).toBeTrue();
    expect(isWasmFileset({baseOptions: {}})).toBeFalse();
    expect(isWasmFileset(`model.tflite`)).toBeFalse();
    expect(isWasmFileset(new Uint8Array([1, 2, 3]))).toBeFalse();
    expect(isWasmFileset(null)).toBeFalse();
    expect(isWasmFileset(undefined)).toBeFalse();
  });

  it('uses explicit WasmFileset without calling default resolver when two args are passed', async () => {
    const getDefault = jasmine
      .createSpy<() => Promise<WasmFileset>>('getDefault')
      .and.resolveTo(defaultFileset);
    const options = {baseOptions: {delegate: 'GPU' as const}};

    const result = await resolveOptionalFileset(
      explicitFileset,
      options,
      getDefault,
    );

    expect(getDefault).not.toHaveBeenCalled();
    expect(result).toEqual({fileset: explicitFileset, value: options});
  });

  it('resolves default WasmFileset when fileset argument is omitted', async () => {
    const getDefault = jasmine
      .createSpy<() => Promise<WasmFileset>>('getDefault')
      .and.resolveTo(defaultFileset);
    const options = {baseOptions: {delegate: 'CPU' as const}};

    const result = await resolveOptionalFileset(options, undefined, getDefault);

    expect(getDefault).toHaveBeenCalledTimes(1);
    expect(result).toEqual({fileset: defaultFileset, value: options});
  });

  it('preserves partial WasmFileset stubs when two arguments are passed', () => {
    const partialStub: WasmFileset = {} as WasmFileset;
    const options = {baseOptions: {}};

    const unpacked = unpackOptionalFileset(partialStub, options);

    expect(unpacked).toEqual({fileset: partialStub, value: options});
  });

  it('throws when WasmFileset is passed without the required second argument', () => {
    expect(() => unpackOptionalFileset(explicitFileset, undefined)).toThrowError(
      /Missing required argument after WasmFileset/,
    );
  });
});
