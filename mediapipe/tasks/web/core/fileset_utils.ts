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

import {WasmFileset} from './wasm_fileset';

/** Returns whether `value` looks like a `WasmFileset` object. */
export function isWasmFileset(value: unknown): value is WasmFileset {
  return (
    typeof value === 'object' &&
    value !== null &&
    'wasmLoaderPath' in value &&
    'wasmBinaryPath' in value
  );
}

/**
 * Unpacks an optional leading `WasmFileset` argument paired with a required
 * value argument (such as task options, a model path, or a model buffer).
 */
export function unpackOptionalFileset<T>(
  filesetOrValue: WasmFileset | T,
  maybeValue: T | undefined,
): {readonly fileset?: WasmFileset; readonly value: T} {
  if (maybeValue !== undefined) {
    return {
      // Two arguments supplied: the first is the caller's WasmFileset (or an
      // explicit undefined / partial test stub) and the second is the value.
      fileset: filesetOrValue as WasmFileset | undefined,
      value: maybeValue,
    };
  }
  if (isWasmFileset(filesetOrValue)) {
    throw new Error('Missing required argument after WasmFileset.');
  }
  return {value: filesetOrValue};
}

/**
 * Resolves an optional leading `WasmFileset` argument, falling back to
 * `getDefaultFileset()` when omitted.
 */
export async function resolveOptionalFileset<T>(
  filesetOrValue: WasmFileset | T,
  maybeValue: T | undefined,
  getDefaultFileset: () => Promise<WasmFileset>,
): Promise<{readonly fileset: WasmFileset; readonly value: T}> {
  const {fileset, value} = unpackOptionalFileset(filesetOrValue, maybeValue);
  return {
    fileset: fileset ?? (await getDefaultFileset()),
    value,
  };
}
