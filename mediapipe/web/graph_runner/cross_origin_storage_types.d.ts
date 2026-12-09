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

/**
 * Who may reuse a file that MediaPipe stores in Cross-Origin Storage.
 *
 * - `'same-site'`: Origins that are same-site with the page.
 * - `'*'`: Every origin (cross-site sharing requires the hash to be on the
 *   browser's Public Hash List and prior user interaction).
 * - `readonly string[]`: Specific HTTPS origins (or loopback HTTP origins) and
 *   their sites, plus same-site origins. The page response must carry a
 *   matching `Cross-Origin-Storage-Allow-Origin` header.
 *
 * Experimental: Cross-Origin Storage is an evolving browser API.
 */
export type CrossOriginStorageScope = 'same-site' | '*' | readonly string[];

/**
 * Hash descriptor passed to `navigator.crossOriginStorage.getFileHandle`.
 */
export declare interface CrossOriginStorageHash {
  algorithm: 'SHA-256';
  value: string;
}

/**
 * Options passed to `navigator.crossOriginStorage.getFileHandle`.
 */
export declare interface CrossOriginStorageGetFileHandleOptions {
  create?: boolean;
  origins?: '*' | readonly string[];
}

/**
 * Writable stream returned by `CrossOriginStorageFileHandle.createWritable`.
 */
export declare interface CrossOriginStorageWritable
  extends WritableStream<Uint8Array> {
  write(data: ArrayBuffer | ArrayBufferView | Blob): Promise<void>;
  close(): Promise<void>;
}

/**
 * File handle returned by `navigator.crossOriginStorage.getFileHandle`.
 */
export declare interface CrossOriginStorageFileHandle {
  getFile(): Promise<Blob>;
  createWritable(): Promise<CrossOriginStorageWritable>;
}

/**
 * Experimental browser Cross-Origin Storage manager exposed on `navigator`.
 */
export declare interface CrossOriginStorageManager {
  getFileHandle(
    hash: CrossOriginStorageHash,
    options?: CrossOriginStorageGetFileHandleOptions,
  ): Promise<CrossOriginStorageFileHandle>;
}

/**
 * Ambient view of `navigator` exposing the experimental `crossOriginStorage`
 * property without modifying global `Navigator` declarations.
 */
export declare interface NavigatorWithCrossOriginStorage {
  readonly crossOriginStorage?: CrossOriginStorageManager;
}

/**
 * Ambient input shape for model Cross-Origin Storage option validation so
 * Closure Compiler preserves public option property names.
 */
export declare interface ModelCrossOriginStorageOptionInputs {
  readonly modelAssetPath?: unknown;
  readonly modelAssetBuffer?: unknown;
  readonly modelAssetSha256?: string | undefined;
  readonly crossOriginStorage?: CrossOriginStorageScope | false | undefined;
}
