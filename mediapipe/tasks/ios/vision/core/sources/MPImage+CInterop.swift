// Copyright 2026 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#if MEDIAPIPE_SINGLE_MODULE
  internal import third_party_mediapipe_tasks_c_core_mp_status
  internal import third_party_mediapipe_tasks_c_vision_core_image
#else
  import MediaPipeTasksCore
  package import third_party_mediapipe_tasks_c_core_mp_status
  package import third_party_mediapipe_tasks_c_vision_core_image
#endif

extension MPImage {
  #if MEDIAPIPE_SINGLE_MODULE
    /// Creates a domain-local C `MpImagePtr` for this `MPImage`, invokes `body`, and guarantees
    /// `MpImageFree` on scope exit. Kept `internal` in single-module domain frameworks so multiple
    /// domains (e.g. Vision and Retrieval) each bridge through their own private C runtime without
    /// symbol or ABI overlap.
    func withCImage<Result>(_ body: (MpImagePtr) throws -> Result) throws -> Result {
      let cImage = try Self.createCImage(from: try rawPixelData())
      defer { MpImageFree(cImage) }
      return try body(cImage)
    }
  #else
    /// Creates a C `MpImagePtr` for this `MPImage`, invokes `body`, and guarantees `MpImageFree`
    /// on scope exit.
    package func withCImage<Result>(_ body: (MpImagePtr) throws -> Result) throws -> Result {
      let cImage = try Self.createCImage(from: try rawPixelData())
      defer { MpImageFree(cImage) }
      return try body(cImage)
    }
  #endif

  private static func createCImage(from rawPixelData: MPImageRawPixelData) throws -> MpImagePtr {
    var cImage: MpImagePtr?
    switch rawPixelData {
    case .rgba(let bytes, let width, let height):
      try bytes.withUnsafeBufferPointer { buffer in
        try MpStatus.check(defaultMessage: "Failed to create C MpImage from RGBA data.") {
          errorMsg in
          MpImageCreateFromUint8Data(
            kMpImageFormatSrgba, Int32(width), Int32(height), buffer.baseAddress,
            Int32(buffer.count), &cImage, &errorMsg)
        }
      }
      guard let validImage = cImage else {
        throw TasksError.internalError("Failed to create C MpImage from RGBA data.")
      }
      return validImage

    case .float32(let floats, let width, let height):
      try floats.withUnsafeBufferPointer { buffer in
        try MpStatus.check(defaultMessage: "Failed to create C MpImage from Float32 data.") {
          errorMsg in
          MpImageCreateFromFloatData(
            kMpImageFormatVec32F1, Int32(width), Int32(height), buffer.baseAddress,
            Int32(buffer.count), &cImage, &errorMsg)
        }
      }
      guard let validImage = cImage else {
        throw TasksError.internalError("Failed to create C MpImage from Float32 data.")
      }
      return validImage
    }
  }
}
