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

extension MPMask {
  #if MEDIAPIPE_SINGLE_MODULE
    /// Creates a mask by copying a C `MpImagePtr` (`kMpImageFormatVec32F1` or
    /// `kMpImageFormatGray8`). Kept internal in single-module domain frameworks so
    /// C-interop helpers stay out of `MediaPipeTasksVision`'s exported dylib ABI.
    convenience init(copyingCImage cImage: MpImagePtr) throws {
      try self.init(copyingCImageImpl: cImage)
    }
  #else
    /// Creates a mask by copying a C `MpImagePtr` (`kMpImageFormatVec32F1` or
    /// `kMpImageFormatGray8`).
    package convenience init(copyingCImage cImage: MpImagePtr) throws {
      try self.init(copyingCImageImpl: cImage)
    }
  #endif

  private convenience init(copyingCImageImpl cImage: MpImagePtr) throws {
    let width = Int(MpImageGetWidth(cImage))
    let height = Int(MpImageGetHeight(cImage))
    let format = MpImageGetFormat(cImage)

    switch format {
    case kMpImageFormatVec32F1:
      var floatDataPtr: UnsafePointer<Float>?
      try MpStatus.check(defaultMessage: "Failed to read float32 mask data.") { errorMessage in
        MpImageDataFloat32(cImage, &floatDataPtr, &errorMessage)
      }
      guard let floatDataPtr else {
        throw TasksError.internalError("Failed to read float32 mask data.")
      }
      self.init(float32Data: floatDataPtr, width: width, height: height)

    case kMpImageFormatGray8:
      var uint8DataPtr: UnsafePointer<UInt8>?
      try MpStatus.check(defaultMessage: "Failed to read uint8 mask data.") { errorMessage in
        MpImageDataUint8(cImage, &uint8DataPtr, &errorMessage)
      }
      guard let uint8DataPtr else {
        throw TasksError.internalError("Failed to read uint8 mask data.")
      }
      self.init(uint8Data: uint8DataPtr, width: width, height: height)

    default:
      throw TasksError.internalError(
        "Unsupported C MpImage format (\(format.rawValue)) for MPMask."
      )
    }
  }
}
