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

import MediaPipeTasksFaceLandmarksConnections
import Testing

struct FaceLandmarksConnectionsSwiftTests {
  private static let faceMeshLandmarkCount = 478

  private func edges(_ connections: [Connection]) -> [[Int]] {
    connections.map { [$0.start, $0.end] }
  }

  @Test func `feature connection counts match face mesh topology`() {
    #expect(FaceLandmarksConnections.lips.count == 40)
    #expect(FaceLandmarksConnections.leftEye.count == 16)
    #expect(FaceLandmarksConnections.leftEyebrow.count == 8)
    #expect(FaceLandmarksConnections.leftIris.count == 4)
    #expect(FaceLandmarksConnections.rightEye.count == 16)
    #expect(FaceLandmarksConnections.rightEyebrow.count == 8)
    #expect(FaceLandmarksConnections.rightIris.count == 4)
    #expect(FaceLandmarksConnections.faceOval.count == 36)
    #expect(FaceLandmarksConnections.tesselation.count == 2556)
  }

  @Test func `iris connections form distinct closed loops`() {
    #expect(
      edges(FaceLandmarksConnections.leftIris)
        == [[474, 475], [475, 476], [476, 477], [477, 474]])
    // The legacy Objective-C `rightIrisConnections` returned the left iris by mistake.
    #expect(
      edges(FaceLandmarksConnections.rightIris)
        == [[469, 470], [470, 471], [471, 472], [472, 469]])
  }

  @Test func `composite connections concatenate feature groups in order`() {
    let features: [[Connection]] = [
      FaceLandmarksConnections.lips, FaceLandmarksConnections.leftEye,
      FaceLandmarksConnections.leftEyebrow, FaceLandmarksConnections.leftIris,
      FaceLandmarksConnections.rightEye, FaceLandmarksConnections.rightEyebrow,
      FaceLandmarksConnections.rightIris, FaceLandmarksConnections.faceOval,
    ]
    #expect(FaceLandmarksConnections.contours == features.flatMap { $0 })
    #expect(
      FaceLandmarksConnections.faceConnections
        == FaceLandmarksConnections.lips + FaceLandmarksConnections.contours
        + FaceLandmarksConnections.tesselation)
    #expect(FaceLandmarksConnections.faceConnections.count == 40 + 132 + 2556)
  }

  @Test func `connection endpoints match legacy header and stay in face mesh range`() {
    #expect(FaceLandmarksConnections.lips.first == Connection(start: 61, end: 146))
    #expect(FaceLandmarksConnections.faceOval.first == Connection(start: 10, end: 338))
    #expect(FaceLandmarksConnections.faceOval.last == Connection(start: 109, end: 10))
    #expect(FaceLandmarksConnections.tesselation.first == Connection(start: 127, end: 34))
    #expect(FaceLandmarksConnections.tesselation.last == Connection(start: 255, end: 339))
    let landmarkRange = 0..<Self.faceMeshLandmarkCount
    #expect(
      FaceLandmarksConnections.faceConnections.allSatisfy {
        landmarkRange.contains($0.start) && landmarkRange.contains($0.end)
      } == true)
  }
}
