// Copyright 2023 The MediaPipe Authors.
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

#include "mediapipe/tasks/cc/vision/face_geometry/libs/mesh_3d_utils.h"

#include <cstdint>
#include <cstdlib>

#include "absl/status/status.h"    // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/tasks/cc/vision/face_geometry/proto/mesh_3d.pb.h"

namespace mediapipe::tasks::vision::face_geometry {
namespace {

bool HasVertexComponentVertexPT(VertexComponent vertex_component) {
  switch (vertex_component) {
    case VertexComponent::POSITION:
    case VertexComponent::TEX_COORD:
      return true;

    default:
      return false;
  }
}

uint32_t GetVertexComponentSizeVertexPT(VertexComponent vertex_component) {
  switch (vertex_component) {
    case VertexComponent::POSITION:
      return 3;
    case VertexComponent::TEX_COORD:
      return 2;
  }
  return 0;
}

uint32_t GetVertexComponentOffsetVertexPT(VertexComponent vertex_component) {
  switch (vertex_component) {
    case VertexComponent::POSITION:
      return 0;
    case VertexComponent::TEX_COORD:
      return GetVertexComponentSizeVertexPT(VertexComponent::POSITION);
  }
  return 0;
}

}  // namespace

std::size_t GetVertexSize(proto::Mesh3d::VertexType vertex_type) {
  switch (vertex_type) {
    case proto::Mesh3d::VERTEX_PT:
      return GetVertexComponentSizeVertexPT(VertexComponent::POSITION) +
             GetVertexComponentSizeVertexPT(VertexComponent::TEX_COORD);
  }
  return 0;
}

std::size_t GetPrimitiveSize(proto::Mesh3d::PrimitiveType primitive_type) {
  switch (primitive_type) {
    case proto::Mesh3d::TRIANGLE:
      return 3;
  }
  return 0;
}

bool HasVertexComponent(proto::Mesh3d::VertexType vertex_type,
                        VertexComponent vertex_component) {
  switch (vertex_type) {
    case proto::Mesh3d::VERTEX_PT:
      return HasVertexComponentVertexPT(vertex_component);
  }
  return false;
}

absl::StatusOr<uint32_t> GetVertexComponentOffset(
    proto::Mesh3d::VertexType vertex_type, VertexComponent vertex_component) {
  RET_CHECK(HasVertexComponentVertexPT(vertex_component))
      << "A given vertex type doesn't have the requested component!";

  switch (vertex_type) {
    case proto::Mesh3d::VERTEX_PT:
      return GetVertexComponentOffsetVertexPT(vertex_component);
  }
  return absl::InvalidArgumentError("Unsupported vertex type");
}

absl::StatusOr<uint32_t> GetVertexComponentSize(
    proto::Mesh3d::VertexType vertex_type, VertexComponent vertex_component) {
  RET_CHECK(HasVertexComponentVertexPT(vertex_component))
      << "A given vertex type doesn't have the requested component!";

  switch (vertex_type) {
    case proto::Mesh3d::VERTEX_PT:
      return GetVertexComponentSizeVertexPT(vertex_component);
  }
  return absl::InvalidArgumentError("Unsupported vertex type");
}

}  // namespace mediapipe::tasks::vision::face_geometry
