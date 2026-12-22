/* Copyright 2026 The MediaPipe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "mediapipe/tasks/cc/vision/custom_ops/fused_batch_norm.h"

#include <cmath>
#include <vector>

#include "mediapipe/framework/port/gmock.h"
#include "mediapipe/framework/port/gtest.h"
#include "tflite/c/c_api_types.h"            // from @litert
#include "tflite/kernels/test_util.h"        // from @litert
#include "tflite/schema/schema_generated.h"  // from @litert

namespace mediapipe::tflite_operations {
namespace {

using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::tflite::TensorType_FLOAT32;

class FusedBatchNormOpModel : public tflite::SingleOpModel {
 public:
  FusedBatchNormOpModel(const std::vector<int>& input_shape, int depth) {
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    scale_ = AddInput({TensorType_FLOAT32, {depth}});
    offset_ = AddInput({TensorType_FLOAT32, {depth}});
    mean_ = AddInput({TensorType_FLOAT32, {depth}});
    variance_ = AddInput({TensorType_FLOAT32, {depth}});

    output_ = AddOutput({TensorType_FLOAT32, {}});
    batch_mean_ = AddOutput({TensorType_FLOAT32, {}});
    batch_var_ = AddOutput({TensorType_FLOAT32, {}});
    saved_mean_ = AddOutput({TensorType_FLOAT32, {}});
    saved_var_ = AddOutput({TensorType_FLOAT32, {}});
    reserve_space_ = AddOutput({TensorType_FLOAT32, {}});

    SetCustomOp("FusedBatchNormV3", {}, Register_FusedBatchNorm);
    // Disable default delegates (e.g. XNNPACK) so the CPU kernel executes.
    BuildInterpreter({GetShape(input_), GetShape(scale_), GetShape(offset_),
                      GetShape(mean_), GetShape(variance_)},
                     /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false);
  }

  void SetInputs(const std::vector<float>& x, const std::vector<float>& scale,
                 const std::vector<float>& offset,
                 const std::vector<float>& mean,
                 const std::vector<float>& variance) {
    PopulateTensor(input_, x);
    PopulateTensor(scale_, scale);
    PopulateTensor(offset_, offset);
    PopulateTensor(mean_, mean);
    PopulateTensor(variance_, variance);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }
  std::vector<float> GetSavedMean() {
    return ExtractVector<float>(saved_mean_);
  }
  std::vector<float> GetSavedVar() { return ExtractVector<float>(saved_var_); }

 private:
  int input_;
  int scale_;
  int offset_;
  int mean_;
  int variance_;
  int output_;
  int batch_mean_;
  int batch_var_;
  int saved_mean_;
  int saved_var_;
  int reserve_space_;
};

TEST(FusedBatchNormTest, NormalizesBatchAndUpdatesStats) {
  // Single channel, 4 elements: {1, 3, 5, 7} -> mean = 4.0, var = 5.0.
  FusedBatchNormOpModel model({1, 2, 2, 1}, /*depth=*/1);
  model.SetInputs(/*x=*/{1.0f, 3.0f, 5.0f, 7.0f},
                  /*scale=*/{2.0f},
                  /*offset=*/{1.0f},
                  /*mean=*/{0.0f},
                  /*variance=*/{1.0f});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  EXPECT_THAT(model.GetOutputShape(), ElementsAre(1, 2, 2, 1));
  EXPECT_THAT(model.GetSavedMean(), Pointwise(FloatNear(1e-5f), {4.0f}));
  EXPECT_THAT(model.GetSavedVar(), Pointwise(FloatNear(1e-5f), {5.0f}));

  const float inv_std = 1.0f / std::sqrt(5.0f + 0.001f);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(FloatNear(1e-4f), {
                                      (1.0f - 4.0f) * inv_std * 2.0f + 1.0f,
                                      (3.0f - 4.0f) * inv_std * 2.0f + 1.0f,
                                      (5.0f - 4.0f) * inv_std * 2.0f + 1.0f,
                                      (7.0f - 4.0f) * inv_std * 2.0f + 1.0f,
                                  }));
}

}  // namespace
}  // namespace mediapipe::tflite_operations
