// Copyright 2019 The MediaPipe Authors.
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

#include "mediapipe/calculators/tensor/inference_calculator.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"       // from @com_google_absl
#include "absl/status/status.h"        // from @com_google_absl
#include "absl/status/statusor.h"      // from @com_google_absl
#include "absl/strings/match.h"        // from @com_google_absl
#include "absl/strings/str_cat.h"      // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"           // from @com_google_absl
#include "mediapipe/calculators/tensor/inference_calculator.pb.h"
#include "mediapipe/calculators/tensor/inference_calculator_test_base.h"
#include "mediapipe/framework/api3/function_runner.h"
#include "mediapipe/framework/api3/graph.h"
#include "mediapipe/framework/api3/packet.h"
#include "mediapipe/framework/api3/stream.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/deps/file_path.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/benchmark.h"
#include "mediapipe/framework/port/gmock.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status_matchers.h"  // NOLINT
#include "mediapipe/framework/tool/validate_type.h"
#include "tflite/c/common.h"                    // from @litert
#include "tflite/error_reporter.h"              // from @litert
#include "tflite/kernels/builtin_op_kernels.h"  // from @litert
#include "tflite/kernels/register.h"            // from @litert
#include "tflite/model.h"                       // from @litert
#include "tflite/schema/schema_generated.h"     // from @litert
#include "tflite/util.h"                        // from @litert
#if defined(LITERT_DYNAMIC_RUNTIME)
#include "tflite/core/api/op_resolver.h"  // from @litert
#include "tflite/mutable_op_resolver.h"   // from @litert
#endif                                    // defined(LITERT_DYNAMIC_RUNTIME)

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#endif  // defined(__APPLE__)

namespace mediapipe {
namespace {

using ::testing::Each;
using ::testing::FloatEq;

constexpr int kTensorWidth = 8;
constexpr int kTensorHeight = 8;
constexpr int kTensorChannels = 3;

constexpr char kGraphWithModelPathInOption[] = R"(
    input_stream: "tensor_in"
    node {
      calculator: "InferenceCalculator"
      input_stream: "TENSORS:tensor_in"
      output_stream: "TENSORS:tensor_out"
      options {
        [mediapipe.InferenceCalculatorOptions.ext] {
          model_path: "mediapipe/calculators/tensor/testdata/add.bin"
          try_mmap_model: $mmap
          $delegate
        }
      }
    }
  )";
constexpr char kGraphWithModelAsInputSidePacket[] = R"(
    input_stream: "tensor_in"

    node {
      calculator: "ResourceProviderCalculator"
      output_side_packet: "RESOURCE:model_resource"
      node_options {
        [type.googleapis.com/mediapipe.ResourceProviderCalculatorOptions]: {
          resource_id: "mediapipe/calculators/tensor/testdata/add.bin"
        }
      }
    }

    node {
      calculator: "TfLiteModelCalculator"
      input_side_packet: "MODEL_RESOURCE:model_resource"
      output_side_packet: "MODEL:model"
    }

    node {
      calculator: "InferenceCalculator"
      input_stream: "TENSORS:tensor_in"
      output_stream: "TENSORS:tensor_out"
      input_side_packet: "MODEL:model"
      options {
        [mediapipe.InferenceCalculatorOptions.ext] {
          delegate { tflite {} }
        }
      }
    }
  )";

Tensor CreateInputTensor(bool apply_default_tflite_tensor_alignment,
                         float fill_value) {
  // Prepare input tensor.
  Tensor tensor(Tensor::ElementType::kFloat32,
                Tensor::Shape{1, kTensorHeight, kTensorWidth, kTensorChannels},
                /*memory_manager=*/nullptr,
                apply_default_tflite_tensor_alignment
                    ? tflite::kDefaultTensorAlignment
                    : 0);
  {
    auto view = tensor.GetCpuWriteView();
    auto num_elements = tensor.shape().num_elements();
    auto tensor_buffer = view.buffer<float>();
    for (int i = 0; i < num_elements; i++) {
      tensor_buffer[i] = fill_value;
    }
  }

  return tensor;
}

std::vector<Tensor> CreateInputs(bool apply_default_tflite_tensor_alignment) {
  std::vector<Tensor> result;
  result.push_back(CreateInputTensor(apply_default_tflite_tensor_alignment,
                                     /*fill_value*/ 1.0f));
  return result;
}

void RunGraphThenClose(CalculatorGraph& graph, std::vector<Tensor> input_vec) {
  MP_ASSERT_OK(graph.StartRun({}));

  // Push the tensor into the graph.
  if (!input_vec.empty()) {
    MP_ASSERT_OK(graph.AddPacketToInputStream(
        "tensor_in", MakePacket<std::vector<Tensor>>(std::move(input_vec))
                         .At(Timestamp(0))));
  }
  // Wait until the calculator done processing.
  MP_ASSERT_OK(graph.WaitUntilIdle());

  // Fully close graph at end, otherwise calculator+tensors are destroyed
  // after calling WaitUntilDone().
  MP_ASSERT_OK(graph.CloseInputStream("tensor_in"));
  MP_ASSERT_OK(graph.WaitUntilDone());
}

void RunGraphOnUnwrappedTensorThenClose(CalculatorGraph& graph,
                                        Tensor&& input_vec) {
  MP_ASSERT_OK(graph.StartRun({}));
  MP_ASSERT_OK(graph.AddPacketToInputStream(
      "tensor_in", MakePacket<Tensor>(std::move(input_vec)).At(Timestamp(0))));
  MP_ASSERT_OK(graph.WaitUntilIdle());
  MP_ASSERT_OK(graph.CloseInputStream("tensor_in"));
  MP_ASSERT_OK(graph.WaitUntilDone());
}

void CheckExactInferenceCalculator(
    const CalculatorGraphConfig& graph_config,
    std::string expected_inference_calculator = "") {
  if (expected_inference_calculator.empty()) {
    return;
  }
  for (const auto& node : graph_config.node()) {
    if (absl::StrContains(node.calculator(), "InferenceCalculator")) {
      ASSERT_EQ(node.calculator(), expected_inference_calculator);
      break;
    }
  }
}

void DoSmokeTest(const std::string& graph_proto, bool use_vectors,
                 bool apply_default_tflite_tensor_alignment,
                 std::string expected_inference_calculator = "") {
  std::vector<Tensor> input_vec =
      CreateInputs(apply_default_tflite_tensor_alignment);

  // Prepare single calculator graph to and wait for packets.
  CalculatorGraphConfig graph_config =
      ParseTextProtoOrDie<CalculatorGraphConfig>(graph_proto);
  std::vector<Packet> output_packets;
  tool::AddVectorSink("tensor_out", &graph_config, &output_packets);
  CalculatorGraph graph(graph_config);

  CheckExactInferenceCalculator(graph.Config(), expected_inference_calculator);

  if (use_vectors) {
    RunGraphThenClose(graph, std::move(input_vec));
  } else {
    // Just run on first Tensor from input_vec
    RunGraphOnUnwrappedTensorThenClose(graph, std::move(input_vec[0]));
  }

  ASSERT_EQ(1, output_packets.size());

  // Get and process results.
  const Tensor* result;
  if (use_vectors) {
    const std::vector<Tensor>& result_vec =
        output_packets[0].Get<std::vector<Tensor>>();
    ASSERT_EQ(result_vec.size(), 1);
    result = &(result_vec[0]);
  } else {
    result = &(output_packets[0].Get<Tensor>());
  }

  auto view = result->GetCpuReadView();
  auto result_buffer = view.buffer<float>();
  ASSERT_NE(result_buffer, nullptr);
  for (int i = 0; i < result->shape().num_elements(); i++) {
    ASSERT_EQ(result_buffer[i], 3);
  }
}

TEST(InferenceCalculatorTest, SmokeTestWithFunctionRunner) {
  MP_ASSERT_OK_AND_ASSIGN(
      auto runner,
      api3::Runner::For([](api3::GenericGraph& graph,
                           api3::Stream<Tensor> in) -> api3::Stream<Tensor> {
        auto& node = graph.AddNode<api3::InferenceNode>();
        auto& opts = *node.options.Mutable();
        {
          opts.set_model_path("mediapipe/calculators/tensor/testdata/add.bin");
        }
        node.in_tensor.Add(in);
        return node.out_tensor.Add();
      }).Create());

  constexpr float kTensorElement = 1.0f;
  MP_ASSERT_OK_AND_ASSIGN(api3::Packet<Tensor> output_packet,
                          runner.Run(api3::MakePacket<Tensor>(CreateInputTensor(
                              /*apply_default_tflite_tensor_alignment=*/true,
                              /*fill_value=*/kTensorElement))));

  ASSERT_TRUE(output_packet);
  const Tensor& output = output_packet.GetOrDie();
  {
    Tensor::CpuReadView view = output.GetCpuReadView();
    absl::Span<const float> result_buffer(view.buffer<float>(),
                                          output.shape().num_elements());
    constexpr float kExpectedTensorElement = 3.0f;  // add.bin has two add ops.
    EXPECT_THAT(result_buffer, testing::Each(kExpectedTensorElement));
  }
}

// Tests a simple add model that adds an input tensor to itself. We test CPU
// inference only.
TEST(InferenceCalculatorTest, SmokeTestTflite) {
  DoSmokeTest(
      /*graph_proto=*/absl::StrReplaceAll(
          kGraphWithModelPathInOption,
          {{"$delegate", "delegate { tflite {} }"}, {"$mmap", "false"}}),
      /*use_vectors=*/true, /*apply_default_tflite_tensor_alignment=*/false,
      /*expected_inference_calculator=*/"InferenceCalculatorCpu");
}
TEST(InferenceCalculatorTest, SmokeTestTfliteMmap) {
  DoSmokeTest(
      /*graph_proto=*/absl::StrReplaceAll(
          kGraphWithModelPathInOption,
          {{"$delegate", "delegate { tflite {} }"}, {"$mmap", "true"}}),
      /*use_vectors=*/true, /*apply_default_tflite_tensor_alignment=*/false);
}
TEST(InferenceCalculatorTest, SmokeTestXnnpack) {
  DoSmokeTest(
      /*graph_proto=*/absl::StrReplaceAll(
          kGraphWithModelPathInOption,
          {{"$delegate", "delegate { xnnpack {} }"}, {"$mmap", "false"}}),
      /*use_vectors=*/true, /*apply_default_tflite_tensor_alignment=*/false,
      /*expected_inference_calculator=*/"InferenceCalculatorXnnpack");
}
TEST(InferenceCalculatorTest, SmokeTestXnnpackMultithread) {
  DoSmokeTest(absl::StrReplaceAll(
                  kGraphWithModelPathInOption,
                  {{"$delegate", "delegate { xnnpack { num_threads: 10 } }"},
                   {"$mmap", "false"}}),
              /*use_vectors=*/true,
              /*apply_default_tflite_tensor_alignment=*/false);
}

// Run our above CPU inference SmokeTests, but with graphs altered to use the
// new `TENSOR` inputs and outputs.
void DoUnwrappedTensorSmokeTest(const std::string& graph_proto) {
  const auto& unwrapped_tensor_graph =
      absl::StrReplaceAll(graph_proto, {{"TENSORS:", "TENSOR:"}});
  DoSmokeTest(/*graph_proto=*/unwrapped_tensor_graph, /*use_vectors=*/false,
              /*apply_default_tflite_tensor_alignment=*/false);
}

TEST(InferenceCalculatorTest, SmokeTestTfliteUnwrapped) {
  DoUnwrappedTensorSmokeTest(/*graph_proto=*/absl::StrReplaceAll(
      kGraphWithModelPathInOption,
      {{"$delegate", "delegate { tflite {} }"}, {"$mmap", "false"}}));
}
TEST(InferenceCalculatorTest, SmokeTestXnnpackUnwrapped) {
  DoUnwrappedTensorSmokeTest(absl::StrReplaceAll(
      kGraphWithModelPathInOption,
      {{"$delegate", "delegate { xnnpack {} }"}, {"$mmap", "false"}}));
}
TEST(InferenceCalculatorTest, SmokeTestXnnpackMultithreadUnwrapped) {
  DoUnwrappedTensorSmokeTest(absl::StrReplaceAll(
      kGraphWithModelPathInOption,
      {{"$delegate", "delegate { xnnpack { num_threads: 10 } }"},
       {"$mmap", "false"}}));
}

TEST(InferenceCalculatorTest, ModelAsInputSidePacketSmokeTest) {
  DoSmokeTest(kGraphWithModelAsInputSidePacket, /*use_vectors=*/true,
              /*apply_default_tflite_tensor_alignment=*/false);
}
TEST(InferenceCalculatorTest, SmokeTestTfliteWithTensorAlignment) {
  DoSmokeTest(
      /*graph_proto=*/absl::StrReplaceAll(
          kGraphWithModelPathInOption,
          {{"$delegate", "delegate { tflite {} }"}, {"$mmap", "false"}}),
      /*use_vectors=*/true, /*apply_default_tflite_tensor_alignment=*/true);
}

constexpr char kGraphWithCustomOpResolver[] = R"(
    input_stream: "tensor_in"
    node {
      calculator: "InferenceCalculator"
      input_stream: "TENSORS:tensor_in"
      output_stream: "TENSORS:tensor_out"
      input_side_packet: "CUSTOM_OP_RESOLVER:op_resolver"
      options {
        [mediapipe.InferenceCalculatorOptions.ext] {
          model_path: "mediapipe/calculators/tensor/testdata/add.bin"
          delegate { tflite {} }
        }
      }
    }
  )";

int g_custom_add_invoke_calls = 0;

TfLiteRegistration* CountingAddRegistration() {
  static TfLiteRegistration reg = []() {
    TfLiteRegistration r = *tflite::ops::builtin::Register_ADD();
    r.invoke = [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
      ++g_custom_add_invoke_calls;
      return tflite::ops::builtin::Register_ADD()->invoke(context, node);
    };
    return r;
  }();
  return &reg;
}

std::unique_ptr<tflite::ops::builtin::BuiltinOpResolver>
CreateCountingAddBuiltinOpResolver() {
  auto resolver = std::make_unique<
      tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates>();
  resolver->AddBuiltin(tflite::BuiltinOperator_ADD, CountingAddRegistration());
  return resolver;
}

absl::StatusOr<std::vector<float>> RunGraphWithCustomOpResolver(
    Packet custom_op_resolver_packet) {
  CalculatorGraphConfig graph_config =
      ParseTextProtoOrDie<CalculatorGraphConfig>(kGraphWithCustomOpResolver);
  std::vector<Packet> output_packets;
  tool::AddVectorSink("tensor_out", &graph_config, &output_packets);

  CalculatorGraph graph;
  if (absl::Status status = graph.Initialize(graph_config); !status.ok()) {
    return status;
  }
  if (absl::Status status = graph.StartRun(
          {{"op_resolver", std::move(custom_op_resolver_packet)}});
      !status.ok()) {
    return status;
  }

  std::vector<Tensor> input_vec;
  input_vec.emplace_back(CreateInputTensor(
      /*apply_default_tflite_tensor_alignment=*/true, /*fill_value=*/1.0f));
  if (absl::Status status = graph.AddPacketToInputStream(
          "tensor_in", Adopt(new std::vector<Tensor>(std::move(input_vec)))
                           .At(Timestamp(0)));
      !status.ok()) {
    return status;
  }
  if (absl::Status status = graph.CloseAllInputStreams(); !status.ok()) {
    return status;
  }
  if (absl::Status status = graph.WaitUntilDone(); !status.ok()) {
    return status;
  }

  if (output_packets.size() != 1) {
    return absl::InternalError("Expected exactly one output packet.");
  }
  const auto& output_tensors = output_packets[0].Get<std::vector<Tensor>>();
  if (output_tensors.size() != 1) {
    return absl::InternalError("Expected exactly one output tensor.");
  }
  auto view = output_tensors[0].GetCpuReadView();
  const float* output_buffer = view.buffer<float>();
  return std::vector<float>(
      output_buffer, output_buffer + output_tensors[0].shape().num_elements());
}

TEST(InferenceCalculatorTest, CustomOpResolverAcceptsBuiltinOpResolver) {
  g_custom_add_invoke_calls = 0;
  MP_ASSERT_OK_AND_ASSIGN(std::vector<float> output,
                          RunGraphWithCustomOpResolver(Adopt(
                              CreateCountingAddBuiltinOpResolver().release())));
  EXPECT_THAT(output, Each(FloatEq(3.0f)));
  // testdata/add.bin executes two ADD ops: (x + x) + x.
  EXPECT_EQ(g_custom_add_invoke_calls, 2);
}

#if defined(LITERT_DYNAMIC_RUNTIME)
TEST(InferenceCalculatorTest,
     CustomOpResolverAcceptsMutableAndBaseOpResolverInDynamicMode) {
  g_custom_add_invoke_calls = 0;
  auto mutable_resolver = std::make_unique<tflite::MutableOpResolver>();
  mutable_resolver->AddBuiltin(tflite::BuiltinOperator_ADD,
                               CountingAddRegistration());
  MP_ASSERT_OK_AND_ASSIGN(
      std::vector<float> mutable_output,
      RunGraphWithCustomOpResolver(Adopt(mutable_resolver.release())));
  EXPECT_THAT(mutable_output, Each(FloatEq(3.0f)));
  EXPECT_EQ(g_custom_add_invoke_calls, 2);

  g_custom_add_invoke_calls = 0;
  std::unique_ptr<tflite::OpResolver> base_resolver =
      CreateCountingAddBuiltinOpResolver();
  MP_ASSERT_OK_AND_ASSIGN(
      std::vector<float> base_output,
      RunGraphWithCustomOpResolver(Adopt(base_resolver.release())));
  EXPECT_THAT(base_output, Each(FloatEq(3.0f)));
  EXPECT_EQ(g_custom_add_invoke_calls, 2);
}

TEST(InferenceCalculatorTest,
     CustomOpResolverRejectsUnsupportedPacketTypeInDynamicMode) {
  EXPECT_THAT(RunGraphWithCustomOpResolver(MakePacket<int>(42)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}
#endif  // defined(LITERT_DYNAMIC_RUNTIME)

void BM_InitializeCalculator(benchmark::State& state) {
  mediapipe::InferenceCalculatorOptions::Delegate delegate;
  delegate.mutable_tflite();
  RunBenchmarkCalculatorInitialization(state, delegate);
}

BENCHMARK(BM_InitializeCalculator);

}  // namespace
}  // namespace mediapipe
