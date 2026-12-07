// Copyright 2020 The MediaPipe Authors.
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

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include "absl/status/status.h"                 // from @com_google_absl
#include "absl/strings/str_cat.h"               // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "mediapipe/framework/api2/builder.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/deps/registration.h"
#include "mediapipe/framework/deps/registration_token.h"
#include "mediapipe/framework/packet.h"
#include "mediapipe/framework/packet_test.pb.h"
#include "mediapipe/framework/port.h"
#include "mediapipe/framework/port/core_proto_inc.h"
#include "mediapipe/framework/port/gmock.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"
#include "mediapipe/framework/port/threadpool.h"
#include "mediapipe/framework/tool/type_util.h"
#include "mediapipe/framework/type_map.h"

namespace mediapipe {
namespace {

using ::mediapipe::api2::builder::Graph;
using ::mediapipe::api2::builder::Stream;

namespace test_ns {

constexpr char kOutTag[] = "OUT";
constexpr char kInTag[] = "IN";

class TestSinkCalculator : public CalculatorBase {
 public:
  static absl::Status GetContract(CalculatorContract* cc) {
    cc->Inputs().Tag(kInTag).Set<mediapipe::InputOnlyProto>();
    cc->Outputs().Tag(kOutTag).Set<int>();
    return absl::OkStatus();
  }

  absl::Status Process(CalculatorContext* cc) override {
    int x = cc->Inputs().Tag(kInTag).Get<mediapipe::InputOnlyProto>().x();
    cc->Outputs().Tag(kOutTag).AddPacket(
        MakePacket<int>(x).At(cc->InputTimestamp()));
    return absl::OkStatus();
  }
};
REGISTER_CALCULATOR(TestSinkCalculator);

}  // namespace test_ns

TEST(PacketRegistrationTest, InputTypeRegistration) {
  using testing::Contains;
  ASSERT_EQ(mediapipe::InputOnlyProto{}.GetTypeName(),
            "mediapipe.InputOnlyProto");
  EXPECT_THAT(packet_internal::MessageHolderRegistry::GetRegisteredNames(),
              Contains("mediapipe.InputOnlyProto"));
}

TEST(PacketRegistrationTest, MessageHolderRegistryRegisterIsIdempotent) {
  using absl_testing::IsOkAndHolds;
  using testing::NotNull;

  ASSERT_TRUE(packet_internal::MessageHolderRegistry::IsRegistered(
      "mediapipe.InputOnlyProto"));
  // Re-registering an already-registered proto type (e.g., from another
  // hidden-visibility dynamic library) must succeed idempotently without
  // overwriting or removing the original factory.
  RegistrationToken duplicate =
      packet_internal::MessageHolderRegistry::Register(
          "mediapipe.InputOnlyProto",
          []() -> std::unique_ptr<packet_internal::HolderBase> {
            return nullptr;
          });
  duplicate.Unregister();
  EXPECT_TRUE(packet_internal::MessageHolderRegistry::IsRegistered(
      "mediapipe.InputOnlyProto"));
  EXPECT_THAT(packet_internal::MessageHolderRegistry::CreateByName(
                  "mediapipe.InputOnlyProto"),
              IsOkAndHolds(NotNull()));
}

TEST(PacketRegistrationTest, AdoptingRegisteredProtoWorks) {
  CalculatorGraphConfig config;
  {
    Graph graph;
    Stream<mediapipe::InputOnlyProto> input =
        graph.In(0).SetName("in").Cast<mediapipe::InputOnlyProto>();

    auto& sink_node = graph.AddNode("TestSinkCalculator");
    input.ConnectTo(sink_node.In(test_ns::kInTag));
    Stream<int> output = sink_node.Out(test_ns::kOutTag).Cast<int>();

    output.ConnectTo(graph.Out(0)).SetName("out");

    config = graph.GetConfig();
  }

  CalculatorGraph calculator_graph;
  MP_ASSERT_OK(calculator_graph.Initialize(std::move(config)));
  MP_ASSERT_OK(calculator_graph.StartRun({}));

  int value = 10;
  auto proto = std::make_unique<mediapipe::InputOnlyProto>();
  proto->set_x(value);
  MP_ASSERT_OK(calculator_graph.AddPacketToInputStream(
      "in", Adopt(proto.release()).At(Timestamp(0))));
  MP_ASSERT_OK(calculator_graph.WaitUntilIdle());
}

DEFINE_MEDIAPIPE_TYPE_MAP(StaticMapRegistrationTestMap, size_t);
DEFINE_MEDIAPIPE_TYPE_MAP(StaticMapConcurrencyTestMap, size_t);

TEST(StaticMapRegistrationTest,
     SameLocationSerializerRegistrationIsIdempotent) {
  static std::atomic<size_t> next_type_id{1001};
  const size_t type_id = next_type_id.fetch_add(1, std::memory_order_relaxed);
  auto first_calls = std::make_shared<int>(0);
  auto second_calls = std::make_shared<int>(0);
  SerializeFn first_serialize =
      [first_calls](const packet_internal::HolderBase&, std::string*) {
        ++(*first_calls);
        return absl::OkStatus();
      };
  SerializeFn second_serialize =
      [second_calls](const packet_internal::HolderBase&, std::string*) {
        ++(*second_calls);
        return absl::OkStatus();
      };
  DeserializeFn noop_deserialize =
      [](const std::string&, std::unique_ptr<packet_internal::HolderBase>*) {
        return absl::OkStatus();
      };

  const std::string type_name = absl::StrCat("SameSiteType_", type_id);
  StaticMapRegistrationTestMap::ValueInserter first(
      "same_file.cc:line42", type_id,
      MediaPipeTypeData{type_id, type_name, first_serialize, noop_deserialize});
  // Simulates a second dynamic library linking the same registration TU.
  StaticMapRegistrationTestMap::ValueInserter duplicate(
      "same_file.cc:line42", type_id,
      MediaPipeTypeData{type_id, type_name, second_serialize,
                        noop_deserialize});

  const MediaPipeTypeData* data =
      StaticMapRegistrationTestMap::GetValue(type_id);
  ASSERT_NE(data, nullptr);
  Packet dummy_packet = MakePacket<int>(0);
  std::string out;
  MP_ASSERT_OK(
      data->serialize_fn(*packet_internal::GetHolder(dummy_packet), &out));
  EXPECT_EQ(*first_calls, 1);
  EXPECT_EQ(*second_calls, 0);

  // Redefining serialization functions from a different definition site must
  // still abort.
  EXPECT_DEATH(StaticMapRegistrationTestMap::ValueInserter(
                   "other_file.cc:line99", type_id,
                   MediaPipeTypeData{type_id, type_name, second_serialize,
                                     noop_deserialize}),
               "Attempting to redefine serialization functions");
}

TEST(StaticMapRegistrationTest, ConcurrentReadsAndInsertsAreThreadSafe) {
  constexpr int kNumWriters = 4;
  constexpr int kNumReaders = 4;
  constexpr int kKeysPerWriter = 50;
  static std::atomic<size_t> next_base_key{1};
  const size_t base_key =
      next_base_key.fetch_add(static_cast<size_t>(kNumWriters * kKeysPerWriter),
                              std::memory_order_relaxed);
  absl::Notification start_gate;
  std::atomic<int> writers_done{0};

  SerializeFn noop_serialize = [](const packet_internal::HolderBase&,
                                  std::string*) { return absl::OkStatus(); };
  DeserializeFn noop_deserialize =
      [](const std::string&, std::unique_ptr<packet_internal::HolderBase>*) {
        return absl::OkStatus();
      };

  {
    mediapipe::ThreadPool pool(kNumWriters + kNumReaders);
    pool.StartWorkers();
    for (int w = 0; w < kNumWriters; ++w) {
      pool.Schedule([&start_gate, &writers_done, base_key, w, noop_serialize,
                     noop_deserialize]() {
        start_gate.WaitForNotification();
        for (int i = 0; i < kKeysPerWriter; ++i) {
          size_t key = base_key + static_cast<size_t>(w * kKeysPerWriter + i);
          std::string name = absl::StrCat("ConcurrentType_", key);
          StaticMapConcurrencyTestMap::ValueInserter inserter(
              "concurrent_test.cc:line1", key,
              MediaPipeTypeData{key, name, nullptr, nullptr});
          // Upgrade the entry with serialization functions while readers hold
          // pointers returned by GetValue().
          StaticMapConcurrencyTestMap::ValueInserter upgrader(
              "concurrent_test.cc:line2", key,
              MediaPipeTypeData{key, name, noop_serialize, noop_deserialize});
        }
        writers_done.fetch_add(1, std::memory_order_release);
      });
    }
    for (int r = 0; r < kNumReaders; ++r) {
      pool.Schedule([&start_gate, &writers_done]() {
        start_gate.WaitForNotification();
        Packet dummy_packet = MakePacket<int>(0);
        std::string out;
        while (writers_done.load(std::memory_order_acquire) < kNumWriters) {
          std::vector<size_t> keys = StaticMapConcurrencyTestMap::Keys();
          for (size_t key : keys) {
            const MediaPipeTypeData* data =
                StaticMapConcurrencyTestMap::GetValue(key);
            ASSERT_NE(data, nullptr);
            EXPECT_EQ(data->type_id, key);
            EXPECT_EQ(data->type_string, absl::StrCat("ConcurrentType_", key));
            if (data->serialize_fn) {
              MP_EXPECT_OK(data->serialize_fn(
                  *packet_internal::GetHolder(dummy_packet), &out));
            }
          }
        }
      });
    }
    start_gate.Notify();
  }

  for (size_t i = 0; i < static_cast<size_t>(kNumWriters * kKeysPerWriter);
       ++i) {
    const MediaPipeTypeData* data =
        StaticMapConcurrencyTestMap::GetValue(base_key + i);
    ASSERT_NE(data, nullptr);
    EXPECT_TRUE(data->serialize_fn);
    EXPECT_TRUE(data->deserialize_fn);
  }
}

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
TEST(StaticMapRegistrationTest,
     PublicTypeMapsAreExternalAndLocalMapsStayLocal) {
  EXPECT_FALSE(type_util_internal::IsLocalTypeName(
      typeid(
          type_map_internal::StaticMap<PacketTypeIdToMediaPipeTypeData, size_t>)
          .name()));
  EXPECT_FALSE(type_util_internal::IsLocalTypeName(
      typeid(type_map_internal::StaticMap<PacketTypeStringToMediaPipeTypeData,
                                          std::string>)
          .name()));
  EXPECT_TRUE(type_util_internal::IsLocalTypeName(
      typeid(type_map_internal::StaticMap<StaticMapRegistrationTestMap, size_t>)
          .name()));
}
#endif

}  // namespace
}  // namespace mediapipe
