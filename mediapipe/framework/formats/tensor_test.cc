#include "mediapipe/framework/formats/tensor.h"

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/port.h"  // IWYU pragma: keep
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/threadpool.h"
#include "mediapipe/gpu/multi_pool.h"
#if !MEDIAPIPE_DISABLE_GPU
#include "mediapipe/gpu/gl_context.h"  // IWYU pragma: keep
#endif

namespace mediapipe {

TEST(General, TestDimensions) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4});
  EXPECT_EQ(t1.shape().num_elements(), 1 * 2 * 3 * 4);

  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape{4, 3, 2, 3});
  EXPECT_EQ(t2.shape().num_elements(), 4 * 3 * 2 * 3);
}

TEST(General, TestDataTypes) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4});
  EXPECT_EQ(t1.bytes(), t1.shape().num_elements() * sizeof(float));

  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape{4, 3, 2, 3});
  EXPECT_EQ(t2.bytes(), t2.shape().num_elements() * 2);

  Tensor t_char(Tensor::ElementType::kChar, Tensor::Shape{4});
  EXPECT_EQ(t_char.bytes(), t_char.shape().num_elements() * sizeof(char));

  Tensor t_bool(Tensor::ElementType::kBool, Tensor::Shape{2, 3});
  EXPECT_EQ(t_bool.bytes(), t_bool.shape().num_elements() * sizeof(bool));

  Tensor t_int64(Tensor::ElementType::kInt64, Tensor::Shape{2, 3});
  EXPECT_EQ(t_int64.bytes(), t_int64.shape().num_elements() * sizeof(int64_t));
}

TEST(General, TestDynamic) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape({1, 2, 3, 4}, true));
  EXPECT_EQ(t1.shape().num_elements(), 1 * 2 * 3 * 4);
  EXPECT_TRUE(t1.shape().is_dynamic);

  std::vector<int> t2_dims = {4, 3, 2, 3};
  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape(t2_dims, true));
  EXPECT_EQ(t2.shape().num_elements(), 4 * 3 * 2 * 3);
  EXPECT_TRUE(t2.shape().is_dynamic);
}

TEST(Cpu, TestMemoryAllocation) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3});
  auto v1 = t1.GetCpuWriteView();
  float* f1 = v1.buffer<float>();
  EXPECT_NE(f1, nullptr);
}

TEST(Cpu, TestReuseCpuBufferAcrossThreads) {
  // Concurrently allocate, access, and destroy page-sized tensors on
  // independent threads to verify that virtual-memory reuse does not trigger
  // false-positive TSan data races.
  constexpr int kIterations = 50;
  ThreadPool pool("tensor_reuse_test", /*num_threads=*/2);
  pool.StartWorkers();
  for (int i = 0; i < 2; ++i) {
    const float value = static_cast<float>(i + 1);
    pool.Schedule([value]() {
      for (int iter = 0; iter < kIterations; ++iter) {
        Tensor tensor(Tensor::ElementType::kFloat32,
                      Tensor::Shape{1, 64, 64, 4});
        {
          auto write_view = tensor.GetCpuWriteView();
          write_view.buffer<float>()[0] = value;
        }
        auto read_view = tensor.GetCpuReadView();
        EXPECT_EQ(read_view.buffer<float>()[0], value);
      }
    });
  }
}

TEST(Cpu, TestAlignedMemoryAllocation) {
  for (int i = 0; i < 8; ++i) {
    const int alignment_bytes = sizeof(void*) << i;
    Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3},
              /*memory_manager=*/nullptr, alignment_bytes);
    auto v1 = t1.GetCpuWriteView();
    void* data_ptr = v1.buffer<void>();
    EXPECT_EQ(reinterpret_cast<uintptr_t>(data_ptr) % alignment_bytes, 0);
    memset(data_ptr, 0, t1.bytes());
  }
}

// XNNPACK kernels may read up to 16 bytes (XNN_EXTRA_BYTES) past the end of a
// tensor that is passed to the runtime without a copy, so CPU buffers (both
// malloc-backed and Apple mmap-backed, including page-multiple sizes)
// are padded with zeroed bytes.
TEST(Cpu, CpuBufferIsPaddedWithZeroedBytes) {
  constexpr int kPaddingBytes = 16;
  for (const Tensor::Shape& shape :
       {Tensor::Shape{1, 320, 320, 3}, Tensor::Shape{1, 64, 64, 16}}) {
    for (const int alignment_bytes : {0, 64}) {
      Tensor tensor(Tensor::ElementType::kUInt8, shape,
                    /*memory_manager=*/nullptr, alignment_bytes);
      auto view = tensor.GetCpuWriteView();
      uint8_t* buffer = view.buffer<uint8_t>();
      ASSERT_NE(buffer, nullptr);
      memset(buffer, 0xFF, tensor.bytes());
      for (int i = 0; i < kPaddingBytes; ++i) {
        EXPECT_EQ(buffer[tensor.bytes() + i], 0)
            << "bytes=" << tensor.bytes() << " alignment=" << alignment_bytes
            << " padding byte " << i;
      }
    }
  }
}

TEST(Cpu, TestTensorMove) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3},
            Tensor::QuantizationParameters(0.5, 127));
  void* p1 = t1.GetCpuWriteView().buffer<float>();
  EXPECT_NE(p1, nullptr);
  Tensor t2(std::move(t1));
  EXPECT_NE(t2.bytes(), 0);
  EXPECT_EQ(t1.bytes(), 0);  // NOLINT
  void* p2 = t2.GetCpuWriteView().buffer<float>();
  EXPECT_EQ(p1, p2);
  EXPECT_EQ(t1.quantization_parameters().scale,
            t2.quantization_parameters().scale);
  EXPECT_EQ(t1.quantization_parameters().zero_point,
            t2.quantization_parameters().zero_point);
}

TEST(Cpu, TestViewMove) {
  Tensor t(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3});
  auto v1 = t.GetCpuWriteView();
  auto p1 = v1.buffer<float>();
  EXPECT_NE(p1, nullptr);
  Tensor::CpuWriteView v2(std::move(v1));
  auto p2 = v2.buffer<float>();
  EXPECT_EQ(p1, p2);
  EXPECT_EQ(v1.buffer<float>(), nullptr);  // NOLINT
}

TEST(General, PreferAhwbHasNoEffectIfAhwbsAreNotSupported) {
  MemoryManager memory_manager(kDefaultMultiPoolOptions, /*prefer_ahwb=*/true);
  for (int n = 0; n < 2; ++n) {
    Tensor tensor(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4},
                  &memory_manager);
    {
      auto view = tensor.GetCpuWriteView();
      EXPECT_NE(view.buffer<float>(), nullptr);
    }
    {
      auto view = tensor.GetCpuReadView();
      EXPECT_NE(view.buffer<float>(), nullptr);
    }
    EXPECT_FALSE(tensor.ready_as_ahwb());
  }
}

}  // namespace mediapipe

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
