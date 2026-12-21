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

#include "mediapipe/framework/deps/numbers.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "mediapipe/framework/port/gtest.h"

namespace mediapipe {
namespace {

TEST(NumbersTest, SimpleDtoaZeroAndSignedZero) {
  EXPECT_EQ(SimpleDtoa(0.0), "0");
  EXPECT_EQ(SimpleDtoa(-0.0), "-0");
}

TEST(NumbersTest, SimpleDtoaIntegers) {
  EXPECT_EQ(SimpleDtoa(1.0), "1");
  EXPECT_EQ(SimpleDtoa(-42.0), "-42");
  EXPECT_EQ(SimpleDtoa(1000000.0), "1000000");
  EXPECT_EQ(SimpleDtoa(-1000000.0), "-1000000");
  EXPECT_EQ(SimpleDtoa(1234567890123.0), "1234567890123");
}

TEST(NumbersTest, SimpleDtoaFractional) {
  EXPECT_EQ(SimpleDtoa(0.5), "0.5");
  EXPECT_EQ(SimpleDtoa(-3.25), "-3.25");
  EXPECT_EQ(SimpleDtoa(0.5625), "0.5625");
}

TEST(NumbersTest, SimpleDtoaInt64BoundariesAndLargeValues) {
  constexpr double kMinInt64AsDouble =
      static_cast<double>(std::numeric_limits<int64_t>::min());
  EXPECT_EQ(SimpleDtoa(kMinInt64AsDouble), "-9223372036854775808");
  EXPECT_EQ(SimpleDtoa(std::nextafter(-kMinInt64AsDouble, 0.0)),
            "9223372036854774784");
  EXPECT_EQ(SimpleDtoa(-kMinInt64AsDouble), "9.22337e+18");
  EXPECT_EQ(SimpleDtoa(1e20), "1e+20");
  EXPECT_EQ(SimpleDtoa(-1e20), "-1e+20");
}

TEST(NumbersTest, SimpleDtoaNonFinite) {
  EXPECT_EQ(SimpleDtoa(std::numeric_limits<double>::infinity()), "inf");
  EXPECT_EQ(SimpleDtoa(-std::numeric_limits<double>::infinity()), "-inf");
  EXPECT_EQ(SimpleDtoa(std::numeric_limits<double>::quiet_NaN()), "nan");
}

}  // namespace
}  // namespace mediapipe
