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

import MediaPipeTasksTestCommon
import Testing

struct LiveStreamCollectorTests {
  @Test func `delivers buffered events recorded before waiting`() async throws {
    let collector = LiveStreamCollector<Int>()
    collector.record(10)
    collector.record(20)

    let first = try await collector.next()
    let second = try await collector.next()
    #expect(first == 10)
    #expect(second == 20)
  }

  @Test func `delivers events recorded after waiter suspends`() async throws {
    let collector = LiveStreamCollector<String>()
    let producer = Task {
      try await Task.sleep(for: .milliseconds(20))
      collector.record("hello")
    }
    defer { producer.cancel() }

    let value = try await collector.next()
    #expect(value == "hello")
  }

  @Test func `collect gathers multiple buffered and asynchronous events in order`() async throws {
    let collector = LiveStreamCollector<Int>()
    collector.record(1)
    let producer = Task {
      try await Task.sleep(for: .milliseconds(15))
      collector.record(2)
      collector.record(3)
    }
    defer { producer.cancel() }

    let values = try await collector.collect(count: 3)
    #expect(values == [1, 2, 3])
  }

  @Test func `collect with zero count returns empty immediately`() async throws {
    let collector = LiveStreamCollector<Int>()
    let values = try await collector.collect(count: 0, timeout: .milliseconds(1))
    #expect(values.isEmpty == true)
  }

  @Test func `collect throws TimeoutError with received count on expiry`() async throws {
    let collector = LiveStreamCollector<Int>()
    collector.record(42)

    let error = try await #require(throws: LiveStreamCollector<Int>.TimeoutError.self) {
      _ = try await collector.collect(count: 3, timeout: .milliseconds(30))
    }
    #expect(error.expectedCount == 3)
    #expect(error.receivedCount == 1)
    #expect(error.description.contains("received 1") == true)
  }

  @Test func `waiting task throws CancellationError when cancelled`() async throws {
    let collector = LiveStreamCollector<Int>()
    let waiter = Task {
      try await collector.next(timeout: .seconds(10))
    }
    try await Task.sleep(for: .milliseconds(20))
    waiter.cancel()

    await #expect(throws: CancellationError.self) {
      _ = try await waiter.value
    }
  }

  @Test func `record overload wraps LiveStreamEvent with timestamp`() async throws {
    let collector = LiveStreamCollector<LiveStreamEvent<String>>()
    collector.record(.success("frame"), timestampInMilliseconds: 123)

    let event = try await collector.next()
    #expect(event.timestampInMilliseconds == 123)
    #expect(try event.outcome.get() == "frame")
  }
}
