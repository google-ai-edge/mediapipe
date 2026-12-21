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

import os

/// Pairs a live-stream task callback result with its frame timestamp in milliseconds.
public struct LiveStreamEvent<Value: Sendable>: Sendable {
  public let outcome: Result<Value, any Error>
  public let timestampInMilliseconds: Int

  public init(outcome: Result<Value, any Error>, timestampInMilliseconds: Int) {
    self.outcome = outcome
    self.timestampInMilliseconds = timestampInMilliseconds
  }
}

/// Collects asynchronously delivered live-stream callbacks with a bounded wait timeout.
public final class LiveStreamCollector<Element: Sendable>: Sendable {
  /// Error thrown when fewer than `expectedCount` events arrive within `timeout`.
  public struct TimeoutError: Error, CustomStringConvertible {
    public let expectedCount: Int
    public let receivedCount: Int
    public let timeout: Duration

    public var description: String {
      "Timed out after \(timeout) waiting for \(expectedCount) live-stream event(s) (received \(receivedCount))."
    }
  }

  private struct Waiter: Sendable {
    let id: UInt64
    let continuation: CheckedContinuation<Element, any Error>
  }

  private struct State: Sendable {
    var nextWaiterID: UInt64 = 0
    var buffered: [Element] = []
    var waiters: [Waiter] = []
  }

  private let state = OSAllocatedUnfairLock(initialState: State())

  public init() {}

  /// Records an event from any thread, including synchronous C++ callback threads.
  public func record(_ element: Element) {
    let waiter = state.withLock { state -> Waiter? in
      if !state.waiters.isEmpty {
        return state.waiters.removeFirst()
      }
      state.buffered.append(element)
      return nil
    }
    waiter?.continuation.resume(returning: element)
  }

  /// Waits for the next recorded event, throwing `TimeoutError` if `timeout` elapses first.
  public func next(timeout: Duration = .seconds(10)) async throws -> Element {
    let events = try await collect(count: 1, timeout: timeout)
    return events[0]
  }

  /// Waits for `count` recorded events within `timeout`, throwing `TimeoutError` on expiry.
  public func collect(count: Int, timeout: Duration = .seconds(10)) async throws -> [Element] {
    precondition(count >= 0, "count must be non-negative")
    guard count > 0 else { return [] }
    let receivedCount = OSAllocatedUnfairLock(initialState: 0)
    return try await withThrowingTaskGroup(of: [Element].self) { group in
      group.addTask {
        var collected: [Element] = []
        collected.reserveCapacity(count)
        while collected.count < count {
          collected.append(try await self.nextEvent())
          receivedCount.withLock { $0 += 1 }
        }
        return collected
      }
      group.addTask {
        try await Task.sleep(for: timeout)
        throw TimeoutError(
          expectedCount: count,
          receivedCount: receivedCount.withLock { $0 },
          timeout: timeout
        )
      }
      guard let result = try await group.next() else {
        throw TimeoutError(
          expectedCount: count,
          receivedCount: receivedCount.withLock { $0 },
          timeout: timeout
        )
      }
      group.cancelAll()
      return result
    }
  }

  private func nextEvent() async throws -> Element {
    let waiterID = state.withLock { state -> UInt64 in
      state.nextWaiterID &+= 1
      return state.nextWaiterID
    }
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        let immediate = state.withLock { state -> Result<Element, any Error>? in
          if Task.isCancelled {
            return .failure(CancellationError())
          }
          if !state.buffered.isEmpty {
            return .success(state.buffered.removeFirst())
          }
          state.waiters.append(Waiter(id: waiterID, continuation: continuation))
          return nil
        }
        if let immediate {
          continuation.resume(with: immediate)
        }
      }
    } onCancel: {
      let cancelled = state.withLock { state -> Waiter? in
        guard let index = state.waiters.firstIndex(where: { $0.id == waiterID }) else {
          return nil
        }
        return state.waiters.remove(at: index)
      }
      cancelled?.continuation.resume(throwing: CancellationError())
    }
  }
}

extension LiveStreamCollector {
  /// Convenience overload for Vision live-stream callbacks delivering `(outcome, timestamp)`.
  public func record<Value: Sendable>(
    _ outcome: Result<Value, any Error>,
    timestampInMilliseconds: Int
  ) where Element == LiveStreamEvent<Value> {
    record(LiveStreamEvent(outcome: outcome, timestampInMilliseconds: timestampInMilliseconds))
  }
}
