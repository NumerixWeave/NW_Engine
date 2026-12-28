// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

// Exceptions of tasks that run in the worker threads of an executor.

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "taichi/program/parallel_executor.h"

namespace taichi::lang {

using TaskGroup = ParallelExecutor::TaskGroup;

TEST(ParallelExecutor, FlushRethrowsOnce) {
  ParallelExecutor executor("test", 2);
  // TI_ERROR throws a string.
  executor.enqueue([] { throw std::string("failed"); });
  EXPECT_THROW(executor.flush(), std::string);
  EXPECT_NO_THROW(executor.flush());

  std::atomic<int> count{0};
  for (int i = 0; i < 10; i++) {
    executor.enqueue([&] { count++; });
  }
  EXPECT_NO_THROW(executor.flush());
  EXPECT_EQ(count, 10);
}

TEST(ParallelExecutor, KeepsTheTypeOfTheException) {
  struct Unusual {
    int value;
  };
  ParallelExecutor executor("test", 1);
  TaskGroup group(executor);
  group.enqueue([] { throw std::out_of_range("range"); });
  EXPECT_THROW(group.wait(), std::out_of_range);
  group.enqueue([] { throw Unusual{7}; });
  try {
    group.wait();
    FAIL();
  } catch (const Unusual &e) {
    EXPECT_EQ(e.value, 7);
  }
}

TEST(ParallelExecutor, SkipsTheRestOfAFailedGroup) {
  ParallelExecutor executor("test", 1);
  TaskGroup group(executor);
  int count = 0;
  group.enqueue([] { throw std::string("first"); });
  for (int i = 0; i < 10; i++) {
    group.enqueue([&] {
      count++;
      throw std::string("later");
    });
  }
  try {
    group.wait();
    FAIL();
  } catch (const std::string &e) {
    EXPECT_EQ(e, "first");
  }
  EXPECT_EQ(count, 0);
  group.enqueue([&] { count++; });
  EXPECT_NO_THROW(group.wait());
  EXPECT_EQ(count, 1);
}

TEST(ParallelExecutor, NoTaskOutlivesItsGroup) {
  ParallelExecutor executor("test", 4);
  std::atomic<int> running{0};
  for (int round = 0; round < 20; round++) {
    bool caught = false;
    try {
      TaskGroup group(executor);
      for (int i = 0; i < 8; i++) {
        group.enqueue([&running, i] {
          running++;
          if (i == 0) {
            running--;
            throw std::string("failed");
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          running--;
        });
      }
      // The caller can also leave by an exception of its own.
      if (round % 2 == 0) {
        throw std::string("caller");
      }
      group.wait();
    } catch (const std::string &) {
      caught = true;
      EXPECT_EQ(running, 0);
    }
    EXPECT_TRUE(caught);
  }
}

TEST(ParallelExecutor, ErrorReachesTheCallerWhoseTaskFailed) {
  ParallelExecutor executor("test", 3);
  constexpr int num_callers = 6;
  std::atomic<int> wrong{0};
  std::vector<std::thread> callers;
  for (int caller = 0; caller < num_callers; caller++) {
    callers.emplace_back([&, caller] {
      const bool fails = caller % 2 == 0;
      for (int round = 0; round < 100; round++) {
        std::string error;
        std::atomic<int> finished{0};
        try {
          TaskGroup group(executor);
          for (int i = 0; i < 4; i++) {
            group.enqueue([&, i] {
              if (fails && i == 2) {
                throw std::to_string(caller);
              }
              finished++;
            });
          }
          group.wait();
        } catch (const std::string &e) {
          error = e;
        }
        if (error != (fails ? std::to_string(caller) : "") ||
            (!fails && finished != 4)) {
          wrong++;
        }
      }
    });
  }
  for (auto &thread : callers) {
    thread.join();
  }
  EXPECT_EQ(wrong, 0);
  EXPECT_NO_THROW(executor.flush());
}

TEST(ParallelExecutor, ConcurrentFlushesAllReturn) {
  ParallelExecutor executor("test", 2);
  for (int round = 0; round < 50; round++) {
    std::atomic<int> errors{0};
    executor.enqueue([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      throw std::string("failed");
    });
    std::vector<std::thread> callers;
    for (int i = 0; i < 4; i++) {
      callers.emplace_back([&] {
        try {
          executor.flush();
        } catch (const std::string &) {
          errors++;
        }
      });
    }
    for (auto &thread : callers) {
      thread.join();
    }
    EXPECT_EQ(errors, 1);
  }
}

TEST(ParallelExecutor, DestructorDropsAnErrorNobodyAskedFor) {
  std::atomic<int> count{0};
  {
    ParallelExecutor executor("test", 2);
    executor.enqueue([] { throw std::string("failed"); });
    TaskGroup group(executor);
    group.enqueue([&] { count++; });
    group.enqueue([] { throw std::string("failed"); });
  }
  EXPECT_EQ(count, 1);
}

TEST(ParallelExecutor, WithoutThreadsTheTaskThrowsAtOnce) {
  ParallelExecutor executor("test", 0);
  EXPECT_THROW(executor.enqueue([] { throw std::string("failed"); }),
               std::string);
  EXPECT_NO_THROW(executor.flush());
  TaskGroup group(executor);
  EXPECT_THROW(group.enqueue([] { throw std::string("failed"); }), std::string);
  EXPECT_NO_THROW(group.wait());
}

}  // namespace taichi::lang
