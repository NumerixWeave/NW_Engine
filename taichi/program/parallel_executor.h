// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "taichi/common/core.h"

namespace taichi::lang {
class ParallelExecutor {
 public:
  using TaskType = std::function<void()>;

  // Tasks of one caller. Several threads can share the executor, each with a
  // group of its own, and an error reaches the caller whose task failed. The
  // tasks may refer to data that outlives the group: no task of it runs after
  // wait() or the destructor returns. A task must not wait for a group of the
  // executor that runs it: the wait holds a worker thread, and the group cannot
  // finish when every worker waits.
  class TaskGroup {
   public:
    explicit TaskGroup(ParallelExecutor &executor) : executor_(executor) {
    }
    // Waits for the tasks and drops an error that wait() has not reported.
    ~TaskGroup();

    TaskGroup(const TaskGroup &) = delete;
    TaskGroup &operator=(const TaskGroup &) = delete;

    // Without threads, runs |func| at once and lets its exception through.
    void enqueue(const TaskType &func);

    // Blocks until every task of the group has finished, then rethrows the
    // first exception that one of them threw, once. After an exception, tasks
    // of the group that have not started are skipped.
    void wait();

   private:
    friend class ParallelExecutor;

    ParallelExecutor &executor_;
    // Both guarded by |executor_.mut_|
    int num_pending_{0};
    std::exception_ptr error_;
  };

  explicit ParallelExecutor(const std::string &name, int num_threads);
  // Finishes all tasks. Does not throw: an error that no flush() has reported
  // is dropped with a warning.
  ~ParallelExecutor();

  // Adds a task that belongs to no TaskGroup.
  void enqueue(const TaskType &func);

  // Blocks until no task is queued or running, those of all groups included.
  // Then rethrows the first exception of a task that belongs to no group, as
  // TaskGroup::wait() does. One of several concurrent callers receives it.
  void flush();

  int get_num_threads() {
    return num_threads_;
  }

 private:
  enum class ExecutorStatus {
    uninitialized,
    initialized,
    finalized,
  };

  struct Task {
    TaskType func;
    TaskGroup *group;
  };

  void worker_loop();

  void enqueue(const TaskType &func, TaskGroup *group);

  // Must be called while holding |mut|.
  bool flush_cv_cond();

  std::string name_;
  int num_threads_;
  std::atomic<int> thread_counter_{0};
  std::mutex mut_;

  // All guarded by |mut|
  ExecutorStatus status_;
  std::vector<std::thread> threads_;
  std::deque<Task> task_queue_;
  int running_threads_;

  // Used to signal the workers that they can start polling from |task_queue|.
  std::condition_variable init_cv_;
  // Used by |this| to instruct the worker thread that there is an event:
  // * task being enqueued
  // * shutting down
  std::condition_variable worker_cv_;
  // Used by a worker thread to unblock the callers that wait for a flush or
  // for a group.
  std::condition_variable flush_cv_;

  // The tasks that enqueue() of the executor added.
  TaskGroup ungrouped_{*this};
};
}  // namespace taichi::lang
