// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include <taichi/system/timeline.h>
#include "taichi/program/parallel_executor.h"

namespace taichi::lang {

ParallelExecutor::TaskGroup::~TaskGroup() {
  std::unique_lock<std::mutex> lock(executor_.mut_);
  executor_.flush_cv_.wait(lock, [this] { return num_pending_ == 0; });
}

void ParallelExecutor::TaskGroup::enqueue(const TaskType &func) {
  executor_.enqueue(func, this);
}

void ParallelExecutor::TaskGroup::wait() {
  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lock(executor_.mut_);
    executor_.flush_cv_.wait(lock, [this] { return num_pending_ == 0; });
    std::swap(error, error_);
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

ParallelExecutor::ParallelExecutor(const std::string &name, int num_threads)
    : name_(name),
      num_threads_(num_threads),
      status_(ExecutorStatus::uninitialized),
      running_threads_(0) {
  if (num_threads <= 0) {
    return;
  }
  {
    auto _ = std::lock_guard<std::mutex>(mut_);

    for (int i = 0; i < num_threads; i++) {
      threads_.emplace_back([this]() { this->worker_loop(); });
    }

    status_ = ExecutorStatus::initialized;
  }
  init_cv_.notify_all();
}

ParallelExecutor::~ParallelExecutor() {
  // TODO: We should have a new ExecutorStatus, e.g. shutting_down, to prevent
  // new tasks from being enqueued during shut down.
  if (num_threads_ <= 0) {
    return;
  }
  bool has_error;
  {
    std::unique_lock<std::mutex> lock(mut_);
    flush_cv_.wait(lock, [this] { return flush_cv_cond(); });
    has_error = ungrouped_.error_ != nullptr;
    ungrouped_.error_ = nullptr;
    status_ = ExecutorStatus::finalized;
  }
  if (has_error) {
    TI_WARN("A task of the executor {} failed, and nobody asked for its error.",
            name_);
  }
  // Signal the workers that they need to shutdown.
  worker_cv_.notify_all();
  for (auto &th : threads_) {
    th.join();
  }
}

void ParallelExecutor::enqueue(const TaskType &func) {
  enqueue(func, &ungrouped_);
}

void ParallelExecutor::enqueue(const TaskType &func, TaskGroup *group) {
  if (num_threads_ <= 0) {
    func();
    return;
  }
  {
    std::lock_guard<std::mutex> _(mut_);
    task_queue_.push_back({func, group});
    group->num_pending_++;
  }
  worker_cv_.notify_all();
}

void ParallelExecutor::flush() {
  if (num_threads_ <= 0) {
    return;
  }
  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lock(mut_);
    flush_cv_.wait(lock, [this] { return flush_cv_cond(); });
    std::swap(error, ungrouped_.error_);
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

bool ParallelExecutor::flush_cv_cond() {
  return (task_queue_.empty() && running_threads_ == 0);
}

void ParallelExecutor::worker_loop() {
  TI_DEBUG("Starting worker thread.");
  auto thread_id = thread_counter_++;

  std::string thread_name = name_;
  if (num_threads_ != 1)
    thread_name += fmt::format("_{}", thread_id);
  Timeline::get_this_thread_instance().set_name(thread_name);

  {
    std::unique_lock<std::mutex> lock(mut_);
    while (status_ == ExecutorStatus::uninitialized) {
      init_cv_.wait(lock);
    }
  }

  TI_DEBUG("Worker thread initialized and running.");
  bool done = false;
  while (!done) {
    bool notify_flush_cv = false;
    {
      std::unique_lock<std::mutex> lock(mut_);
      while (task_queue_.empty() && status_ == ExecutorStatus::initialized) {
        worker_cv_.wait(lock);
      }
      // So long as |task_queue| is not empty, we keep running.
      if (!task_queue_.empty()) {
        auto task = std::move(task_queue_.front());
        running_threads_++;
        task_queue_.pop_front();
        const bool skip = task.group->error_ != nullptr;
        lock.unlock();

        // An exception must not leave this thread, which would end the
        // process. It is kept for the thread that waits for the group.
        std::exception_ptr error;
        if (!skip) {
          try {
            task.func();
          } catch (...) {
            error = std::current_exception();
          }
        }
        // What the task holds may refer to the caller, which can leave as
        // soon as the task is counted as finished.
        task.func = nullptr;

        lock.lock();
        running_threads_--;
        if (error && !task.group->error_) {
          task.group->error_ = std::move(error);
        }
        task.group->num_pending_--;
        notify_flush_cv = task.group->num_pending_ == 0;
      }
      notify_flush_cv |= flush_cv_cond();
      if (status_ == ExecutorStatus::finalized && task_queue_.empty()) {
        done = true;
      }
    }
    if (notify_flush_cv) {
      // It is fine to notify |flush_cv_| while nobody is waiting on it. The
      // threads waiting on it wait for different groups.
      flush_cv_.notify_all();
    }
  }
}
}  // namespace taichi::lang
