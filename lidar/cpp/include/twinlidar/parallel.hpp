// A minimal parallel loop over index ranges (sec:language-split: per-point inner loops).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace twinlidar {

/// Calls ``body(begin, end)`` on consecutive ranges of at most ``grain`` indices covering
/// [0, n), from as many threads as the machine has cores. Which thread runs which range is
/// not deterministic, so ``body`` must write only to outputs owned by its indices (or add
/// integers atomically). The first exception thrown by ``body`` is rethrown here.
template <typename Body>
void parallel_for(std::size_t n, std::size_t grain, const Body& body) {
  const std::size_t chunk = std::max<std::size_t>(grain, 1);
  const std::size_t n_chunks = (n + chunk - 1) / chunk;
  const std::size_t n_threads =
      std::min<std::size_t>(std::max(1U, std::thread::hardware_concurrency()), n_chunks);
  if (n_threads <= 1) {
    if (n > 0) body(std::size_t{0}, n);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&]() {
    try {
      for (std::size_t c = next.fetch_add(1); c < n_chunks; c = next.fetch_add(1)) {
        body(c * chunk, std::min(n, (c + 1) * chunk));
      }
    } catch (...) {
      const std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = std::current_exception();
      next.store(n_chunks);
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(n_threads - 1);
  for (std::size_t i = 1; i < n_threads; ++i) threads.emplace_back(work);
  work();
  for (std::thread& t : threads) t.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace twinlidar
