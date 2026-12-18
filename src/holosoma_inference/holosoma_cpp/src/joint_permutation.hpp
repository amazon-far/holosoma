// Matching a checkpoint's joint names to the runtime's joint order (internal).
#pragma once

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace holosoma::detail {

// Model-slot -> runtime index (real_to_model) and its inverse, from model joint
// names that must name every runtime joint exactly once.
inline void JointPermutation(const std::vector<std::string> &names, const std::vector<std::string> &runtime,
                             std::vector<int> &real_to_model, std::vector<int> &model_to_real) {
  const size_t n = runtime.size();
  const std::set<std::string> unique(names.begin(), names.end());
  if (names.size() != n || unique.size() != n || unique != std::set<std::string>(runtime.begin(), runtime.end()))
    throw std::runtime_error("must name every runtime joint exactly once");
  real_to_model.clear();
  model_to_real.assign(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const int real = static_cast<int>(std::find(runtime.begin(), runtime.end(), names[i]) - runtime.begin());
    real_to_model.push_back(real);
    model_to_real[static_cast<size_t>(real)] = static_cast<int>(i);
  }
}

}  // namespace holosoma::detail
