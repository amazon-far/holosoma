// Metadata steps shared by the live WBT core's two checkpoint paths: experiment_config (ParseMetadata)
// and the Holosoma tracker contract (ParseTrackerContract).
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "holosoma_cpp/holosoma_inference_core.hpp"

namespace holosoma::live::detail {

using Metadata = std::unordered_map<std::string, std::string>;

// Its presence marks a Holosoma tracker contract (tracker_contract.cpp) in place of experiment_config.
inline constexpr const char *kTrackerContractVersionKey = "holosoma_tracker_contract_version";

inline bool IsFinite(const float *values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

inline bool IsFinite(const std::vector<float> &values) { return IsFinite(values.data(), values.size()); }

template <std::size_t N>
bool JsonFloatArray(const Metadata &meta, const char *key, std::array<float, N> &out, std::string &error) {
  try {
    const nlohmann::json values = nlohmann::json::parse(meta.at(key));
    if (!values.is_array() || values.size() != N) {
      error = std::string("metadata ") + key + " must contain " + std::to_string(N) + " numbers";
      return false;
    }
    for (std::size_t i = 0; i < N; ++i) out[i] = values.at(i).get<float>();
  } catch (const std::exception &e) {
    error = std::string("cannot parse metadata ") + key + ": " + e.what();
    return false;
  }
  if (!IsFinite(out.data(), out.size())) {
    error = std::string("metadata ") + key + " contains a non-finite value";
    return false;
  }
  return true;
}

// metadata dof_names: kActionDim unique, non-empty joint names.
inline bool ParseDofNames(const Metadata &meta, std::vector<std::string> &names, std::string &error) {
  try {
    const nlohmann::json values = nlohmann::json::parse(meta.at("dof_names"));
    if (!values.is_array() || values.size() != kActionDim) {
      error = "metadata dof_names must contain 29 unique named joints";
      return false;
    }
    names.clear();
    std::set<std::string> unique;
    for (int i = 0; i < kActionDim; ++i) {
      const auto name = values.at(i).get<std::string>();
      if (name.empty() || !unique.insert(name).second) {
        error = "metadata dof_names contains an empty or duplicate joint at index " + std::to_string(i);
        return false;
      }
      names.push_back(name);
    }
  } catch (const std::exception &e) {
    error = std::string("cannot parse metadata dof_names: ") + e.what();
    return false;
  }
  return true;
}

// Exports spell the two history modes "repeat_first" and "zero".
inline bool ParseDeclaredHistory(const std::string &text, WbtHistoryInitialization &mode) {
  if (text == "repeat_first") {
    mode = WbtHistoryInitialization::kRepeatFirstValidObs;
  } else if (text == "zero") {
    mode = WbtHistoryInitialization::kZeroPad;
  } else {
    return false;
  }
  return true;
}

// A declared raw-action clip within kWbtActionCeiling applies; a looser one is capped at the ceiling.
inline void ApplyDeclaredActionClip(float declared, float &clip, std::string &source) {
  std::ostringstream text;
  if (declared <= kWbtActionCeiling) {
    clip = declared;
    text << "checkpoint";
  } else {
    text << "ceiling; checkpoint declares " << declared;
  }
  source = text.str();
}

}  // namespace holosoma::live::detail
