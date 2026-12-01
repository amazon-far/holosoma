// Holosoma tracker contract support of the live WBT core: the versioned holosoma_tracker_* metadata
// (holosoma_inference/tracking/contract.py) in place of a training experiment_config, its observation
// terms, and a global tracker's root translation from a world root pose.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

#include "holosoma_cpp/holosoma_inference_core.hpp"

namespace holosoma::live {

namespace {

using json = nlohmann::json;

constexpr const char *kTrackerContractVersionKey = "holosoma_tracker_contract_version";

bool IsFinite(const float *values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

std::string Trimmed(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

template <class Metadata, std::size_t N>
bool JsonFloatArray(const Metadata &meta, const char *key, std::array<float, N> &out, std::string &error) {
  try {
    const json values = json::parse(meta.at(key));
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

template <class Metadata>
bool JsonPositiveNumber(const Metadata &meta, const char *key, double &out, std::string &error) {
  try {
    const json value = json::parse(meta.at(key));
    if (!value.is_number()) throw std::invalid_argument("not a number");
    out = value.get<double>();
  } catch (const std::exception &) {
    error = std::string("metadata ") + key + " must be a number";
    return false;
  }
  if (!std::isfinite(out) || out <= 0.0) {
    error = std::string("metadata ") + key + " must be positive and finite";
    return false;
  }
  return true;
}

// Yaw of a wxyz quaternion, computed as holosoma_inference.utils.math.quat.quat_to_rpy does, in T.
template <class T>
T QuatYaw(T w, T x, T y, T z) {
  return std::atan2(T(2) * (w * z + x * y), T(1) - T(2) * (y * y + z * z));
}

// v expressed in the frame of the wxyz orientation q, as quat_rotate_inverse computes it.
Eigen::Vector3d RotateInverse(const std::array<float, 4> &q, const Eigen::Vector3d &v) {
  const double w = q[0];
  const Eigen::Vector3d u(q[1], q[2], q[3]);
  return v * (2.0 * w * w - 1.0) - u.cross(v) * w * 2.0 + u * u.dot(v) * 2.0;
}

Eigen::Vector3d Vec3(const std::array<float, 3> &v) { return {v[0], v[1], v[2]}; }

// Rounds each component to float, as a float32 cast of a float64 intermediate does.
Eigen::Vector3d Float32(const Eigen::Vector3d &v) { return v.cast<float>().cast<double>(); }

}  // namespace

bool WbtPolicy::IsTrackerContractFile(const std::string &model_path) {
  if (!IsWbtModelFile(model_path)) return false;
  try {
    const holosoma::OnnxModel model(model_path, holosoma::Backend::kCpu, 1);
    return model.metadata().count(kTrackerContractVersionKey) != 0;
  } catch (const std::exception &) {
    return false;  // the policy that loads it reports the error
  }
}

void WbtPolicy::ClearTrackerContract() {
  has_tracker_contract_ = false;
  control_rate_hz_ = 0.0;
  tracker_kind_.clear();
  uses_root_position_ = false;
}

// The versioned tracker contract of holosoma_inference/tracking/contract.py. Per-joint values are in
// the checkpoint's dof_names order; every observation term names its kind, width and reference frames.
bool WbtPolicy::ParseTrackerContract(std::string &error) {
  const std::map<std::string, std::string> &metadata = session_->metadata();
  static const std::set<std::string> known{"holosoma_tracker_contract_version",
                                           "holosoma_tracker_kind",
                                           "holosoma_tracker_observation_layout",
                                           "holosoma_tracker_observation_clip",
                                           "holosoma_tracker_action_clip",
                                           "holosoma_tracker_history_initialization",
                                           "holosoma_tracker_anchor_body",
                                           "holosoma_tracker_reference_joint_velocity",
                                           "holosoma_tracker_control_rate_hz",
                                           "holosoma_tracker_tracking_modes",
                                           "holosoma_tracker_robot"};
  for (const auto &item : metadata) {
    if (item.first.rfind("holosoma_tracker_", 0) == 0 && known.count(item.first) == 0) {
      error = "unknown tracker contract key \"" + item.first + "\"";
      return false;
    }
  }
  const char *required[] = {"holosoma_tracker_kind",
                            "holosoma_tracker_observation_layout",
                            "holosoma_tracker_observation_clip",
                            "holosoma_tracker_action_clip",
                            "holosoma_tracker_history_initialization",
                            "holosoma_tracker_anchor_body",
                            "holosoma_tracker_reference_joint_velocity",
                            "holosoma_tracker_control_rate_hz",
                            "dof_names",
                            "kp",
                            "kd",
                            "action_scale",
                            "default_joint_pos",
                            "observation_names"};
  for (const char *key : required) {
    if (metadata.find(key) == metadata.end()) {
      error = std::string("tracker contract is missing \"") + key + "\"";
      return false;
    }
  }
  if (Trimmed(metadata.at(kTrackerContractVersionKey)) != "1") {
    error = "unsupported tracker contract version \"" + metadata.at(kTrackerContractVersionKey) + "\"; expected 1";
    return false;
  }
  const std::string kind = Trimmed(metadata.at("holosoma_tracker_kind"));
  if (kind == "local") {
    if (metadata.count("holosoma_tracker_tracking_modes") != 0) {
      error = "a local tracker does not declare tracking modes";
      return false;
    }
  } else if (kind == "global") {
    // The live core runs a global tracker in its full-body mode.
    static const std::set<std::string> known_modes{"full_body", "five_point", "three_point", "two_point"};
    const auto modes_entry = metadata.find("holosoma_tracker_tracking_modes");
    std::vector<std::string> modes;
    try {
      if (modes_entry == metadata.end()) throw std::invalid_argument("missing");
      modes = json::parse(modes_entry->second).get<std::vector<std::string>>();
    } catch (const std::exception &) {
      error = "a global tracker contract must list its tracking modes";
      return false;
    }
    const std::set<std::string> unique(modes.begin(), modes.end());
    if (modes.empty() || unique.size() != modes.size() || unique.count("full_body") == 0 ||
        !std::includes(known_modes.begin(), known_modes.end(), unique.begin(), unique.end())) {
      error = "global tracker tracking modes must be unique known modes including full_body";
      return false;
    }
  } else {
    error = "tracker kind \"" + kind + "\" is not supported by the live WBT core";
    return false;
  }
  if (Trimmed(metadata.at("holosoma_tracker_anchor_body")) != "pelvis") {
    error = "tracker anchor body must be pelvis";
    return false;
  }
  const std::string reference_velocity = Trimmed(metadata.at("holosoma_tracker_reference_joint_velocity"));
  if (reference_velocity != "forward_difference" && reference_velocity != "stored") {
    error = "tracker reference_joint_velocity must be forward_difference or stored";
    return false;
  }
  const std::string history = Trimmed(metadata.at("holosoma_tracker_history_initialization"));
  if (history == "repeat_first") {
    declared_history_ = WbtHistoryInitialization::kRepeatFirstValidObs;
  } else if (history == "zero") {
    declared_history_ = WbtHistoryInitialization::kZeroPad;
  } else {
    error = "tracker history_initialization must be repeat_first or zero";
    return false;
  }
  double observation_clip = 0.0, action_clip = 0.0;
  if (!JsonPositiveNumber(metadata, "holosoma_tracker_observation_clip", observation_clip, error) ||
      !JsonPositiveNumber(metadata, "holosoma_tracker_action_clip", action_clip, error) ||
      !JsonPositiveNumber(metadata, "holosoma_tracker_control_rate_hz", control_rate_hz_, error))
    return false;
  observation_clip_ = static_cast<float>(observation_clip);
  if (action_clip <= kWbtActionCeiling) {
    action_clip_ = static_cast<float>(action_clip);
    action_clip_source_ = "checkpoint";
  } else {
    std::ostringstream source;
    source << "ceiling; checkpoint declares " << action_clip;
    action_clip_source_ = source.str();
  }
  action_clip_min_ = -action_clip_;
  action_clip_max_ = action_clip_;

  try {
    const json names = json::parse(metadata.at("dof_names"));
    if (!names.is_array() || names.size() != kActionDim) {
      error = "metadata dof_names must contain 29 unique named joints";
      return false;
    }
    joint_names_.clear();
    std::set<std::string> unique;
    for (const json &name : names) {
      const auto text = name.get<std::string>();
      if (text.empty() || !unique.insert(text).second) {
        error = "metadata dof_names contains an empty or duplicate joint";
        return false;
      }
      joint_names_.push_back(text);
    }
  } catch (const std::exception &e) {
    error = std::string("cannot parse metadata dof_names: ") + e.what();
    return false;
  }
  if (!JsonFloatArray(metadata, "kp", kp_, error) || !JsonFloatArray(metadata, "kd", kd_, error) ||
      !JsonFloatArray(metadata, "action_scale", action_scale_, error) ||
      !JsonFloatArray(metadata, "default_joint_pos", default_dof_pos_, error))
    return false;
  for (int i = 0; i < kActionDim; ++i) {
    if (kp_[i] < 0.0f || kd_[i] < 0.0f || action_scale_[i] < 0.0f) {
      error = "tracker kp, kd and action_scale must be non-negative";
      return false;
    }
  }

  json layout;
  std::vector<std::string> observation_names;
  try {
    layout = json::parse(metadata.at("holosoma_tracker_observation_layout"));
    observation_names = json::parse(metadata.at("observation_names")).get<std::vector<std::string>>();
  } catch (const std::exception &e) {
    error = std::string("cannot parse the tracker observation layout: ") + e.what();
    return false;
  }
  if (!layout.is_array() || layout.empty()) {
    error = "tracker observation layout must be a non-empty list of groups";
    return false;
  }
  static const std::map<std::string, std::pair<TermKind, int>> kinds{
      {"projected_gravity", {TermKind::kProjectedGravity, 3}},
      {"base_ang_vel", {TermKind::kBaseAngVel, 3}},
      {"joint_pos", {TermKind::kDofPos, kActionDim}},
      {"joint_vel", {TermKind::kDofVel, kActionDim}},
      {"last_action", {TermKind::kActions, kActionDim}},
      {"ref_joint_pos", {TermKind::kJointPosFuture, kActionDim}},
      {"ref_joint_vel", {TermKind::kJointVelFuture, kActionDim}},
      {"ref_anchor_ori_6d", {TermKind::kFutureRefOri, 6}},
      {"zeros", {TermKind::kZeroBlock, 0}},
      {"constant", {TermKind::kConstant, 0}},
      {"base_lin_vel", {TermKind::kBaseLinVel, 3}},
      {"ref_joint_pos_vel", {TermKind::kJointPosVelFuture, 2 * kActionDim}},
      {"ref_anchor_pos_delta", {TermKind::kAnchorPosDelta, 3}},
      // Keypoint targets (6 bodies) are inactive in the full-body mode; the encoder selects it.
      {"keypoint_poses", {TermKind::kZeroBlock, 54}},
      {"keypoint_masks", {TermKind::kZeroBlock, 6}},
      {"encoder_select", {TermKind::kConstant, 2}},
      {"pose_validity", {TermKind::kPoseValidity, 1}}};
  // Reference kinds read the clip at the listed frames; global kinds need a global tracker.
  static const std::set<std::string> reference_kinds{"ref_joint_pos",     "ref_joint_vel",        "ref_joint_pos_vel",
                                                     "ref_anchor_ori_6d", "ref_anchor_pos_delta", "keypoint_poses",
                                                     "keypoint_masks"};
  static const std::set<std::string> global_kinds{"base_lin_vel",   "ref_anchor_pos_delta", "keypoint_poses",
                                                  "keypoint_masks", "encoder_select",       "pose_validity"};
  static const std::set<std::string> term_fields{"name", "kind", "dim", "scale", "frames", "value"};
  tracker_kind_ = kind;
  terms_.clear();
  trained_lookahead_offsets_.clear();
  motion_command_dim_ = 0;
  std::set<std::string> group_names, term_names;
  std::vector<std::string> layout_names;
  int expected_obs_dim = 0;
  try {
    for (const json &group : layout) {
      if (!group.is_object() || group.size() != 3 || !group.contains("name") || !group.contains("history_length") ||
          !group.contains("terms")) {
        error = "tracker observation group must have exactly name, history_length and terms";
        return false;
      }
      const auto group_name = group.at("name").get<std::string>();
      const json &history_length = group.at("history_length");
      if (group_name.empty() || !group_names.insert(group_name).second || !history_length.is_number_integer() ||
          history_length.get<int>() < 1 || !group.at("terms").is_array() || group.at("terms").empty()) {
        error = "tracker observation group \"" + group_name + "\" is malformed";
        return false;
      }
      for (const json &raw : group.at("terms")) {
        if (!raw.is_object()) {
          error = "tracker observation term must be an object";
          return false;
        }
        for (auto it = raw.begin(); it != raw.end(); ++it) {
          if (term_fields.count(it.key()) == 0) {
            error = "tracker observation term has unknown field \"" + it.key() + "\"";
            return false;
          }
        }
        Term term;
        term.name = raw.at("name").get<std::string>();
        const auto term_kind = raw.at("kind").get<std::string>();
        const json &dim = raw.at("dim");
        const auto found = kinds.find(term_kind);
        if (term.name.empty() || !term_names.insert(term.name).second) {
          error = "tracker observation term names must be unique and non-empty";
          return false;
        }
        if (found == kinds.end()) {
          error = "tracker observation term \"" + term.name + "\" has kind \"" + term_kind +
                  "\", which the live WBT core does not support";
          return false;
        }
        if (kind != "global" && global_kinds.count(term_kind) != 0) {
          error = "tracker observation term \"" + term.name + "\" (" + term_kind + ") needs a global tracker";
          return false;
        }
        if (!dim.is_number_integer() || dim.get<int>() < 1) {
          error = "tracker observation term \"" + term.name + "\" must declare a positive integer dim";
          return false;
        }
        term.kind = found->second.first;
        term.dim = dim.get<int>();
        term.history_length = history_length.get<int>();
        term.scale = raw.value("scale", 1.0f);
        if (!raw.value("scale", json(1.0)).is_number() || !std::isfinite(term.scale)) {
          error = "tracker observation term \"" + term.name + "\" has an invalid scale";
          return false;
        }
        const bool reference = reference_kinds.count(term_kind) != 0;
        int width = found->second.second;
        if (reference) {
          std::vector<int> frames;
          const json &raw_frames = raw.value("frames", json());
          if (!raw_frames.is_array() || raw_frames.empty()) {
            error = "tracker reference term \"" + term.name + "\" needs a non-empty frames list";
            return false;
          }
          for (const json &frame : raw_frames) {
            if (!frame.is_number_integer() || frame.get<int>() < 0 ||
                (!frames.empty() && frame.get<int>() <= frames.back())) {
              error = "tracker reference term \"" + term.name + "\" frames must be increasing non-negative integers";
              return false;
            }
            frames.push_back(frame.get<int>());
          }
          if (!trained_lookahead_offsets_.empty() && trained_lookahead_offsets_ != frames) {
            error = "tracker reference terms must share one frames list";
            return false;
          }
          trained_lookahead_offsets_ = frames;
          width *= static_cast<int>(frames.size());
        } else if (raw.contains("frames")) {
          error = "tracker observation term \"" + term.name + "\" does not take frames";
          return false;
        }
        if (term_kind == "constant") {
          const json &value = raw.value("value", json());
          if (!value.is_array() || value.empty()) {
            error = "tracker constant term \"" + term.name + "\" needs a non-empty value list";
            return false;
          }
          for (const json &v : value) {
            if (!v.is_number() || !std::isfinite(v.get<float>())) {
              error = "tracker constant term \"" + term.name + "\" has a non-finite value";
              return false;
            }
            term.value.push_back(v.get<float>());
          }
          width = static_cast<int>(term.value.size());
        } else if (raw.contains("value")) {
          error = "tracker observation term \"" + term.name + "\" does not take a value";
          return false;
        }
        if (term_kind == "encoder_select") term.value = {1.0f, 0.0f};
        if (term_kind == "zeros") width = term.dim;
        if (term.kind == TermKind::kAnchorPosDelta) uses_root_position_ = true;
        if (term.dim != width) {
          error = "tracker observation term \"" + term.name + "\" declares dim " + std::to_string(term.dim) +
                  ", expected " + std::to_string(width);
          return false;
        }
        expected_obs_dim += term.dim * term.history_length;
        layout_names.push_back(term.name);
        terms_.push_back(std::move(term));
      }
    }
  } catch (const std::exception &e) {
    error = std::string("cannot parse the tracker observation layout: ") + e.what();
    return false;
  }
  if (observation_names != layout_names) {
    error = "metadata observation_names do not match the tracker observation layout";
    return false;
  }
  if (trained_lookahead_offsets_.empty()) {
    error = "tracker observation layout has no reference term";
    return false;
  }
  // The declared history initialization is part of the trained observation; never override it.
  if (*declared_history_ != history_initialization_) {
    error = std::string("the tracker contract declares ") + ToString(*declared_history_) +
            " history initialization, but the runtime asks for " + ToString(history_initialization_) +
            "; set the runtime history initialization (task.wbt_history_initialization) to " +
            ToString(*declared_history_);
    return false;
  }
  obs_input_.assign(static_cast<std::size_t>(expected_obs_dim), 0.0f);
  has_tracker_contract_ = true;
  std::cout << "[WbtPolicy] " << session_->path() << ": " << kind << " tracker contract v1" << std::endl;
  return true;
}

bool WbtPolicy::BuildTrackerTermValue(const Term &term, const RobotObservation &obs,
                                      const WbtReferenceSequence &reference, std::vector<float> &value) const {
  switch (term.kind) {
    case TermKind::kJointPosVelFuture: {
      if (static_cast<int>(reference.lookahead.size()) != LookaheadSlots()) return false;
      std::size_t offset = 0;
      for (const auto &frame : reference.lookahead) {
        std::copy(frame.dof_pos.begin(), frame.dof_pos.end(), value.begin() + static_cast<std::ptrdiff_t>(offset));
        offset += kActionDim;
      }
      for (const auto &frame : reference.lookahead) {
        std::copy(frame.dof_vel.begin(), frame.dof_vel.end(), value.begin() + static_cast<std::ptrdiff_t>(offset));
        offset += kActionDim;
      }
      break;
    }
    case TermKind::kAnchorPosDelta: {
      if (static_cast<int>(reference.lookahead.size()) != LookaheadSlots()) return false;
      if (!obs.base_pos_w || !alignment_initialized_) break;  // no world root pose: zero
      const Eigen::Vector3d root = Vec3(*obs.base_pos_w);
      std::size_t offset = 0;
      for (const auto &frame : reference.lookahead) {
        const Eigen::Vector3d target = Float32(alignment_rotation_ * Vec3(frame.root_pos_w) + alignment_translation_);
        const Eigen::Vector3d local = RotateInverse(obs.root_quat_wxyz, Float32(target - root));
        for (int axis = 0; axis < 3; ++axis) value[offset++] = static_cast<float>(local[axis]);
      }
      break;
    }
    case TermKind::kBaseLinVel:
      if (obs.base_lin_vel_w) {
        const Eigen::Vector3d local = RotateInverse(obs.root_quat_wxyz, Vec3(*obs.base_lin_vel_w));
        for (int axis = 0; axis < 3; ++axis) value[static_cast<std::size_t>(axis)] = static_cast<float>(local[axis]);
      }
      break;
    case TermKind::kPoseValidity:
      value[0] = obs.base_pos_w ? 1.0f : 0.0f;
      break;
    case TermKind::kConstant:
      std::copy(term.value.begin(), term.value.end(), value.begin());
      break;
    default:
      return false;
  }
  return true;
}

bool WbtPolicy::TrackerRootPoseFinite(const RobotObservation &obs, const WbtReferenceSequence &reference) const {
  for (const WbtReferenceFrame &frame : reference.lookahead) {
    if (!IsFinite(frame.root_pos_w.data(), frame.root_pos_w.size())) return false;
  }
  return (!obs.base_pos_w || IsFinite(obs.base_pos_w->data(), 3)) &&
         (!obs.base_lin_vel_w || IsFinite(obs.base_lin_vel_w->data(), 3)) &&
         IsFinite(reference.current.root_pos_w.data(), reference.current.root_pos_w.size());
}

void WbtPolicy::AlignReferenceRoot(const RobotObservation &obs, const WbtReferenceSequence &reference) {
  if (!obs.base_pos_w || alignment_initialized_) return;
  // Map the reference's current root onto the robot's: yaw, then translation.
  const auto &rq = obs.root_quat_wxyz;
  const auto &mq = reference.current.root_quat_wxyz;
  const double yaw = QuatYaw<double>(rq[0], rq[1], rq[2], rq[3]) - QuatYaw<float>(mq[0], mq[1], mq[2], mq[3]);
  const double c = std::cos(yaw), s = std::sin(yaw);
  alignment_rotation_ << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0;
  alignment_translation_ = Vec3(*obs.base_pos_w) - alignment_rotation_ * Vec3(reference.current.root_pos_w);
  alignment_initialized_ = true;
}

}  // namespace holosoma::live
