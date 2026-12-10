// Holosoma tracker contract support of the live WBT core: the versioned holosoma_tracker_* metadata in place
// of a training experiment_config, its observation terms, and a global tracker's root translation from a
// world root pose.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

#include "holosoma_cpp/holosoma_inference_core.hpp"
#include "holosoma_cpp/math.hpp"
#include "live_metadata.hpp"

namespace holosoma::live {

namespace {

using detail::IsFinite;
using detail::JsonFloatArray;
using detail::kTrackerContractVersionKey;
using detail::Metadata;
using json = nlohmann::json;

std::string Trimmed(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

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

// v expressed in the frame of the wxyz orientation q.
Eigen::Vector3d RotateInverse(const std::array<float, 4> &q, const Eigen::Vector3d &v) {
  const holosoma::math::Vec3 out = holosoma::math::quat_rotate_inverse({q[0], q[1], q[2], q[3]}, {v[0], v[1], v[2]});
  return {out[0], out[1], out[2]};
}

Eigen::Vector3d Vec3(const std::array<float, 3> &v) { return {v[0], v[1], v[2]}; }

// Rounds each component to float, as a float32 cast of a float64 intermediate does.
Eigen::Vector3d Float32(const Eigen::Vector3d &v) { return v.cast<float>().cast<double>(); }

// Kinds of earlier exports, as the generic kinds they amount to in the full-body mode the core runs: the
// inactive keypoint targets are zeros of their declared width and the encoder selector is the constant [1, 0].
json GenericTerm(const json &term) {
  const json kind = term.contains("kind") ? term.at("kind") : json();
  json generic = term;
  if (kind == "keypoint_poses" || kind == "keypoint_masks") {
    generic["kind"] = "zeros";
    generic.erase("frames");
  } else if (kind == "encoder_select" && !term.contains("value")) {
    generic["kind"] = "constant";
    generic["value"] = {1.0, 0.0};
  }
  return generic;
}

// Reads protobuf fields up to the next length-delimited one and returns its number and size; false at the
// end of the message. Fields of the other wire types are skipped.
bool NextLengthDelimited(std::istream &in, std::uint64_t &field, std::uint64_t &size) {
  const auto varint = [&in]() {
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
      const int byte = in.get();
      if (byte == std::char_traits<char>::eof()) throw std::runtime_error("truncated protobuf");
      value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) return value;
    }
    throw std::runtime_error("malformed protobuf");
  };
  const auto skip = [&in](std::streamsize count) {
    if (in.ignore(count).gcount() != count) throw std::runtime_error("truncated protobuf");
  };
  while (in.peek() != std::char_traits<char>::eof()) {
    const std::uint64_t tag = varint();
    field = tag >> 3;
    switch (tag & 7) {
      case 0:
        varint();
        break;
      case 1:
        skip(8);
        break;
      case 2:
        size = varint();
        return true;
      case 5:
        skip(4);
        break;
      default:
        throw std::runtime_error("not a protobuf message");
    }
  }
  return false;
}

// Whether an ONNX file's metadata_props (ModelProto field 14, StringStringEntryProto key = field 1) name
// `key`, read from the protobuf without loading the graph into an inference session.
bool OnnxMetadataHasKey(const std::string &path, const std::string &key) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open the file");
  const std::uint64_t file_size = std::filesystem::file_size(path);
  std::uint64_t field = 0, size = 0;
  while (NextLengthDelimited(in, field, size)) {
    if (static_cast<std::uint64_t>(in.tellg()) + size > file_size) throw std::runtime_error("truncated protobuf");
    if (field != 14) {
      in.seekg(static_cast<std::streamoff>(size), std::ios::cur);
      continue;
    }
    std::string bytes(size, '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(size));
    std::istringstream entry(bytes);
    while (NextLengthDelimited(entry, field, size)) {
      std::string text(size, '\0');
      if (!entry.read(text.data(), static_cast<std::streamsize>(size))) throw std::runtime_error("truncated protobuf");
      if (field == 1 && text == key) return true;
    }
  }
  return false;
}

}  // namespace

bool WbtPolicy::IsTrackerContractFile(const std::string &model_path) {
  if (!IsWbtModelFile(model_path)) return false;
  try {
    return OnnxMetadataHasKey(model_path, kTrackerContractVersionKey);
  } catch (const std::exception &e) {
    throw std::runtime_error("cannot read the ONNX metadata of " + model_path + ": " + e.what());
  }
}

void WbtPolicy::ClearTrackerContract() {
  has_tracker_contract_ = false;
  control_rate_hz_ = 0.0;
  tracker_kind_.clear();
  reference_joint_velocity_.clear();
  uses_root_position_ = false;
  uses_pose_validity_ = false;
}

// The versioned tracker contract (holosoma_tracker_* keys). Per-joint values are in the checkpoint's
// dof_names order; every observation term names its kind, width and reference frames.
bool WbtPolicy::ParseTrackerContract(const std::unordered_map<std::string, std::string> &metadata, std::string &error) {
  static const std::vector<std::string> contract_keys{"holosoma_tracker_kind",
                                                      "holosoma_tracker_observation_layout",
                                                      "holosoma_tracker_observation_clip",
                                                      "holosoma_tracker_action_clip",
                                                      "holosoma_tracker_history_initialization",
                                                      "holosoma_tracker_anchor_body",
                                                      "holosoma_tracker_reference_joint_velocity",
                                                      "holosoma_tracker_control_rate_hz"};
  // Optional, for tools, and unused by the core: a global tracker's modes and a robot label.
  static const std::set<std::string> optional_keys{kTrackerContractVersionKey, "holosoma_tracker_tracking_modes",
                                                   "holosoma_tracker_robot"};
  for (const auto &item : metadata) {
    if (item.first.rfind("holosoma_tracker_", 0) == 0 && optional_keys.count(item.first) == 0 &&
        std::find(contract_keys.begin(), contract_keys.end(), item.first) == contract_keys.end()) {
      error = "unknown tracker contract key \"" + item.first + "\"";
      return false;
    }
  }
  std::vector<std::string> required = contract_keys;
  required.insert(required.end(), {"dof_names", "kp", "kd", "action_scale", "default_joint_pos", "observation_names"});
  for (const std::string &key : required) {
    if (metadata.find(key) == metadata.end()) {
      error = "tracker contract is missing \"" + key + "\"";
      return false;
    }
  }
  if (Trimmed(metadata.at(kTrackerContractVersionKey)) != "1") {
    error = "unsupported tracker contract version \"" + metadata.at(kTrackerContractVersionKey) + "\"; expected 1";
    return false;
  }
  const std::string kind = Trimmed(metadata.at("holosoma_tracker_kind"));
  if (kind != "local" && kind != "global") {
    error = "tracker kind \"" + kind + "\" is not supported by the live WBT core";
    return false;
  }
  if (Trimmed(metadata.at("holosoma_tracker_anchor_body")) != "pelvis") {
    error = "tracker anchor body must be pelvis";
    return false;
  }
  reference_joint_velocity_ = Trimmed(metadata.at("holosoma_tracker_reference_joint_velocity"));
  if (reference_joint_velocity_ != "forward_difference" && reference_joint_velocity_ != "stored") {
    error = "tracker reference_joint_velocity must be forward_difference or stored";
    return false;
  }
  WbtHistoryInitialization declared;
  if (!detail::ParseDeclaredHistory(Trimmed(metadata.at("holosoma_tracker_history_initialization")), declared)) {
    error = "tracker history_initialization must be repeat_first or zero";
    return false;
  }
  declared_history_ = declared;
  double observation_clip = 0.0, action_clip = 0.0;
  if (!JsonPositiveNumber(metadata, "holosoma_tracker_observation_clip", observation_clip, error) ||
      !JsonPositiveNumber(metadata, "holosoma_tracker_action_clip", action_clip, error) ||
      !JsonPositiveNumber(metadata, "holosoma_tracker_control_rate_hz", control_rate_hz_, error))
    return false;
  observation_clip_ = static_cast<float>(observation_clip);
  detail::ApplyDeclaredActionClip(static_cast<float>(action_clip), action_clip_, action_clip_source_);
  action_clip_min_ = -action_clip_;
  action_clip_max_ = action_clip_;

  if (!detail::ParseDofNames(metadata, joint_names_, error)) return false;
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
      {"pose_validity", {TermKind::kPoseValidity, 1}}};
  // Reference kinds read the clip at the listed frames; global kinds need a global tracker.
  static const std::set<std::string> reference_kinds{"ref_joint_pos", "ref_joint_vel", "ref_joint_pos_vel",
                                                     "ref_anchor_ori_6d", "ref_anchor_pos_delta"};
  static const std::set<std::string> global_kinds{"base_lin_vel", "ref_anchor_pos_delta", "pose_validity"};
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
      for (const json &declared : group.at("terms")) {
        if (!declared.is_object()) {
          error = "tracker observation term must be an object";
          return false;
        }
        const json raw = GenericTerm(declared);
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
        if (term.kind == TermKind::kZeroBlock) width = term.dim;
        if (term.kind == TermKind::kAnchorPosDelta) uses_root_position_ = true;
        if (term.kind == TermKind::kPoseValidity) uses_pose_validity_ = true;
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
  // The declared history initialization is part of how the checkpoint was trained: it replaces the runtime's.
  if (*declared_history_ != history_initialization_)
    std::cout << "[WbtPolicy] " << session_->path() << ": the tracker contract's " << ToString(*declared_history_)
              << " history initialization replaces the runtime's " << ToString(history_initialization_) << std::endl;
  history_initialization_ = *declared_history_;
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
