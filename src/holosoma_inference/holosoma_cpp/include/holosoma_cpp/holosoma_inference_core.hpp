#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "holosoma_cpp/action_clip.hpp"
#include "holosoma_cpp/live_types.hpp"
#include "holosoma_cpp/onnx_model.hpp"

namespace holosoma::live {

// How an empty observation history is filled before it holds history_length frames.
enum class WbtHistoryInitialization {
  kRepeatFirstValidObs,  // repeat the first valid, fully built observation term (default)
  kZeroPad,              // fill the missing slots with zeros
};
// Canonical spellings "repeat_first_valid_obs" and "zero_pad".
const char *ToString(WbtHistoryInitialization mode);
bool ParseWbtHistoryInitialization(const std::string &text, WbtHistoryInitialization &mode);

// Bound on raw single-file WBT actions, before action scale and previous-action feedback.
// A tighter model-declared clip still applies. This is not a joint-angle limit.
inline constexpr float kWbtActionCeiling = holosoma::kPolicyActionCeiling;

// Single-graph holosoma WBT policy. The graph and its complete observation
// contract are read from ONNX metadata; unsupported contracts fail at load.
// A versioned Holosoma tracker contract (holosoma_tracker_* metadata, tracker_contract.cpp) is read
// instead of experiment_config when present.
class WbtPolicy {
 public:
  WbtPolicy();
  ~WbtPolicy();

  WbtPolicy(const WbtPolicy &) = delete;
  WbtPolicy &operator=(const WbtPolicy &) = delete;

  // The runtime history mode is authoritative over checkpoint metadata. Changing it resets
  // the policy, so histories built under two modes never mix within an episode.
  // A tracker contract's declared mode is authoritative instead: loading adopts it (and logs when it replaces
  // the runtime mode), and setting a different mode afterwards fails.
  void SetHistoryInitialization(WbtHistoryInitialization mode);
  WbtHistoryInitialization HistoryInitialization() const { return history_initialization_; }
  // The effective raw-action bound: kWbtActionCeiling or a tighter declared clip.
  float ActionClip() const { return action_clip_; }

  bool Initialize(const std::string &model_path, holosoma::Backend backend = holosoma::Backend::kCpu,
                  int intra_op_threads = 2);
  // Share the already-loaded session with a library policy slot; never load a second graph.
  bool Initialize(std::shared_ptr<holosoma::OnnxModel> session);
  bool ComputeAction(const RobotObservation &obs, const WbtReferenceSequence &reference, float *action_out);

  // The `time_step` graph input, in MOTION timesteps rather than policy ticks.
  // Python's TimestepUtil derives it from elapsed wall time over the control
  // interval (holosoma_inference/policies/wbt_utils.py), so a dropped or slow
  // tick must not shift the motion phase the policy is told it is at. The
  // node supplies elapsed seconds since engage; a monotonic tick counter is
  // only equivalent while every tick lands exactly on time.
  void SetElapsedSecondsFn(std::function<double()> fn) { elapsed_seconds_fn_ = std::move(fn); }
  void SetControlInterval(double interval_s);
  float LastTimeStep() const { return last_time_step_; }

  // Reanchor heading and motion phase without erasing proprio/action history
  // on pause/resume. Reset() remains the full fresh-activation reset.
  void ResetHeading();
  void Reset();

  // Rescales the model's trained lookahead offsets over a live-reference
  // horizon. A zero horizon intentionally tiles the playback cursor.
  std::vector<int> LookaheadSampleOffsets(int horizon_frames) const;
  const std::vector<int> &TrainedLookaheadOffsets() const { return trained_lookahead_offsets_; }
  int LookaheadSlots() const { return static_cast<int>(trained_lookahead_offsets_.size()); }
  int TrainedLookaheadFrames() const {
    return trained_lookahead_offsets_.empty() ? 0 : trained_lookahead_offsets_.back();
  }

  const std::array<float, kActionDim> &DefaultDofPos() const { return default_dof_pos_; }
  const std::array<float, kActionDim> &Kp() const { return kp_; }
  const std::array<float, kActionDim> &Kd() const { return kd_; }
  const std::vector<float> &LastObservation() const { return obs_input_; }
  // The model's raw action output and the clipped action from the last successful
  // ComputeAction, before action scale. The clipped action is the previous-action
  // feedback. Both are zero after Reset().
  const std::array<float, kActionDim> &LastRawAction() const { return last_raw_action_; }
  const std::array<float, kActionDim> &LastClippedAction() const { return last_action_; }
  bool HeadingInitialized() const { return heading_initialized_; }
  bool IsInitialized() const { return initialized_; }
  const std::string &AnchorBodyName() const { return anchor_body_name_; }
  const std::vector<std::string> &JointNames() const { return joint_names_; }
  // Tracker contract checkpoints: the contract's kind ("local" or "global"), control rate (Hz), reference
  // joint velocity ("forward_difference" or "stored") and observation width. UsesRootPosition: the
  // observation reads the reference anchor's world position (root_pos_w); UsesPoseValidity: it reads
  // whether a world root pose is present.
  bool HasTrackerContract() const { return has_tracker_contract_; }
  const std::string &TrackerKind() const { return tracker_kind_; }
  double ControlRateHz() const { return control_rate_hz_; }
  const std::string &ReferenceJointVelocity() const { return reference_joint_velocity_; }
  int ObservationDim() const { return static_cast<int>(obs_input_.size()); }
  bool UsesRootPosition() const { return uses_root_position_; }
  bool UsesPoseValidity() const { return uses_pose_validity_; }

  static bool IsWbtModelFile(const std::string &model_path);
  // True for a .onnx file whose metadata carries a Holosoma tracker contract. Reads the metadata without an
  // inference session; throws when an existing .onnx file cannot be read.
  static bool IsTrackerContractFile(const std::string &model_path);

 private:
  enum class TermKind {
    kMotionCommand,
    kMotionCommandLookahead,
    kMotionRefOri,
    kProjectedGravity,
    kBaseAngVel,
    kDofPos,
    kDofVel,
    kActions,
    kJointPosFuture,
    kJointVelFuture,
    kFutureRefOri,
    kZeroBlock,
    kEncoderIndex,
    // Tracker contract terms.
    kConstant,
    kBaseLinVel,      // root linear velocity in the base frame
    kAnchorPosDelta,  // aligned reference anchor position minus the root, in the base frame
    kPoseValidity,    // 1 with a world root pose, 0 without one
  };

  struct Term {
    std::string name;
    TermKind kind;
    int dim = 0;
    int history_length = 1;
    float scale = 1.0f;
    std::vector<float> value;  // kConstant
    std::deque<std::vector<float>> history;
  };

  class FkBody;

  bool ParseMetadata(std::string &error);
  bool ValidateShapes(std::string &error);
  float NextTimeStep();
  bool BuildTermValue(const Term &term, const RobotObservation &obs, const WbtReferenceSequence &reference,
                      const math::Quatf &robot_anchor, const math::Quatf &motion_anchor,
                      std::vector<float> &value) const;
  bool AnchorOrientation(const std::array<float, 4> &root_quat_wxyz, const std::array<float, kActionDim> &dof_pos,
                         math::Quatf &orientation) const;
  // URDF FK from the root to anchor_body_name_ (robot_urdf metadata, joint_names_ order); no-op for the pelvis.
  bool InitializeAnchorFk(const std::unordered_map<std::string, std::string> &metadata, std::string &error);
  // tracker_contract.cpp
  void ClearTrackerContract();
  bool ParseTrackerContract(const std::unordered_map<std::string, std::string> &metadata, std::string &error);
  bool BuildTrackerTermValue(const Term &term, const RobotObservation &obs, const WbtReferenceSequence &reference,
                             std::vector<float> &value) const;
  bool TrackerRootPoseFinite(const RobotObservation &obs, const WbtReferenceSequence &reference) const;
  void AlignReferenceRoot(const RobotObservation &obs, const WbtReferenceSequence &reference);

  bool initialized_ = false;
  std::string model_path_;
  std::string anchor_body_name_ = "pelvis";
  std::vector<std::string> joint_names_;
  std::unique_ptr<FkBody> fk_body_;

  std::array<float, kActionDim> default_dof_pos_{};
  std::array<float, kActionDim> kp_{};
  std::array<float, kActionDim> kd_{};
  std::array<float, kActionDim> action_scale_{};
  std::array<float, kActionDim> last_action_{};
  std::array<float, kActionDim> last_raw_action_{};

  std::vector<Term> terms_;
  std::vector<int> trained_lookahead_offsets_;
  int motion_command_dim_ = 0;
  float observation_clip_ = 100.0f;
  WbtHistoryInitialization history_initialization_ = WbtHistoryInitialization::kRepeatFirstValidObs;
  std::optional<WbtHistoryInitialization> declared_history_;
  float action_clip_ = kWbtActionCeiling;
  float action_clip_min_ = -kWbtActionCeiling;
  float action_clip_max_ = kWbtActionCeiling;
  std::string action_clip_source_;
  std::uint64_t tick_ = 0;

  bool heading_initialized_ = false;
  // Latch the heading on the root (pelvis) instead of the anchor body. The tracker contract does: its anchor
  // body only selects the orientation the ref_anchor_ori_6d terms compare (e.g. a torso-anchored goal).
  bool heading_from_root_ = false;
  math::Quatf robot_yaw_inv_ = math::Quatf::Identity();
  math::Quatf motion_yaw_inv_ = math::Quatf::Identity();

  bool has_tracker_contract_ = false;
  bool has_time_step_ = true;
  double control_rate_hz_ = 0.0;
  std::string tracker_kind_;
  std::string reference_joint_velocity_;
  bool uses_root_position_ = false;
  bool uses_pose_validity_ = false;
  // Yaw and translation mapping the reference root onto the robot root, captured at the first
  // observation with a world root pose after a reset (global trackers).
  bool alignment_initialized_ = false;
  Eigen::Matrix3d alignment_rotation_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d alignment_translation_ = Eigen::Vector3d::Zero();

  std::function<double()> elapsed_seconds_fn_;
  double control_interval_s_ = 0.02;
  double engage_elapsed_s_ = 0.0;
  bool engage_anchored_ = false;
  float last_time_step_ = 0.0f;

  std::shared_ptr<holosoma::OnnxModel> session_;
  std::vector<float> obs_input_;
};

}  // namespace holosoma::live
