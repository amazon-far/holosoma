// Holosoma motion trackers (Holosoma-Local, Holosoma-Global) on the live WBT core: checkpoints carrying a
// versioned tracker contract (holosoma_inference/tracking/contract.py). make_policy selects this policy for
// a live WBT config whose checkpoints carry one; the host supplies the reference with set_reference().
#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "holosoma_cpp/general_wbt_policy.hpp"

namespace holosoma {

// The contract's joints are matched to robot.dof_names by name, its gains come from the contract, and
// task.rl_rate must equal its control rate. Every engagement (START, START_MOTION_CLIP) starts a fresh
// episode. task.init_ramp_steps and task.init_ramp_gains shape the INIT ramp: with "stiff", the policy
// holds the stiff startup pose while stopped and ramps from that hold to the reference's current frame.
class HolosomaTrackerPolicy : public GeneralWBTPolicy {
 public:
  HolosomaTrackerPolicy(InferenceConfig config, PolicyContext& context);
  // True when a checkpoint of the live WBT config carries a tracker contract.
  static bool accepts(const InferenceConfig& config);

  // Whether the states this policy steps carry a live world root pose in base_pos and base_lin_vel
  // (world frame), as a motion-capture or simulator root source provides. Off by default: a robot
  // SDK reports neither, and a global tracker then reads its root translation residual, root linear
  // velocity and pose validity as zero.
  void set_root_pose_valid(bool valid) { root_pose_valid_ = valid; }
  bool root_pose_valid() const { return root_pose_valid_; }
  // Custom ONNX metadata of the active model, its tracker contract included.
  const std::map<std::string, std::string>& model_metadata() const { return active_slot().model->metadata(); }

  void dispatch_command(StateCommand command) override;
  void handle_start_policy() override;
  void handle_init_state() override;

 protected:
  void setup_policy(ModelSlot& slot) override;
  void resolve_gains(ModelSlot& slot) const override;
  std::vector<double> rl_inference(const RobotState& state) override;
  std::optional<ManualCommand> manual_command(const RobotState& state) override;
  std::vector<double> init_target(const RobotState& state) override;
  void init_gains(std::optional<std::vector<double>>& kp, std::optional<std::vector<double>>& kd) override;

 private:
  bool stiff_hold() const { return config_.task.init_ramp_gains == "stiff"; }
  // checkpoint_index_[slot][j]: the checkpoint joint of robot joint j.
  const std::vector<size_t>& checkpoint_index() const;

  bool root_pose_valid_ = false;
  std::vector<std::vector<size_t>> checkpoint_index_;
  int ramp_count_ = 0;
  std::vector<double> hold_q_;
  std::vector<double> hold_kp_;
  std::vector<double> hold_kd_;
  std::vector<double> ramp_start_;
};

}  // namespace holosoma
