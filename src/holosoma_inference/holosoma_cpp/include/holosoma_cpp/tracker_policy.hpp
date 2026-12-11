// Holosoma motion trackers (Holosoma-Local, Holosoma-Global) on the live WBT core: checkpoints carrying a
// versioned tracker contract (tracker_contract.cpp). make_policy selects this policy for a live WBT config
// whose checkpoints carry one; the host supplies the reference with set_reference().
#pragma once

#include <optional>
#include <vector>

#include "holosoma_cpp/general_wbt_policy.hpp"

namespace holosoma {

// The contract's joints are matched to robot.dof_names by name, its gains come from the contract, and
// task.rl_rate must equal its control rate. Every engagement (START from stopped, START_MOTION_CLIP) starts
// a fresh episode. With task.init_ramp_gains "stiff", the policy holds the last pose it commanded (before
// any, the stiff startup pose) while stopped and its INIT ramp runs from that hold to the reference's
// current frame.
class HolosomaTrackerPolicy : public GeneralWBTPolicy {
 public:
  HolosomaTrackerPolicy(InferenceConfig config, PolicyContext& context);
  // True when a checkpoint of the live WBT config carries a tracker contract.
  static bool accepts(const InferenceConfig& config);

  void dispatch_command(StateCommand command) override;
  void handle_start_policy() override;
  void handle_stop_policy() override;
  void handle_init_state() override;

 protected:
  void check_core(const live::WbtPolicy& core, const ModelSlot& slot) const override;
  void resolve_gains(ModelSlot& slot) const override;
  std::optional<ManualCommand> manual_command(const RobotState& state) override;
  std::vector<double> init_target(const RobotState& state) override;
  void init_gains(std::optional<std::vector<double>>& kp, std::optional<std::vector<double>>& kd) override;

 private:
  bool stiff_hold() const { return config_.task.init_ramp_gains == "stiff"; }

  // The stiff hold: the last commanded ramp or policy pose (the startup pose before any).
  std::vector<double> hold_q_;
  std::vector<double> hold_kp_;
  std::vector<double> hold_kd_;
  std::vector<double> ramp_start_;
};

}  // namespace holosoma
