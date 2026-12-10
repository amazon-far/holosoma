#include "holosoma_cpp/tracker_policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "holosoma_cpp/logging.hpp"

namespace holosoma {
namespace {
// Values rounded to float32, as the Python runtime holds startup poses and gains.
std::vector<double> float32_values(const std::vector<double>& values) {
  std::vector<double> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) out[i] = static_cast<double>(static_cast<float>(values[i]));
  return out;
}
}  // namespace

HolosomaTrackerPolicy::HolosomaTrackerPolicy(InferenceConfig config, PolicyContext& context)
    : GeneralWBTPolicy(std::move(config), context) {
  kind_ = "HolosomaTrackerPolicy";
  const TaskConfig& task = config_.task;
  if (task.init_ramp_gains != "policy" && task.init_ramp_gains != "stiff")
    throw ConfigError("task.init_ramp_gains: '" + task.init_ramp_gains + "' is not policy or stiff");
  if (stiff_hold()) {
    const RobotConfig& robot = config_.robot;
    if (!robot.stiff_startup_kp || !robot.stiff_startup_kd)
      throw ConfigError("task.init_ramp_gains=stiff needs robot.stiff_startup_kp and robot.stiff_startup_kd");
    hold_q_ = float32_values(robot.stiff_startup_pos ? *robot.stiff_startup_pos : robot.default_dof_angles);
    hold_kp_ = float32_values(*robot.stiff_startup_kp);
    hold_kd_ = float32_values(*robot.stiff_startup_kd);
    const auto n = static_cast<size_t>(num_dofs_);
    if (hold_q_.size() != n || hold_kp_.size() != n || hold_kd_.size() != n)
      throw ConfigError("Stiff startup pose and gains must have one value per robot joint");
  }
}

bool HolosomaTrackerPolicy::accepts(const InferenceConfig& config) {
  const auto& paths = config.task.model_path;
  return std::any_of(paths.begin(), paths.end(), live::WbtPolicy::IsTrackerContractFile);
}

void HolosomaTrackerPolicy::check_core(const live::WbtPolicy& core, const ModelSlot& slot) const {
  if (!core.HasTrackerContract())
    throw ConfigError(slot.path + ": a Holosoma tracker's checkpoints must all carry a tracker contract");
  if (std::abs(config_.task.rl_rate - core.ControlRateHz()) > 1e-6)
    throw ConfigError(slot.path + ": the tracker runs at " + std::to_string(core.ControlRateHz()) +
                      " Hz; set task.rl_rate to it");
}

void HolosomaTrackerPolicy::resolve_gains(ModelSlot& slot) const {
  // Runs right after setup_policy added this slot's core.
  const RobotConfig& robot = config_.robot;
  if (robot.motor_kp && robot.motor_kd) {
    slot.kp = motor_to_joint(robot, *robot.motor_kp);
    slot.kd = motor_to_joint(robot, *robot.motor_kd);
    slot.gain_source = "config (override)";
  } else {
    // The contract's gains follow the checkpoint's joint order, not the motor order.
    const auto kp = metadata_number_list(*slot.model, "kp");
    const auto kd = metadata_number_list(*slot.model, "kd");
    const auto& index = latest_checkpoint_index();
    if (!kp || !kd || kp->size() != index.size() || kd->size() != index.size())
      throw std::runtime_error(slot.path + ": the tracker contract needs one kp and kd per joint");
    slot.kp.resize(index.size());
    slot.kd.resize(index.size());
    for (size_t j = 0; j < index.size(); ++j) {
      slot.kp[j] = (*kp)[index[j]];
      slot.kd[j] = (*kd)[index[j]];
    }
    slot.gain_source = "ONNX tracker contract";
  }
  for (size_t j = 0; j < slot.kp.size(); ++j) {
    if (!std::isfinite(slot.kp[j]) || !std::isfinite(slot.kd[j]) || slot.kp[j] < 0.0 || slot.kd[j] < 0.0)
      throw std::runtime_error(slot.path + ": gains must be finite and non-negative");
  }
}

void HolosomaTrackerPolicy::dispatch_command(StateCommand command) {
  if (command == StateCommand::START_MOTION_CLIP) {
    core().Reset();
    log::info("Reference motion restarted as a fresh episode", log::Color::kBlue);
    return;
  }
  GeneralWBTPolicy::dispatch_command(command);
}

void HolosomaTrackerPolicy::handle_start_policy() {
  // A repeated START while tracking (a double press) keeps the running episode; an engagement that has not
  // stepped yet (autostart) still starts one.
  if (use_policy_action_ && !get_ready_state_ && inference_ran()) return;
  GeneralWBTPolicy::handle_start_policy();
  // A tracker's episode starts with START: history, last action and both headings are fresh.
  core().Reset();
}

void HolosomaTrackerPolicy::handle_stop_policy() {
  // The stiff hold continues from the pose the policy last commanded, not the INIT ramp's end.
  if (stiff_hold() && inference_ran()) {
    for (size_t i = 0; i < hold_q_.size(); ++i) hold_q_[i] = last_command().q[i] - joint_offsets_[i];
  }
  GeneralWBTPolicy::handle_stop_policy();
}

void HolosomaTrackerPolicy::handle_init_state() {
  if (stiff_hold()) {
    if (use_policy_action_) {
      log::warning("Init ignored while the policy runs; stop it first");
      return;
    }
    ramp_start_ = hold_q_;
  }
  GeneralWBTPolicy::handle_init_state();
}

std::optional<ManualCommand> HolosomaTrackerPolicy::manual_command(const RobotState& state) {
  if (!stiff_hold()) return GeneralWBTPolicy::manual_command(state);
  return ManualCommand{hold_q_, hold_kp_, hold_kd_};
}

std::vector<double> HolosomaTrackerPolicy::init_target(const RobotState& state) {
  if (!stiff_hold()) return GeneralWBTPolicy::init_target(state);
  // From the stiff hold to the reference's current frame. The hold follows the ramp, so an interrupted
  // ramp (INIT again, or STOP) continues from, or holds, the last commanded pose.
  const ReferenceWindow* window = reference();
  if (!window) throw std::runtime_error("set_reference() before INIT: the ramp targets the reference");
  const std::vector<double>& target = window->current ? window->current->q : window->q;
  const auto n = static_cast<size_t>(num_dofs_);
  if (target.size() < n) throw std::invalid_argument("Reference window must match the robot's joint count");
  if (ramp_start_.empty()) ramp_start_ = hold_q_;
  const double alpha = static_cast<double>(init_count_) / static_cast<double>(config_.task.init_ramp_steps);
  std::vector<double> q(n);
  for (size_t i = 0; i < n; ++i) {
    q[i] = ramp_start_[i] + (target[i] - ramp_start_[i]) * alpha;
    if (!std::isfinite(q[i])) throw std::invalid_argument("Reference must be finite");
  }
  ++init_count_;
  hold_q_ = q;
  return q;
}

void HolosomaTrackerPolicy::init_gains(std::optional<std::vector<double>>& kp, std::optional<std::vector<double>>& kd) {
  if (!stiff_hold()) return;  // the policy's gains, scaled by robot.interp_gain_scale
  kp = hold_kp_;
  kd = hold_kd_;
}
}  // namespace holosoma
