#include "holosoma_cpp/tracker_policy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "holosoma_cpp/logging.hpp"

namespace holosoma {
namespace {
template <size_t N, class Values>
void copy_finite(const Values& values, std::array<float, N>& out) {
  if (values.size() != N) throw std::invalid_argument("Reference/state dimension mismatch");
  for (size_t i = 0; i < N; ++i) {
    out[i] = static_cast<float>(values[i]);
    if (!std::isfinite(out[i])) throw std::invalid_argument("Reference/state must be finite");
  }
}

// Robot-order values into the checkpoint order: out[index[j]] = values[j].
template <class Values>
void copy_permuted(const Values& values, const std::vector<size_t>& index, std::array<float, live::kActionDim>& out) {
  std::array<float, live::kActionDim> robot{};
  copy_finite(values, robot);
  for (size_t j = 0; j < index.size(); ++j) out[index[j]] = robot[j];
}

void copy_quat(const std::array<double, 4>& values, std::array<float, 4>& out) {
  copy_finite(values, out);
  double norm = 0;
  for (double value : values) norm += value * value;
  if (norm < 1e-12) throw std::invalid_argument("Reference orientation must be nonzero");
}

std::vector<live::KeypointPose> copy_keypoints(const std::vector<std::array<double, 3>>& positions,
                                               const std::vector<std::array<double, 4>>& orientations, size_t count) {
  if (positions.size() != count || orientations.size() != count)
    throw std::invalid_argument("Sparse state/reference needs six keypoint poses per frame");
  std::vector<live::KeypointPose> result(count);
  for (size_t i = 0; i < count; ++i) {
    copy_finite(positions[i], result[i].pos);
    copy_finite(orientations[i], result[i].quat);
    double norm = 0;
    for (double value : orientations[i]) norm += value * value;
    if (std::abs(norm - 1.0) > 1e-3)
      throw std::invalid_argument("Sparse keypoint orientation must be a unit WXYZ quaternion");
  }
  return result;
}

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
  if (task.init_ramp_steps < 1) throw ConfigError("task.init_ramp_steps: must be >= 1");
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

void HolosomaTrackerPolicy::setup_policy(ModelSlot& slot) {
  auto core = std::make_unique<live::WbtPolicy>();
  live::WbtHistoryInitialization history;
  if (!live::ParseWbtHistoryInitialization(config_.task.wbt_history_initialization, history))
    throw ConfigError("task.wbt_history_initialization: '" + config_.task.wbt_history_initialization +
                      "' is not repeat_first_valid_obs or zero_pad");
  core->SetHistoryInitialization(history);
  if (!core->Initialize(slot.model)) throw ConfigError(slot.path + ": invalid live WBT checkpoint");
  if (!core->HasTrackerContract())
    throw ConfigError(slot.path + ": a Holosoma tracker's checkpoints must all carry a tracker contract");
  // A tracker contract names its joints, so robot and checkpoint orders are matched by name.
  const auto& names = core->JointNames();
  std::vector<size_t> index(config_.robot.dof_names.size());
  std::iota(index.begin(), index.end(), 0);
  if (config_.robot.dof_names != names) {
    if (index.size() != names.size())
      throw ConfigError("Live WBT robot.dof_names must match checkpoint metadata order");
    for (size_t j = 0; j < index.size(); ++j) {
      const auto it = std::find(names.begin(), names.end(), config_.robot.dof_names[j]);
      if (it == names.end())
        throw ConfigError(slot.path + ": robot joint '" + config_.robot.dof_names[j] + "' is not a checkpoint joint");
      index[j] = static_cast<size_t>(it - names.begin());
    }
  }
  if (std::abs(config_.task.rl_rate - core->ControlRateHz()) > 1e-6)
    throw ConfigError(slot.path + ": the tracker runs at " + std::to_string(core->ControlRateHz()) +
                      " Hz; set task.rl_rate to it");
  core->SetControlInterval(1.0 / config_.task.rl_rate);
  cores_.push_back(std::move(core));
  checkpoint_index_.push_back(std::move(index));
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
    const auto& index = checkpoint_index_.back();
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

const std::vector<size_t>& HolosomaTrackerPolicy::checkpoint_index() const {
  return checkpoint_index_.at(static_cast<size_t>(active_index_));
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
  GeneralWBTPolicy::handle_start_policy();
  // A tracker's episode starts with START: history, last action and both headings are fresh.
  core().Reset();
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
  // BasePolicy restarts the ramp by zeroing init_count_ (INIT, reset()) and caps it at 500 ticks; the
  // ramp keeps its own count, capped at task.init_ramp_steps.
  if (init_count_ == 0) ramp_count_ = 0;
  const int steps = config_.task.init_ramp_steps;
  const double alpha = static_cast<double>(ramp_count_) / static_cast<double>(steps);
  const auto n = static_cast<size_t>(num_dofs_);
  if (!stiff_hold()) {
    // To the default pose with the policy's gains, as BasePolicy::init_target does.
    std::vector<double> q(state.dof_pos.begin(), state.dof_pos.begin() + num_dofs_);
    if (get_ready_state_) {
      for (size_t i = 0; i < q.size(); ++i)
        q[i] = state.dof_pos[i] + (default_dof_angles_[i] - state.dof_pos[i]) * alpha;
      ++init_count_;
      ramp_count_ = std::min(ramp_count_ + 1, steps);
    }
    return q;
  }
  // From the stiff hold to the reference's current frame; the final pose becomes the hold.
  if (!reference_) throw std::runtime_error("set_reference() before INIT: the ramp targets the reference");
  const std::vector<double>& target = reference_->current ? reference_->current->q : reference_->q;
  if (target.size() < n) throw std::invalid_argument("Reference window must match the robot's joint count");
  if (ramp_start_.empty()) ramp_start_ = hold_q_;
  std::vector<double> q(n);
  for (size_t i = 0; i < n; ++i) {
    q[i] = ramp_start_[i] + (target[i] - ramp_start_[i]) * alpha;
    if (!std::isfinite(q[i])) throw std::invalid_argument("Reference must be finite");
  }
  ++init_count_;
  ramp_count_ = std::min(ramp_count_ + 1, steps);
  if (alpha >= 1.0) hold_q_ = q;
  return q;
}

void HolosomaTrackerPolicy::init_gains(std::optional<std::vector<double>>& kp, std::optional<std::vector<double>>& kd) {
  if (!stiff_hold()) return;  // the policy's gains, scaled by robot.interp_gain_scale
  kp = hold_kp_;
  kd = hold_kd_;
}

std::vector<double> HolosomaTrackerPolicy::rl_inference(const RobotState& state) {
  if (!reference_) throw std::runtime_error("set_reference() before stepping");
  const size_t slots = static_cast<size_t>(std::max(1, core().LookaheadSlots()));
  if (reference_->q.size() != slots * live::kActionDim || reference_->dq.size() != reference_->q.size() ||
      reference_->quat.size() != slots)
    throw std::invalid_argument("Reference window must match the checkpoint's lookahead slots and joint count");
  if (!reference_->pos.empty() && reference_->pos.size() != slots)
    throw std::invalid_argument("Reference window positions must match the checkpoint's lookahead slots");
  if (root_pose_valid_ && core().UsesRootPosition() && reference_->pos.empty())
    throw std::invalid_argument("This checkpoint tracks the root translation: the reference window needs pos");
  const std::vector<size_t>& index = checkpoint_index();
  live::RobotObservation observation;
  live::WbtReferenceSequence reference;
  reference.tracking_mode = reference_->tracking_mode;
  if (reference.tracking_mode != "full_body") {
    const auto& modes = core().SparseModes();
    if (std::find(modes.begin(), modes.end(), reference.tracking_mode) == modes.end())
      throw std::invalid_argument("Checkpoint does not support requested sparse tracking mode: " +
                                  reference.tracking_mode);
    observation.keypoints = copy_keypoints(state.keypoint_pos_w, state.keypoint_quat_wxyz, live::kKeypointCount);
    reference.keypoints =
        copy_keypoints(reference_->keypoint_pos_w, reference_->keypoint_quat_wxyz, slots * live::kKeypointCount);
  }
  copy_permuted(state.dof_pos, index, observation.dof_pos_mj);
  copy_permuted(state.dof_vel, index, observation.dof_vel_mj);
  copy_finite(state.base_quat_wxyz, observation.root_quat_wxyz);
  copy_finite(state.base_ang_vel, observation.base_ang_vel);
  if (root_pose_valid_) {
    observation.base_pos_w.emplace();
    observation.base_lin_vel_w.emplace();
    copy_finite(state.base_pos, *observation.base_pos_w);
    copy_finite(state.base_lin_vel, *observation.base_lin_vel_w);
  }
  // Same debug overrides and corrected gravity as BasePolicy::compute_terms.
  const DebugConfig& debug = config_.task.debug;
  if (debug.force_zero_angular_velocity) observation.base_ang_vel.fill(0.0f);
  if (debug.force_upright_imu) {
    observation.projected_gravity = std::array<float, 3>{0.0f, 0.0f, -1.0f};
  } else if (state.projected_gravity) {
    std::array<float, 3> gravity{};
    copy_finite(*state.projected_gravity, gravity);
    observation.projected_gravity = gravity;
  }
  for (size_t slot = 0; slot < slots; ++slot) {
    live::WbtReferenceFrame frame;
    const size_t start = slot * live::kActionDim;
    copy_permuted(std::vector<double>(reference_->q.begin() + start, reference_->q.begin() + start + live::kActionDim),
                  index, frame.dof_pos);
    copy_permuted(
        std::vector<double>(reference_->dq.begin() + start, reference_->dq.begin() + start + live::kActionDim), index,
        frame.dof_vel);
    copy_quat(reference_->quat[slot], frame.root_quat_wxyz);
    if (!reference_->pos.empty()) copy_finite(reference_->pos[slot], frame.root_pos_w);
    reference.lookahead.push_back(frame);
  }
  reference.current = reference.lookahead.front();
  if (reference_->current) {
    copy_permuted(reference_->current->q, index, reference.current.dof_pos);
    copy_permuted(reference_->current->dq, index, reference.current.dof_vel);
    copy_quat(reference_->current->quat, reference.current.root_quat_wxyz);
    if (!reference_->pos.empty()) copy_finite(reference_->current->pos, reference.current.root_pos_w);
  }
  std::array<float, live::kActionDim> offsets{};
  if (!core().ComputeAction(observation, reference, offsets.data()))
    throw std::runtime_error("Live WBT inference failed");
  if (debug.force_zero_action) offsets.fill(0.0f);
  last_obs_ = core().LastObservation();
  if (config_.task.print_observations) print_observations(last_obs_);
  std::vector<double> result(live::kActionDim);
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<double>(offsets[index[i]]) + core().DefaultDofPos()[index[i]] - default_dof_angles_[i];
  return result;
}
}  // namespace holosoma
