// Holosoma tracker contracts on the live WBT core (tracker_contract.cpp) and the tracker policy
// (tracker_policy.hpp). Fixtures: gen_tracker_stub_models.py, next to gen_live_stub_models.py's.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "holosoma_cpp/api.hpp"
#include "holosoma_cpp/holosoma_inference_core.hpp"
#include "holosoma_cpp/tracker_policy.hpp"

namespace holosoma {
namespace live {
namespace {

using SonicRobotObs = RobotObservation;

std::string Model(const char* name) { return std::string(HOLOSOMA_LIVE_FIXTURE_DIR) + "/" + name; }

std::array<float, 4> Yaw(float radians) { return {{std::cos(0.5f * radians), 0.0f, 0.0f, std::sin(0.5f * radians)}}; }

WbtReferenceFrame Frame(float marker, float yaw = 0.0f) {
  WbtReferenceFrame frame;
  for (int i = 0; i < kActionDim; ++i) {
    frame.dof_pos[i] = marker + 0.01f * i;
    frame.dof_vel[i] = -marker - 0.02f * i;
  }
  frame.root_quat_wxyz = Yaw(yaw);
  return frame;
}

SonicRobotObs Obs(float yaw = 0.0f) {
  SonicRobotObs obs;
  obs.root_quat_wxyz = Yaw(yaw);
  return obs;
}

WbtReferenceSequence Sequence0p2s(int tick) {
  WbtReferenceSequence sequence;
  for (int slot = 0; slot < 5; ++slot)
    sequence.lookahead.push_back(Frame(0.1f * tick + slot, 0.2f * tick + 0.1f * slot));
  sequence.current = sequence.lookahead.front();
  return sequence;
}

SonicRobotObs ObsAt(int tick) {
  SonicRobotObs obs = Obs(0.3f - 0.05f * tick);
  for (int i = 0; i < kActionDim; ++i) {
    obs.dof_pos_mj[i] = 0.02f * (i - tick);
    obs.dof_vel_mj[i] = 0.1f * std::sin(0.3f * (i + tick));
  }
  obs.base_ang_vel = {0.1f * tick, -0.2f, 0.3f};
  return obs;
}

TEST(WbtPolicyTrackerContract, MatchesTheExperimentConfigLayoutBitForBit) {
  WbtPolicy contract, experiment;
  ASSERT_TRUE(contract.Initialize(Model("tracker_contract.onnx")));
  ASSERT_TRUE(experiment.Initialize(Model("sonic_flat_0p2s.onnx")));
  EXPECT_TRUE(contract.HasTrackerContract());
  EXPECT_FALSE(experiment.HasTrackerContract());
  EXPECT_DOUBLE_EQ(contract.ControlRateHz(), 50.0);
  EXPECT_EQ(contract.AnchorBodyName(), "pelvis");
  EXPECT_EQ(contract.TrainedLookaheadOffsets(), experiment.TrainedLookaheadOffsets());
  EXPECT_EQ(contract.JointNames(), experiment.JointNames());
  EXPECT_EQ(contract.Kp(), experiment.Kp());
  EXPECT_EQ(contract.Kd(), experiment.Kd());
  EXPECT_EQ(contract.DefaultDofPos(), experiment.DefaultDofPos());
  EXPECT_EQ(contract.ActionClip(), experiment.ActionClip());
  for (int tick = 0; tick < 14; ++tick) {
    if (tick == 9) {
      contract.Reset();
      experiment.Reset();
    }
    std::array<float, kActionDim> a{}, b{};
    ASSERT_TRUE(contract.ComputeAction(ObsAt(tick), Sequence0p2s(tick), a.data()));
    ASSERT_TRUE(experiment.ComputeAction(ObsAt(tick), Sequence0p2s(tick), b.data()));
    EXPECT_EQ(contract.LastObservation(), experiment.LastObservation()) << "tick " << tick;
    EXPECT_EQ(contract.LastClippedAction(), experiment.LastClippedAction());
    EXPECT_EQ(a, b);
  }
  // The constant selector reads [1, 0, 0] as the experiment's encoder index does.
  const auto& obs = contract.LastObservation();
  EXPECT_EQ(std::vector<float>(obs.end() - 3, obs.end()), (std::vector<float>{1, 0, 0}));
}

TEST(WbtPolicyTrackerContract, AcceptsAnObsOnlyGraphOrAnUnusedTimeStep) {
  for (const char* name : {"tracker_contract.onnx", "tracker_contract_time_step.onnx"}) {
    SCOPED_TRACE(name);
    WbtPolicy policy;
    ASSERT_TRUE(policy.Initialize(Model(name)));
    EXPECT_EQ(policy.HistoryInitialization(), WbtHistoryInitialization::kRepeatFirstValidObs);
    EXPECT_EQ(policy.ActionClip(), 20.0f);
    std::array<float, kActionDim> action{};
    EXPECT_TRUE(policy.ComputeAction(ObsAt(0), Sequence0p2s(0), action.data()));
  }
}

TEST(WbtPolicyTrackerContract, ClipsRawActionsAtTheContractBound) {
  WbtPolicy policy;
  ASSERT_TRUE(policy.Initialize(Model("tracker_contract_clip_small.onnx")));
  EXPECT_EQ(policy.ActionClip(), 0.05f);
  bool beyond = false;
  for (int tick = 0; tick < 6; ++tick) {
    std::array<float, kActionDim> action{};
    ASSERT_TRUE(policy.ComputeAction(ObsAt(tick), Sequence0p2s(tick), action.data()));
    const auto& raw = policy.LastRawAction();
    const auto& clipped = policy.LastClippedAction();
    for (int i = 0; i < kActionDim; ++i) {
      EXPECT_EQ(clipped[i], std::clamp(raw[i], -0.05f, 0.05f)) << "tick " << tick << " joint " << i;
      beyond = beyond || std::abs(raw[i]) > 0.05f;
    }
  }
  EXPECT_TRUE(beyond) << "the stub's raw actions must exceed the bound";
}

// The flat 0p2s stub: 9 x proprio (3 + 3 + 3 x 29), then 5 position frames, 5 velocity frames, the 5 anchor
// orientations.
constexpr std::size_t kContractAnchorOri = 9 * (6 + 3 * kActionDim) + 2 * 5 * kActionDim;

void ExpectYawRot6d(const std::vector<float>& values, std::size_t offset, float yaw) {
  const float c = std::cos(yaw), s = std::sin(yaw);
  const std::array<float, 6> expected{{c, -s, s, c, 0, 0}};  // first two columns of R, row-major
  for (std::size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(values[offset + i], expected[i], 1e-5f) << i;
}

TEST(WbtPolicyTrackerContract, NonRootAnchorUsesFkForTheGoalAndTheRootForTheHeading) {
  WbtPolicy policy;
  ASSERT_TRUE(policy.Initialize(Model("tracker_contract_torso.onnx")));
  EXPECT_EQ(policy.AnchorBodyName(), "link_1");
  // link_1 yaw = root yaw + q0 + q1 (stub URDF). Robot: root 0.3, link_1 0.5. Reference: root -0.5, link_1 0.1.
  SonicRobotObs robot = Obs(0.3f);
  robot.dof_pos_mj[0] = 0.1f;
  robot.dof_pos_mj[1] = 0.1f;
  WbtReferenceSequence reference;
  WbtReferenceFrame frame = Frame(0.0f, -0.5f);
  frame.dof_pos.fill(0.0f);
  frame.dof_pos[0] = 0.4f;
  frame.dof_pos[1] = 0.2f;
  frame.dof_pos[2] = 0.7f;  // downstream of link_1: must not matter
  reference.current = frame;
  for (int slot = 0; slot < 5; ++slot) {
    reference.lookahead.push_back(frame);
    reference.lookahead.back().dof_pos[1] = 0.2f + 0.1f * slot;
  }
  std::array<float, kActionDim> action{};
  ASSERT_TRUE(policy.ComputeAction(robot, reference, action.data()));
  // The heading latch removes the ROOT yaws (0.3, -0.5): robot link_1 0.2, reference link_1 0.6 + 0.1 slot.
  // A latch on link_1 itself would give 0.1 slot instead (zero at slot 0).
  for (int slot = 0; slot < 5; ++slot)
    ExpectYawRot6d(policy.LastObservation(), kContractAnchorOri + 6 * slot, 0.4f + 0.1f * slot);

  robot.dof_pos_mj[1] = 0.3f;  // the robot's link_1 turns, the latch stays
  ASSERT_TRUE(policy.ComputeAction(robot, reference, action.data()));
  ExpectYawRot6d(policy.LastObservation(), kContractAnchorOri, 0.2f);
}

TEST(WbtPolicyTrackerContract, RejectsContractsTheCoreCannotHonour) {
  for (const char* name :
       {"tracker_bad_version.onnx", "tracker_bad_unknown_key.onnx", "tracker_bad_missing_rate.onnx",
        "tracker_bad_anchor.onnx", "tracker_bad_anchor_missing_link.onnx", "tracker_bad_anchor_empty.onnx",
        "tracker_bad_anchor_global.onnx", "tracker_bad_names.onnx", "tracker_bad_lin_vel.onnx", "tracker_bad_frames.onnx",
        "tracker_bad_dim.onnx", "tracker_bad_frame_order.onnx", "tracker_bad_global_local.onnx"}) {
    SCOPED_TRACE(name);
    WbtPolicy policy;
    EXPECT_FALSE(policy.Initialize(Model(name)));
    EXPECT_FALSE(policy.IsInitialized());
  }
  // The tracking modes are for tools; the core reads none.
  for (const char* name : {"tracker_global_no_modes.onnx", "tracker_global_other_modes.onnx"}) {
    SCOPED_TRACE(name);
    WbtPolicy policy;
    EXPECT_TRUE(policy.Initialize(Model(name)));
  }
}

// Offsets into the 1501-D global stub: 9 frames of [gravity, ang vel, joint pos, joint vel, action, lin vel],
// then [5 pos frames + 5 vel frames], root translation (15), anchor orientation (30), keypoints (270 + 30), select.
constexpr std::size_t kGlobalLinVel = 9 * 93 + 8 * 3;
constexpr std::size_t kGlobalTargets = 9 * 96;
constexpr std::size_t kGlobalRootPos = kGlobalTargets + 10 * kActionDim;
constexpr std::size_t kGlobalKeypoints = kGlobalRootPos + 15 + 30;
constexpr std::size_t kGlobalSelect = kGlobalKeypoints + 300;

WbtPolicy& GlobalPolicy(WbtPolicy& policy, const char* name = "tracker_global.onnx") {
  EXPECT_TRUE(policy.Initialize(Model(name)));
  return policy;
}

// Slot k of the reference sits at (0.1 k + 1, -0.05 k + 2, 0.8 + 0.01 k), heading ref_yaw.
WbtReferenceSequence GlobalSequence(float ref_yaw, float shift = 0.0f) {
  WbtReferenceSequence sequence = Sequence0p2s(1);
  for (std::size_t slot = 0; slot < sequence.lookahead.size(); ++slot) {
    const float k = static_cast<float>(slot) + shift;
    sequence.lookahead[slot].root_quat_wxyz = Yaw(ref_yaw);
    sequence.lookahead[slot].root_pos_w = {0.1f * k + 1.0f, -0.05f * k + 2.0f, 0.8f + 0.01f * k};
  }
  sequence.current = sequence.lookahead.front();
  return sequence;
}

TEST(WbtPolicyGlobalContract, BuildsTheRootTermsFromAWorldRootPose) {
  WbtPolicy policy;
  GlobalPolicy(policy);
  EXPECT_EQ(policy.TrackerKind(), "global");
  EXPECT_TRUE(policy.UsesRootPosition());
  ASSERT_EQ(policy.LastObservation().size(), 1501u);
  const float robot_yaw = 0.6f, ref_yaw = -0.4f;
  SonicRobotObs obs = ObsAt(2);
  obs.root_quat_wxyz = Yaw(robot_yaw);
  obs.base_pos_w = std::array<float, 3>{{-3.0f, 0.5f, 0.78f}};
  obs.base_lin_vel_w = std::array<float, 3>{{0.4f, -0.2f, 0.05f}};
  const WbtReferenceSequence reference = GlobalSequence(ref_yaw);
  std::array<float, kActionDim> action{};
  ASSERT_TRUE(policy.ComputeAction(obs, reference, action.data()));
  const auto& values = policy.LastObservation();

  // Zero-filled history: only the newest of the nine gravity frames is set.
  for (std::size_t i = 0; i < 24; ++i) EXPECT_EQ(values[i], 0.0f) << i;
  EXPECT_NEAR(values[26], -1.0f, 1e-6f);
  const float c = std::cos(robot_yaw), s = std::sin(robot_yaw);
  EXPECT_NEAR(values[kGlobalLinVel + 0], c * 0.4f + s * -0.2f, 1e-6f);
  EXPECT_NEAR(values[kGlobalLinVel + 1], -s * 0.4f + c * -0.2f, 1e-6f);
  EXPECT_NEAR(values[kGlobalLinVel + 2], 0.05f, 1e-6f);
  // Joint positions of all lookahead frames, then their velocities.
  for (std::size_t slot = 0; slot < 5; ++slot) {
    EXPECT_EQ(values[kGlobalTargets + slot * kActionDim + 3], reference.lookahead[slot].dof_pos[3]);
    EXPECT_EQ(values[kGlobalTargets + (5 + slot) * kActionDim + 3], reference.lookahead[slot].dof_vel[3]);
  }
  // The clip is aligned onto the robot at the first observation, so the residual is the reference's
  // displacement from its current root, in the reference's heading frame.
  const float rc = std::cos(ref_yaw), rs = std::sin(ref_yaw);
  for (std::size_t slot = 0; slot < 5; ++slot) {
    const float k = static_cast<float>(slot);
    const float dx = 0.1f * k, dy = -0.05f * k, dz = 0.01f * k;
    EXPECT_NEAR(values[kGlobalRootPos + 3 * slot + 0], rc * dx + rs * dy, 1e-5f) << slot;
    EXPECT_NEAR(values[kGlobalRootPos + 3 * slot + 1], -rs * dx + rc * dy, 1e-5f) << slot;
    EXPECT_NEAR(values[kGlobalRootPos + 3 * slot + 2], dz, 1e-5f) << slot;
  }
  for (std::size_t i = kGlobalKeypoints; i < kGlobalSelect; ++i) ASSERT_EQ(values[i], 0.0f) << i;
  EXPECT_EQ(values[kGlobalSelect], 1.0f);
  EXPECT_EQ(values[kGlobalSelect + 1], 0.0f);

  // The alignment holds for the episode: a robot 0.2 m further along world x sees the residual shrink by it.
  obs.base_pos_w = std::array<float, 3>{{-2.8f, 0.5f, 0.78f}};
  ASSERT_TRUE(policy.ComputeAction(obs, reference, action.data()));
  EXPECT_NEAR(policy.LastObservation()[kGlobalRootPos + 0], -0.2f * c, 1e-5f);
  EXPECT_NEAR(policy.LastObservation()[kGlobalRootPos + 1], 0.2f * s, 1e-5f);
  // A reset realigns the clip onto the robot where it now stands.
  policy.Reset();
  ASSERT_TRUE(policy.ComputeAction(obs, reference, action.data()));
  EXPECT_NEAR(policy.LastObservation()[kGlobalRootPos + 0], 0.0f, 1e-6f);
  EXPECT_NEAR(policy.LastObservation()[kGlobalRootPos + 1], 0.0f, 1e-6f);
}

TEST(WbtPolicyGlobalContract, WithoutAWorldRootPoseTheRootTermsAndPoseValidityReadZero) {
  WbtPolicy policy;
  GlobalPolicy(policy, "tracker_global_pose_validity.onnx");
  ASSERT_EQ(policy.LastObservation().size(), 1502u);
  SonicRobotObs obs = ObsAt(1);
  std::array<float, kActionDim> action{};
  ASSERT_TRUE(policy.ComputeAction(obs, GlobalSequence(0.3f), action.data()));
  const auto without = policy.LastObservation();
  for (std::size_t i = kGlobalLinVel; i < kGlobalLinVel + 3; ++i) EXPECT_EQ(without[i], 0.0f);
  for (std::size_t i = kGlobalRootPos; i < kGlobalRootPos + 15; ++i) EXPECT_EQ(without[i], 0.0f);
  EXPECT_EQ(without.back(), 0.0f);
  EXPECT_EQ(without[without.size() - 3], 1.0f);  // the encoder still selects the full-body mode

  policy.Reset();
  obs.base_pos_w = std::array<float, 3>{{1.0f, 2.0f, 0.8f}};
  obs.base_lin_vel_w = std::array<float, 3>{{0.3f, 0.0f, 0.0f}};
  ASSERT_TRUE(policy.ComputeAction(obs, GlobalSequence(0.3f, 1.0f), action.data()));
  const auto& with = policy.LastObservation();
  EXPECT_EQ(with.back(), 1.0f);
  EXPECT_NE(with[kGlobalLinVel], 0.0f);
  EXPECT_NE(with[kGlobalRootPos + 3], 0.0f);
}

TEST(WbtPolicyGlobalContract, TheContractDecidesTheHistoryInitialization) {
  // The declared mode replaces whichever the runtime asks for.
  for (const auto runtime : {WbtHistoryInitialization::kRepeatFirstValidObs, WbtHistoryInitialization::kZeroPad}) {
    WbtPolicy global, local;
    global.SetHistoryInitialization(runtime);
    local.SetHistoryInitialization(runtime);
    ASSERT_TRUE(global.Initialize(Model("tracker_global.onnx")));
    ASSERT_TRUE(local.Initialize(Model("tracker_contract.onnx")));
    EXPECT_EQ(global.HistoryInitialization(), WbtHistoryInitialization::kZeroPad);
    EXPECT_EQ(local.HistoryInitialization(), WbtHistoryInitialization::kRepeatFirstValidObs);
  }
  WbtPolicy zero;
  GlobalPolicy(zero);
  EXPECT_THROW(zero.SetHistoryInitialization(WbtHistoryInitialization::kRepeatFirstValidObs), std::invalid_argument);
  // An experiment_config checkpoint keeps the runtime setting.
  WbtPolicy experiment;
  experiment.SetHistoryInitialization(WbtHistoryInitialization::kZeroPad);
  EXPECT_TRUE(experiment.Initialize(Model("sonic_flat_0p2s.onnx")));
}

}  // namespace
}  // namespace live

namespace {
using live::Model;

RobotState robot_state() {
  RobotState state;
  state.dof_pos.assign(29, 0.0);
  state.dof_vel.assign(29, 0.0);
  return state;
}

ReferenceWindow reference_window(int slots) {
  ReferenceWindow window;
  window.q.assign(static_cast<size_t>(std::max(1, slots) * 29), 0.0);
  window.dq = window.q;
  window.quat.assign(static_cast<size_t>(std::max(1, slots)), {1, 0, 0, 0});
  return window;
}

std::vector<size_t> checkpoint_index(const live::WbtPolicy& core) {
  std::vector<size_t> index(29);
  for (size_t j = 0; j < 29; ++j) {
    const auto& names = core.JointNames();
    index[j] = static_cast<size_t>(std::find(names.begin(), names.end(), live::kG1BodyJointNames[j]) - names.begin());
  }
  return index;
}

TEST(TrackerPolicyApi, TrackerContractJointsAreMatchedToTheRobotByName) {
  const auto path = Model("tracker_contract_ordered.onnx");
  Policy policy(live_policy_config(path));
  live::WbtPolicy core;
  ASSERT_TRUE(core.Initialize(path));
  const auto index = checkpoint_index(core);
  ASSERT_NE(index[1], 1u);
  auto state = robot_state();
  auto window = reference_window(5);
  policy.set_reference(&window);
  for (int tick = 0; tick < 6; ++tick) {
    live::RobotObservation obs;
    live::WbtReferenceSequence reference;
    reference.lookahead.resize(5);
    for (size_t j = 0; j < 29; ++j) {
      state.dof_pos[j] = 0.01 * (tick + j);
      state.dof_vel[j] = -0.03 * j;
      obs.dof_pos_mj[index[j]] = static_cast<float>(state.dof_pos[j]);
      obs.dof_vel_mj[index[j]] = static_cast<float>(state.dof_vel[j]);
      for (size_t slot = 0; slot < 5; ++slot) {
        window.q[slot * 29 + j] = 0.02 * (tick + j + slot);
        window.dq[slot * 29 + j] = 0.5 - 0.01 * j;
        reference.lookahead[slot].dof_pos[index[j]] = static_cast<float>(window.q[slot * 29 + j]);
        reference.lookahead[slot].dof_vel[index[j]] = static_cast<float>(window.dq[slot * 29 + j]);
      }
    }
    reference.current = reference.lookahead.front();
    std::array<float, 29> offsets{};
    ASSERT_TRUE(core.ComputeAction(obs, reference, offsets.data()));
    const auto& command = policy.step(state);
    EXPECT_EQ(policy.policy().last_observation(), core.LastObservation());
    for (size_t j = 0; j < 29; ++j) {
      EXPECT_EQ(command.q[j], static_cast<double>(offsets[index[j]]) + core.DefaultDofPos()[index[j]]);
      // Gains come from the contract by joint name, at full precision.
      EXPECT_DOUBLE_EQ(command.kp[j], 40.0 + static_cast<double>(j));
      EXPECT_DOUBLE_EQ(command.kd[j], 4.0 + 0.1 * static_cast<double>(j));
    }
  }
}

TEST(TrackerPolicyApi, GlobalTrackerReadsTheStateRootPoseOnlyWhenItIsValid) {
  const auto path = Model("tracker_global_pose_validity.onnx");
  const auto config = live_policy_config(path);  // the runtime's repeat_first_valid_obs default
  for (const bool valid : {false, true}) {
    SCOPED_TRACE(valid);
    Policy policy(config);
    auto& tracker = dynamic_cast<HolosomaTrackerPolicy&>(policy.policy());
    EXPECT_TRUE(tracker.core().UsesRootPosition());
    EXPECT_EQ(tracker.core().HistoryInitialization(), live::WbtHistoryInitialization::kZeroPad);  // the contract's
    tracker.set_root_pose_valid(valid);
    live::WbtPolicy core;
    ASSERT_TRUE(core.Initialize(path));
    auto state = robot_state();
    auto window = reference_window(5);
    policy.set_reference(&window);
    if (valid) EXPECT_THROW(policy.step(state), std::invalid_argument);  // the window needs pos
    window.pos.assign(5, {0, 0, 0});
    window.current = ReferenceFrame{window.q, window.dq, window.quat.front(), std::nullopt};
    EXPECT_THROW(policy.step(state), std::invalid_argument);  // and so does its current frame
    window.current.reset();
    for (int tick = 0; tick < 4; ++tick) {
      state.base_pos = {0.1 * tick - 1.0, 2.0, 0.78};
      state.base_lin_vel = {0.5, -0.1 * tick, 0.0};
      state.base_quat_wxyz = {std::cos(0.2), 0.0, 0.0, std::sin(0.2)};
      live::RobotObservation obs;
      obs.root_quat_wxyz = {static_cast<float>(std::cos(0.2)), 0.0f, 0.0f, static_cast<float>(std::sin(0.2))};
      if (valid) {
        obs.base_pos_w = std::array<float, 3>{};
        obs.base_lin_vel_w = std::array<float, 3>{};
        for (size_t axis = 0; axis < 3; ++axis) {
          (*obs.base_pos_w)[axis] = static_cast<float>(state.base_pos[axis]);
          (*obs.base_lin_vel_w)[axis] = static_cast<float>(state.base_lin_vel[axis]);
        }
      }
      live::WbtReferenceSequence reference;
      reference.lookahead.resize(5);
      for (size_t slot = 0; slot < 5; ++slot) {
        window.pos[slot] = {0.05 * (tick + slot), -0.02 * slot, 0.8};
        for (size_t axis = 0; axis < 3; ++axis)
          reference.lookahead[slot].root_pos_w[axis] = static_cast<float>(window.pos[slot][axis]);
      }
      reference.current = reference.lookahead.front();
      std::array<float, 29> offsets{};
      ASSERT_TRUE(core.ComputeAction(obs, reference, offsets.data()));
      policy.step(state);
      EXPECT_EQ(policy.policy().last_observation(), core.LastObservation()) << tick;
      EXPECT_EQ(core.LastObservation().back(), valid ? 1.0f : 0.0f);
    }
  }
}

TEST(TrackerPolicyApi, ExperimentConfigCheckpointsStillNeedTheRobotOrder) {
  auto config = live_policy_config(Model("sonic_flat_0p2s.onnx"));
  std::reverse(config.robot.dof_names.begin(), config.robot.dof_names.end());
  EXPECT_THROW(Policy{config}, ConfigError);
}

TEST(TrackerPolicyApi, TheTrackerRunsAtItsContractRate) {
  auto config = live_policy_config(Model("tracker_contract.onnx"));
  config.task.rl_rate = 100.0;
  EXPECT_THROW(Policy{config}, ConfigError);
}

InferenceConfig stiff_tracker_config(int ramp_steps) {
  auto config = live_policy_config(Model("tracker_contract.onnx"));
  config.robot.stiff_startup_pos = std::vector<double>(29);
  config.robot.stiff_startup_kp = std::vector<double>(29);
  config.robot.stiff_startup_kd = std::vector<double>(29);
  for (size_t j = 0; j < 29; ++j) {
    (*config.robot.stiff_startup_pos)[j] = 0.1 + 0.01 * j;
    (*config.robot.stiff_startup_kp)[j] = 100.0 + j;
    (*config.robot.stiff_startup_kd)[j] = 2.5;
  }
  config.task.init_ramp_gains = "stiff";
  config.task.init_ramp_steps = ramp_steps;
  return config;
}

TEST(TrackerPolicyApi, StiffInitRampHoldsAndEveryTrackerEngagementIsAFreshEpisode) {
  const auto config = stiff_tracker_config(4);
  Policy policy(config, /*autostart=*/false);
  live::WbtPolicy fresh;
  ASSERT_TRUE(fresh.Initialize(Model("tracker_contract.onnx")));
  auto state = robot_state();
  auto window = reference_window(5);
  for (size_t j = 0; j < 29; ++j)
    for (size_t slot = 0; slot < 5; ++slot) window.q[slot * 29 + j] = -0.2 + 0.03 * j + 0.1 * slot;
  policy.set_reference(&window);
  std::vector<double> hold(29);
  for (size_t j = 0; j < 29; ++j) hold[j] = static_cast<float>((*config.robot.stiff_startup_pos)[j]);
  auto expect_stiff = [&](const JointCommand& command, const std::vector<double>& q) {
    for (size_t j = 0; j < 29; ++j) {
      EXPECT_EQ(command.q[j], q[j]) << j;
      EXPECT_EQ(command.kp[j], 100.0 + j);
      EXPECT_EQ(command.kd[j], 2.5);
    }
  };
  expect_stiff(policy.step(state), hold);  // stopped: the stiff startup hold
  policy.command(StateCommand::INIT);
  std::vector<double> q(29);
  auto ramp_from = [&](const std::vector<double>& start, int tick) {
    const double alpha = std::min(1.0, tick / 4.0);
    for (size_t j = 0; j < 29; ++j) q[j] = start[j] + (window.q[j] - start[j]) * alpha;
    return q;
  };
  // An interrupted ramp holds the last commanded pose (STOP) and continues from it (INIT again).
  expect_stiff(policy.step(state), ramp_from(hold, 0));
  expect_stiff(policy.step(state), ramp_from(hold, 1));
  const auto partway = ramp_from(hold, 1);
  policy.command(StateCommand::STOP);
  expect_stiff(policy.step(state), partway);
  policy.command(StateCommand::INIT);
  for (int tick = 0; tick < 6; ++tick) {
    expect_stiff(policy.step(state), ramp_from(partway, tick));
    EXPECT_FALSE(policy.policy().inference_ran());
  }
  const auto ramp_end = q;

  auto expect_episode = [&](bool fresh_start) {
    if (fresh_start) fresh.Reset();
    live::RobotObservation obs;
    live::WbtReferenceSequence reference;
    reference.lookahead.resize(5);
    for (size_t j = 0; j < 29; ++j)
      for (size_t slot = 0; slot < 5; ++slot)
        reference.lookahead[slot].dof_pos[j] = static_cast<float>(window.q[slot * 29 + j]);
    reference.current = reference.lookahead.front();
    std::array<float, 29> offsets{};
    ASSERT_TRUE(fresh.ComputeAction(obs, reference, offsets.data()));
    const auto& command = policy.step(state);
    EXPECT_TRUE(policy.policy().inference_ran());
    EXPECT_EQ(policy.policy().last_observation(), fresh.LastObservation());
    EXPECT_EQ(command.kp[3], 43.0);  // the policy's own gains
  };
  policy.command(StateCommand::START);
  expect_episode(true);
  expect_episode(false);
  policy.command(StateCommand::START);  // a repeated start keeps the running episode
  expect_episode(false);
  policy.command(StateCommand::INIT);  // ignored while the policy runs
  expect_episode(false);
  const std::vector<double> tracked = policy.policy().last_command().q;
  EXPECT_NE(tracked, ramp_end);
  policy.command(StateCommand::STOP);
  expect_stiff(policy.step(state), tracked);  // the hold is the policy's last pose, not the ramp's end
  policy.command(StateCommand::START);
  expect_episode(true);
  policy.step(state);
  policy.command(StateCommand::START_MOTION_CLIP);
  expect_episode(true);
}

TEST(TrackerPolicyApi, DefaultInitRampKeepsPolicyGainsAndFiveHundredTicks) {
  for (const auto* name : {"sonic_flat_0p2s.onnx", "tracker_contract.onnx"}) {
    SCOPED_TRACE(name);
    Policy policy(live_policy_config(Model(name)), /*autostart=*/false);
    auto state = robot_state();
    state.dof_pos.assign(29, 0.5);
    auto window = reference_window(5);
    policy.set_reference(&window);
    const auto& stopped = policy.step(state);
    EXPECT_EQ(stopped.q[0], 0.5);  // no stiff hold: the measured pose with the policy's gains
    EXPECT_EQ(stopped.kp[0], 40.0);
    policy.command(StateCommand::INIT);
    policy.step(state);
    const auto& ramp = policy.step(state);
    EXPECT_DOUBLE_EQ(ramp.q[0], 0.5 + (0.0 - 0.5) / 500.0);
    EXPECT_EQ(ramp.kp[0], 40.0);
  }
  // task.init_ramp_steps sets every policy's ramp length.
  auto short_ramp = live_policy_config(Model("sonic_flat_0p2s.onnx"));
  short_ramp.task.init_ramp_steps = 10;
  Policy policy(short_ramp, /*autostart=*/false);
  auto state = robot_state();
  state.dof_pos.assign(29, 0.5);
  auto window = reference_window(5);
  policy.set_reference(&window);
  policy.command(StateCommand::INIT);
  policy.step(state);
  EXPECT_DOUBLE_EQ(policy.step(state).q[0], 0.5 + (0.0 - 0.5) / 10.0);
  auto config = live_policy_config(Model("tracker_contract.onnx"));
  config.task.init_ramp_gains = "stiff";  // without robot.stiff_startup_kp/kd
  EXPECT_THROW(Policy{config}, ConfigError);
  config.task.init_ramp_gains = "soft";
  EXPECT_THROW(Policy{config}, ConfigError);
  config.task.init_ramp_gains = "policy";
  config.task.init_ramp_steps = 0;
  EXPECT_THROW(Policy{config}, ConfigError);
}

TEST(TrackerPolicyApi, OnlyTrackerContractCheckpointsSelectTheTrackerPolicy) {
  EXPECT_TRUE(live::WbtPolicy::IsTrackerContractFile(Model("tracker_contract.onnx")));
  EXPECT_FALSE(live::WbtPolicy::IsTrackerContractFile(Model("sonic_flat_0p2s.onnx")));
  EXPECT_FALSE(live::WbtPolicy::IsTrackerContractFile(Model("missing.onnx")));
  // The contract is read from the file's metadata; a model cut off before it fails here, not later.
  std::ifstream source(Model("tracker_contract.onnx"), std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
  const std::string truncated = ::testing::TempDir() + "tracker_contract_truncated.onnx";
  std::ofstream(truncated, std::ios::binary) << bytes.substr(0, 64);  // inside the graph
  EXPECT_THROW(live::WbtPolicy::IsTrackerContractFile(truncated), std::runtime_error);
  EXPECT_THROW(Policy{live_policy_config(truncated)}, std::runtime_error);
  Policy tracker(live_policy_config(Model("tracker_contract.onnx")));
  EXPECT_EQ(tracker.policy().kind(), "HolosomaTrackerPolicy");
  Policy general(live_policy_config(Model("sonic_flat_0p2s.onnx")));
  EXPECT_EQ(general.policy().kind(), "GeneralWBTPolicy");
  // A tracker's checkpoints must all carry a contract.
  auto mixed = live_policy_config(Model("tracker_contract.onnx"));
  mixed.task.model_path.push_back(Model("sonic_flat_0p2s.onnx"));
  EXPECT_THROW(Policy{mixed}, ConfigError);
}

}  // namespace
}  // namespace holosoma
