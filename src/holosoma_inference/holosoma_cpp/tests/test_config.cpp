// Preset loading and the run_policy.py-style command line.

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <functional>
#include <optional>

#include "holosoma_cpp/cli.hpp"
#include "holosoma_cpp/config.hpp"
#include "holosoma_cpp/robot_config.hpp"

namespace holosoma {
namespace {

const std::string kPresetDir = HOLOSOMA_TEST_PRESET_DIR;
const std::string kWbtModel = std::string(HOLOSOMA_TEST_REPO_ROOT) +
                              "/src/holosoma_inference/holosoma_inference/models/wbt/ppo_g1_29dof_dancing.onnx";

CliOptions parse(std::vector<std::string> args) { return parse_cli(args, kPresetDir); }

TEST(Config, PresetsLoad) {
  const auto presets = list_presets(kPresetDir);
  ASSERT_EQ(presets, (std::vector<std::string>{"g1-29dof-general-wbt", "g1-29dof-loco", "g1-29dof-wbt"}));

  const auto loco = parse({"inference:g1-29dof-loco"}).config;
  EXPECT_FALSE(loco.is_wbt());
  EXPECT_EQ(loco.robot.dof_names.size(), 29u);
  EXPECT_DOUBLE_EQ(loco.task.policy_action_scale, 0.25);
  ASSERT_TRUE(loco.secondary);
  EXPECT_TRUE(std::filesystem::exists(loco.task.model_path.at(0)));  // the bundled FastSAC safety policy

  const auto wbt = parse({"inference:g1-29dof-wbt", "--task.model-path", kWbtModel}).config;
  EXPECT_TRUE(wbt.is_wbt());
  EXPECT_TRUE(wbt.task.action_scales_by_effort_limit_over_p_gain);
  ASSERT_TRUE(wbt.robot.stiff_startup_kp);
  EXPECT_DOUBLE_EQ(wbt.robot.stiff_startup_kp->at(0), 350.0);
  ASSERT_TRUE(wbt.secondary);
  EXPECT_FALSE(wbt.secondary->is_wbt());
}

TEST(Config, RestartLeadFootAcceptsOnlyLeftRightOrEmpty) {
  EXPECT_EQ(parse({"inference:g1-29dof-loco"}).config.task.restart_lead_foot, "");
  EXPECT_EQ(parse({"inference:g1-29dof-loco", "--task.restart-lead-foot", "left"}).config.task.restart_lead_foot,
            "left");
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.restart-lead-foot", "up"}), ConfigError);
}

TEST(Config, BackendComesFromOneField) {
  EXPECT_EQ(parse({"inference:g1-29dof-loco"}).config.runtime.backend, Backend::kCpu);
  EXPECT_EQ(parse({"inference:g1-29dof-loco", "--runtime.backend", "tensorrt"}).config.runtime.backend,
            Backend::kTensorRt);
  // use_gpu predates the backend field and still has to mean cuda, so old configs keep working.
  EXPECT_EQ(parse({"inference:g1-29dof-loco", "--runtime.use-gpu", "true"}).config.runtime.backend, Backend::kCuda);
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--runtime.backend", "cpu", "--runtime.use-gpu", "true"}),
               std::runtime_error);
}

TEST(Config, OverridesFollowTyroSpelling) {
  const auto o =
      parse({"inference:g1-29dof-wbt", "--task.model-path", kWbtModel, "--task.use-sim-time",
             "--task.motion-start-timestep", "5", "--task.motion-end-timestep=40", "--task.interface", "eth0",
             "--robot.interp-gain-scale", "1.5", "--runtime.state-timeout-s", "0", "--secondary", "none"})
          .config;
  EXPECT_TRUE(o.task.use_sim_time);
  EXPECT_EQ(o.task.motion_start_timestep, 5);
  ASSERT_TRUE(o.task.motion_end_timestep);
  EXPECT_EQ(*o.task.motion_end_timestep, 40);
  EXPECT_EQ(o.task.interface, "eth0");
  EXPECT_DOUBLE_EQ(o.robot.interp_gain_scale, 1.5);
  EXPECT_DOUBLE_EQ(o.runtime.state_timeout_s, 0.0);
  EXPECT_FALSE(o.secondary);

  const auto negated = parse({"inference:g1-29dof-loco", "--task.no-use-phase"}).config;
  EXPECT_FALSE(negated.task.use_phase);
}

TEST(Config, ModelPathsAreResolvedAndListed) {
  const auto o = parse({"inference:g1-29dof-wbt", "--task.model-path", kWbtModel, kWbtModel}).config;
  ASSERT_EQ(o.task.model_path.size(), 2u);
  EXPECT_TRUE(std::filesystem::path(o.task.model_path[0]).is_absolute());
}

TEST(Config, JoystickShortcutSelectsTheWirelessController) {
  const auto o = parse({"inference:g1-29dof-loco", "--task.use-joystick"}).config;
  EXPECT_EQ(o.task.velocity_input, "interface");
  EXPECT_EQ(o.task.state_input, "interface");
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.use-joystick", "--task.velocity-input", "keyboard",
                      "--task.state-input", "interface"}),
               ConfigError);
}

TEST(Config, WbtHistoryInitializationDefaultsToRepeatFirstAndAcceptsZeroPad) {
  for (const auto* preset : {"inference:g1-29dof-loco", "inference:g1-29dof-general-wbt"}) {
    SCOPED_TRACE(preset);
    EXPECT_EQ(parse({preset, "--task.model-path", kWbtModel}).config.task.wbt_history_initialization,
              "repeat_first_valid_obs");
    EXPECT_EQ(parse({preset, "--task.model-path", kWbtModel, "--task.wbt-history-initialization", "zero_pad"})
                  .config.task.wbt_history_initialization,
              "zero_pad");
    for (const auto* bad : {"zero", "repeat_first", "ZERO_PAD"})
      EXPECT_THROW(parse({preset, "--task.model-path", kWbtModel, "--task.wbt-history-initialization", bad}),
                   ConfigError);
  }
}

TEST(Config, RejectsMistakes) {
  EXPECT_THROW(parse({}), ConfigError);
  EXPECT_THROW(parse({"inference:does-not-exist"}), ConfigError);
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.no-such-field", "1"}), ConfigError);
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.rl-rate", "fast"}), ConfigError);
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.velocity-input", "ros2"}), ConfigError);
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--task.model-path", "wandb://entity/project/run/model.onnx"}),
               ConfigError);
  EXPECT_THROW(parse({"inference:g1-29dof-wbt"}), ConfigError);  // the WBT preset ships without a model
  EXPECT_THROW(parse({"inference:g1-29dof-loco", "--robot.motor-kp", "1", "2"}), ConfigError);
}

TEST(Config, ContextualDefaultsToContinuousAndGravityFrameDistinguishesAbsentFromNull) {
  auto contextual = [](const std::function<void(YAML::Node&)>& edit) {
    YAML::Node node = YAML::LoadFile(kPresetDir + "/g1-29dof-loco.yaml");
    node["task"]["use_phase"] = false;
    node["contextual"] = YAML::Node(YAML::NodeType::Map);
    auto section = node["contextual"];
    edit(section);
    return *parse_inference_config(node, kPresetDir).contextual;
  };
  // Absent and null both select the continuous velocity command; a discretizer selects primitives.
  EXPECT_FALSE(contextual([](YAML::Node&) {}).discretizer);
  EXPECT_FALSE(contextual([](YAML::Node&) {}).require_climb_head);
  EXPECT_FALSE(contextual([](YAML::Node& c) { c["discretizer"] = YAML::Null; }).discretizer);
  EXPECT_EQ(contextual([](YAML::Node& c) { c["discretizer"] = "simple"; }).discretizer,
            std::optional<std::string>("simple"));
  EXPECT_EQ(contextual([](YAML::Node& c) { c["discretizer"] = "nearest_primitive"; }).discretizer,
            std::optional<std::string>("nearest_primitive"));
  // The gravity frame is unset unless given; an empty list is an explicit IMU frame.
  EXPECT_FALSE(contextual([](YAML::Node&) {}).imu_to_obs_joint_chain);
  EXPECT_FALSE(contextual([](YAML::Node& c) { c["imu_to_obs_joint_chain"] = YAML::Null; }).imu_to_obs_joint_chain);
  const auto empty =
      contextual([](YAML::Node& c) { c["imu_to_obs_joint_chain"] = YAML::Node(YAML::NodeType::Sequence); });
  ASSERT_TRUE(empty.imu_to_obs_joint_chain);
  EXPECT_TRUE(empty.imu_to_obs_joint_chain->empty());
}

}  // namespace
}  // namespace holosoma

TEST(RobotConfigDefaults, ResolvesNestedTagsWithZeroForUnspecifiedJoints) {
  const nlohmann::json robot{{"dof_names", {"a", "b", "c"}},
                             {"joint_tags", {{"#arms", {"#left", "b"}}, {"#left", {"a"}}}},
                             {"init_state", {{"default_joint_positions", {{"#arms", 0.25f}}}}}};
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {"a", "b", "c"}), (std::vector<float>{0.25f, 0.25f, 0.0f}));
  auto invalid = robot;
  invalid["init_state"]["default_joint_positions"]["a"] = 1.0f;
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(invalid, {"a", "b", "c"}), std::invalid_argument);
  invalid = robot;
  invalid["joint_tags"]["#left"] = {"#arms"};
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(invalid, {"a", "b", "c"}), std::invalid_argument);
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(robot, {"b", "a", "c"}), std::invalid_argument);
}

TEST(RobotConfigDefaults, CanonicalExportResolvesItsSourceOrderByName) {
  const nlohmann::json robot{{"dof_names", {"b", "a", "c"}},
                             {"init_state", {{"default_joint_angles", {{"a", 0.5f}, {"b", 0.25f}, {"c", 0.0f}}}}}};
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {"a", "b", "c"}, {"b", "a", "c"}),
            (std::vector<float>{0.5f, 0.25f, 0.0f}));
  // Without the declaration the same permutation is still rejected.
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(robot, {"a", "b", "c"}), std::invalid_argument);
  // The declared source order must be the saved order and a permutation of the ONNX order.
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(robot, {"a", "b", "c"}, {"a", "b", "c"}), std::invalid_argument);
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(robot, {"a", "b", "d"}, {"b", "a", "c"}), std::invalid_argument);
}

TEST(RobotConfigDefaults, AllUsesCurrentNamesAndDiscardsSavedMembership) {
  const nlohmann::json robot{{"dof_names", {"b", "added", "a"}},
                             {"joint_tags", {{"#all", {"obsolete"}}, {"#whole", {"#all"}}}},
                             {"init_state", {{"default_joint_positions", {{"#whole", 0.25f}}}}}};
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {"b", "added", "a"}),
            (std::vector<float>{0.25f, 0.25f, 0.25f}));
  EXPECT_EQ(robot["joint_tags"]["#all"], nlohmann::json::array({"obsolete"}));
  auto overlap = robot;
  overlap["init_state"]["default_joint_positions"]["a"] = 0.25f;
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(overlap, {"b", "added", "a"}), std::invalid_argument);
}

TEST(RobotConfigDefaults, AllNeedsNoDeclarationAndCanSelectZeroDofs) {
  const nlohmann::json robot{{"dof_names", {"b", "a"}},
                             {"init_state", {{"default_joint_positions", {{"#all", 0.25f}}}}}};
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {"b", "a"}), (std::vector<float>{0.25f, 0.25f}));
  auto empty = robot;
  empty["dof_names"] = nlohmann::json::array();
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(empty, {}), (std::vector<float>{}));
  empty["init_state"]["default_joint_positions"] = {{"missing", 0.25f}};
  EXPECT_THROW(holosoma::ResolveDefaultDofPositions(empty, {}), std::invalid_argument);
}

TEST(RobotConfigDefaults, TagDefinitionsUseSetMembership) {
  nlohmann::json robot = {
      {"dof_names", {"b", "c", "a"}},
      {"joint_tags", {{"#left", {"c", "a", "c"}}, {"#right", {"b"}}, {"#whole_left", {"a", "#left"}}}},
      {"init_state", {{"default_joint_positions", {{"#whole_left", 0.7f}, {"#right", -0.2f}}}}}};
  const auto original = robot;
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {}), (std::vector<float>{-0.2f, 0.7f, 0.7f}));
  robot["joint_tags"]["#left"] = {"a", "c"};
  robot["joint_tags"]["#whole_left"] = {"#left", "a", "#left"};
  EXPECT_EQ(holosoma::ResolveDefaultDofPositions(robot, {}), (std::vector<float>{-0.2f, 0.7f, 0.7f}));
  EXPECT_EQ(original["joint_tags"]["#left"], nlohmann::json::array({"c", "a", "c"}));
}
