#pragma once

#include <array>
#include <optional>

#include "holosoma_cpp/holosoma_inference_core.hpp"
#include "holosoma_cpp/policy.hpp"

namespace holosoma {

constexpr int kNumOffsets = 5;  // The 0p2s preset; other exports declare their own offsets.

struct ReferenceFrame {
  std::vector<double> q;
  std::vector<double> dq;
  std::array<double, 4> quat{1, 0, 0, 0};    // wxyz
  std::optional<std::array<double, 3>> pos;  // anchor world position, read by a global tracker only
};

// Offset-major, canonical joint order. The caller keeps this alive until it is replaced.
// For exports without lookahead, supply one frame. For legacy exports whose current
// reference differs from the first future sample, set current explicitly.
struct ReferenceWindow {
  std::vector<double> q;
  std::vector<double> dq;
  std::vector<std::array<double, 4>> quat;
  std::optional<ReferenceFrame> current;
  std::vector<std::array<double, 3>> pos;  // per slot, as ReferenceFrame::pos (empty: not supplied; then current
                                           // has none either)
};

// The public policy adapter uses the same metadata-driven implementation as live inference.
// Observation layout, history, gains, default pose and anchor FK come from the checkpoint.
class GeneralWBTPolicy : public BasePolicy {
 public:
  GeneralWBTPolicy(InferenceConfig config, PolicyContext& context);
  // Buffer lifetime only; a new clip/heading needs reset() before inference.
  void set_reference(const ReferenceWindow* window) { reference_ = window; }
  void handle_start_policy() override;
  std::vector<double> infer_observation(const std::vector<float>& obs) override;
  live::WbtPolicy& core();
  const live::WbtPolicy& core() const;
  // Whether stepped states carry a live world root pose in base_pos and base_lin_vel (world frame), as a
  // motion-capture or simulator root source provides. Off by default: a robot SDK reports neither. Only a
  // checkpoint that reads the root translation (core().UsesRootPosition()) uses it.
  void set_root_pose_valid(bool valid) { root_pose_valid_ = valid; }

 protected:
  void setup_policy(ModelSlot& slot) override;
  std::set<std::string> available_terms() const override;
  void on_policy_switched() override;
  std::vector<double> rl_inference(const RobotState& state) override;
  // Checks a loaded core before it is added; throws to reject the checkpoint.
  virtual void check_core(const live::WbtPolicy& /*core*/, const ModelSlot& /*slot*/) const {}

  const ReferenceWindow* reference() const { return reference_; }
  // The checkpoint joint of each robot joint for the most recently added model. Identity unless a tracker
  // contract names the checkpoint's joints in another order.
  const std::vector<size_t>& latest_checkpoint_index() const { return checkpoint_index_.back(); }

 private:
  const std::vector<size_t>& checkpoint_index() const;

  const ReferenceWindow* reference_ = nullptr;
  std::vector<std::unique_ptr<live::WbtPolicy>> cores_;
  std::vector<std::vector<size_t>> checkpoint_index_;
  bool root_pose_valid_ = false;
};

// Build an inference-only configuration for a metadata-complete G1 checkpoint.
InferenceConfig live_policy_config(const std::string& checkpoint, Backend backend = Backend::kCpu,
                                   int intra_op_threads = 2);

}  // namespace holosoma
