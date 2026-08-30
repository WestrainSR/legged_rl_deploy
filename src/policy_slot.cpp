#include "legged_rl_deploy/policy_slot.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "external/dex1_device.hpp"
#include "legged_rl_deploy/motion/cnpy.h"
#include "legged_rl_deploy/motion/local_mimic_adapter.h"
#include "legged_rl_deploy/motion/redis_mimic_adapter.h"
#include "legged_rl_deploy/policy/policy_factory.h"
#include <legged_base/Utils.h>

namespace legged_rl_deploy {

namespace {

constexpr std::array<float, 4> kDex1ObservationScale{
    1.0f / 1.08f, 1.0f / 1.08f,
    1.0f / 125.0f, 1.0f / 125.0f};
constexpr std::array<float, 6> kDex1ObservationScaleWithPosition{
    1.0f / 3.58f, 1.0f / 3.58f, 1.0f / 1.08f, 1.0f / 1.08f,
    1.0f / 125.0f, 1.0f / 125.0f};
constexpr size_t kGraspReferenceJointCount = 33;
constexpr std::array<size_t, 29> kGraspBodyReferenceIds{
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 30};
constexpr float kGraspResidualSmoothingAlpha = 0.85f;
constexpr float kGraspResidualMaxStepRad = 0.40f;
constexpr float kGraspDex1ScaleM = 0.004f;
constexpr float kGraspDex1SmoothingAlpha = 0.85f;
constexpr float kGraspDex1MaxStepM = 0.010f;
constexpr float kGraspDex1MinPositionM = -0.0131f;
constexpr float kGraspDex1MaxPositionM = 0.0158f;

std::vector<float> quatToRpy(const Eigen::Quaterniond& q_in) {
  const double x = q_in.x();
  const double y = q_in.y();
  const double z = q_in.z();
  const double w = q_in.w();

  const double t0 = 2.0 * (w * x + y * z);
  const double t1 = 1.0 - 2.0 * (x * x + y * y);
  const double roll = std::atan2(t0, t1);

  double t2 = 2.0 * (w * y - z * x);
  t2 = std::clamp(t2, -1.0, 1.0);
  const double pitch = std::asin(t2);

  const double t3 = 2.0 * (w * z + x * y);
  const double t4 = 1.0 - 2.0 * (y * y + z * z);
  const double yaw = std::atan2(t3, t4);

  return {static_cast<float>(roll), static_cast<float>(pitch),
          static_cast<float>(yaw)};
}

size_t maxLag(const std::vector<size_t>& lags) {
  if (lags.empty()) return 0;
  return *std::max_element(lags.begin(), lags.end());
}

} // namespace

class GraspReferenceMotion {
public:
  GraspReferenceMotion(const std::string& file,
                       const std::vector<size_t>& joint_ids_map,
                       size_t joint_count, size_t phase_count,
                       size_t phase_transition_frames, float policy_dt)
      : joint_count_(joint_count), phase_count_(phase_count),
        phase_transition_frames_(phase_transition_frames),
        policy_dt_(policy_dt) {
    if (joint_count_ == 0 || joint_ids_map.size() != joint_count_) {
      throw std::runtime_error(
          "[GraspReferenceMotion] joint map must match robot joint count");
    }
    if (phase_count_ == 0 || !std::isfinite(policy_dt_) || policy_dt_ <= 0.0f) {
      throw std::runtime_error(
          "[GraspReferenceMotion] invalid phase count or policy_dt");
    }

    const cnpy::npz_t arrays = cnpy::npz_load(file);
    const auto require = [&](const std::string& name) -> const cnpy::NpyArray& {
      const auto it = arrays.find(name);
      if (it == arrays.end()) {
        throw std::runtime_error("[GraspReferenceMotion] missing array " + name);
      }
      return it->second;
    };
    const auto& joint_pos = require("joint_pos");
    const auto& joint_vel = require("joint_vel");
    const auto& phase_id = require("phase_id");
    if (joint_pos.shape.size() != 2 || joint_vel.shape != joint_pos.shape ||
        joint_pos.word_size != sizeof(float) ||
        joint_vel.word_size != sizeof(float) || joint_pos.shape[0] == 0 ||
        phase_id.shape.size() != 1 || phase_id.shape[0] != joint_pos.shape[0]) {
      throw std::runtime_error(
          "[GraspReferenceMotion] reference arrays have invalid shape or dtype");
    }

    frame_count_ = joint_pos.shape[0];
    const size_t source_joint_count = joint_pos.shape[1];
    positions_.resize(frame_count_ * joint_count_);
    velocities_.resize(frame_count_ * joint_count_);
    const float* positions = joint_pos.data<float>();
    const float* velocities = joint_vel.data<float>();
    for (size_t frame = 0; frame < frame_count_; ++frame) {
      for (size_t joint = 0; joint < joint_count_; ++joint) {
        const size_t source_joint = joint_ids_map[joint];
        if (source_joint >= source_joint_count) {
          throw std::runtime_error(
              "[GraspReferenceMotion] joint map exceeds reference joint count");
        }
        positions_[frame * joint_count_ + joint] =
            positions[frame * source_joint_count + source_joint];
        const size_t velocity_index =
            joint_vel.fortran_order
                ? source_joint * frame_count_ + frame
                : frame * source_joint_count + source_joint;
        velocities_[frame * joint_count_ + joint] =
            velocities[velocity_index];
      }
    }

    phase_ids_.resize(frame_count_);
    for (size_t frame = 0; frame < frame_count_; ++frame) {
      const int64_t value = readInteger(phase_id, frame);
      if (value < 0 || static_cast<size_t>(value) >= phase_count_) {
        throw std::runtime_error(
            "[GraspReferenceMotion] phase_id is outside configured range");
      }
      phase_ids_[frame] = static_cast<size_t>(value);
    }

    const auto time_it = arrays.find("time_s");
    if (time_it != arrays.end()) {
      const auto& time = time_it->second;
      if (time.shape.size() != 1 || time.shape[0] != frame_count_ ||
          time.word_size != sizeof(float)) {
        throw std::runtime_error(
            "[GraspReferenceMotion] time_s must be float32 [frames]");
      }
      times_.assign(time.data<float>(), time.data<float>() + frame_count_);
      for (size_t i = 0; i < times_.size(); ++i) {
        if (!std::isfinite(times_[i]) ||
            (i > 0 && times_[i] <= times_[i - 1])) {
          throw std::runtime_error(
              "[GraspReferenceMotion] time_s must be finite and increasing");
        }
      }
    }
  }

  void reset() {
    frame_ = 0;
    elapsed_sec_ = times_.empty() ? 0.0f : times_.front();
  }

  void readPosition(std::vector<float>& reference) const {
    reference.resize(joint_count_);
    const size_t offset = frame_ * joint_count_;
    std::copy_n(positions_.begin() + offset, joint_count_, reference.begin());
  }

  void readInitialPosition(std::vector<float>& reference) const {
    reference.resize(joint_count_);
    std::copy_n(positions_.begin(), joint_count_, reference.begin());
  }

  void read(std::vector<float>& reference, std::vector<float>& phase) const {
    reference.resize(joint_count_ * 2);
    const size_t offset = frame_ * joint_count_;
    std::copy_n(positions_.begin() + offset, joint_count_, reference.begin());
    std::copy_n(velocities_.begin() + offset, joint_count_,
                reference.begin() + joint_count_);

    phase.assign(phase_count_ + 1, 0.0f);
    const size_t current_phase = phase_ids_[frame_];
    float next_weight = 0.0f;
    if (phase_transition_frames_ > 0 && current_phase + 1 < phase_count_) {
      size_t phase_end = frame_ + 1;
      while (phase_end < frame_count_ &&
             phase_ids_[phase_end] == current_phase) {
        ++phase_end;
      }
      const size_t remaining = phase_end - frame_;
      const float numerator =
          static_cast<float>(phase_transition_frames_) -
          static_cast<float>(remaining) + 1.0f;
      next_weight = std::clamp(
          numerator / static_cast<float>(phase_transition_frames_), 0.0f, 1.0f);
    }
    phase[current_phase] = 1.0f - next_weight;
    if (next_weight > 0.0f) phase[current_phase + 1] = next_weight;
    phase.back() = frame_count_ == 1
                       ? 1.0f
                       : static_cast<float>(frame_) /
                             static_cast<float>(frame_count_ - 1);
  }

  void advance() {
    if (frame_ + 1 >= frame_count_) return;
    if (times_.empty()) {
      ++frame_;
      return;
    }
    elapsed_sec_ = std::min(elapsed_sec_ + policy_dt_, times_.back());
    const auto next = std::upper_bound(times_.begin(), times_.end(),
                                       elapsed_sec_ + 1.0e-6f);
    frame_ = next == times_.begin()
                 ? 0
                 : static_cast<size_t>(std::distance(times_.begin(), next) - 1);
  }

private:
  static int64_t readInteger(const cnpy::NpyArray& array, size_t index) {
    switch (array.word_size) {
      case 1:
        return array.data<int8_t>()[index];
      case 2:
        return array.data<int16_t>()[index];
      case 4:
        return array.data<int32_t>()[index];
      case 8:
        return array.data<int64_t>()[index];
      default:
        throw std::runtime_error(
            "[GraspReferenceMotion] phase_id must use an integer dtype");
    }
  }

  size_t joint_count_ = 0;
  size_t phase_count_ = 0;
  size_t phase_transition_frames_ = 0;
  float policy_dt_ = 0.02f;
  size_t frame_count_ = 0;
  size_t frame_ = 0;
  float elapsed_sec_ = 0.0f;
  std::vector<float> positions_;
  std::vector<float> velocities_;
  std::vector<size_t> phase_ids_;
  std::vector<float> times_;
};

PolicySlot::PolicySlot(const std::string& name, const YAML::Node& policyNode,
                       const LeggedModel& model, rclcpp::Node& node,
                       Dex1Device* dex1_device)
    : name_(name), policyNode_(policyNode), robot_model_(model), node_(node),
      dex1_device_(dex1_device) {}

PolicySlot::~PolicySlot() = default;

void PolicySlot::init() {
  const auto& pnode = policyNode_;

  const std::string backend = pnode["backend"].as<std::string>("ort");
  const std::string model_path =
      legged_base::getEnv("WORKSPACE") + "/" + pnode["model_path"].as<std::string>();

  policy_runner_ = makePolicyRunner(backend);
  policy_runner_->load(model_path, pnode);
  const YAML::Node model = pnode["model"];
  const YAML::Node states = model ? model["states"] : YAML::Node();
  const YAML::Node history = states ? states["history"] : YAML::Node();
  if (history && history["shape"] && history["shape"].IsSequence() &&
      history["shape"].size() == 3) {
    history_frame_dim_ = history["shape"][2].as<size_t>();
  }
  repeat_first_history_ =
      history && history["initialization"].as<std::string>("zeros") ==
          "repeat_first";
  input_dim_ = policy_runner_->observationDim();
  output_dim_ = policy_runner_->actionDim();
  if (input_dim_ == 0) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] model requires an observations input");
  }
  std::cout << "[PolicySlot:" << name_ << "] Policy loaded (" << backend << ")."
            << std::endl;

  input_buf_.assign(input_dim_, 0.0f);
  raw_output_.assign(output_dim_, 0.0f);

  policy_dt_ = pnode["policy_dt"].as<float>(0.02f);
  joint_ids_map_ = pnode["joint_ids_map"].as<std::vector<size_t>>();
  stiffness_ = pnode["stiffness"].as<std::vector<float>>();
  damping_ = pnode["damping"].as<std::vector<float>>();
  output_buf_.assign(joint_ids_map_.size(), 0.0f);
  last_action_.assign(output_dim_, 0.0f);

  if (pnode["commands"]) {
    for (auto it = pnode["commands"].begin(); it != pnode["commands"].end(); ++it) {
      const std::string cname = it->first.as<std::string>();
      auto maybe = Processor::TryLoad(it->second);
      if (maybe) commands_.emplace(cname, std::move(*maybe));
    }
    const YAML::Node base_velocity = pnode["commands"]["base_velocity"];
    if (base_velocity) {
      if (!base_velocity.IsMap()) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] commands.base_velocity must be a map");
      }
      const YAML::Node rate_limit = base_velocity["rate_limit"];
      if (rate_limit) {
        velocity_rate_limit_ = rate_limit.as<std::vector<float>>();
        if ((velocity_rate_limit_.size() != 2 &&
             velocity_rate_limit_.size() != 3) ||
            std::any_of(velocity_rate_limit_.begin(), velocity_rate_limit_.end(),
                        [](float value) {
                          return !std::isfinite(value) || value <= 0.0f;
                        })) {
          throw std::runtime_error(
              "[PolicySlot:" + name_ +
              "] base_velocity.rate_limit must contain two or three finite positive values");
        }
      }
    }
  }

  if (pnode["actions"]) {
    for (auto it = pnode["actions"].begin(); it != pnode["actions"].end(); ++it) {
      const std::string aname = it->first.as<std::string>();
      auto maybe = Processor::TryLoad(it->second);
      if (maybe) actions_.emplace(aname, std::move(*maybe));
    }
  }

  const YAML::Node observations = pnode["observations"];
  if (!observations || !observations.IsMap()) {
    throw std::runtime_error("[PolicySlot:" + name_ + "] observations missing");
  }
  if (observations["stack"]) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] observations.stack is no longer supported; use "
                             "term length/order/history_warmup or observations.assemble");
  }
  if (observations["layout"]) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] observations.layout is no longer supported; use "
                             "observations.assemble");
  }
  if (observations["history_warmup"]) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] observations.history_warmup moved to each term or "
                             "assemble block");
  }

  registryObsTerms(observations["terms"]);
  for (const auto& term : obs_terms_) {
    if (term.name == "velocity_commands") {
      velocity_command_.assign(term.dim, 0.0f);
      if (!velocity_rate_limit_.empty() &&
          velocity_rate_limit_.size() != velocity_command_.size()) {
        throw std::runtime_error(
            "[PolicySlot:" + name_ +
            "] base_velocity.rate_limit dimension must match velocity_commands");
      }
      break;
    }
  }
  parseAssemble(observations);
  computeTermHistoryCapacities();
  initGraspObservation();
  initMimicSource();
  initExternalInputs();
  if (has_dex1_input_) {
    dex1_action_.assign(kDex1Dof, 0.0f);
  }
  const size_t required_dim =
      joint_ids_map_.size() + (has_dex1_input_ ? dex1_action_.size() : 0);
  const bool invalid_dim = has_dex1_input_ ? output_dim_ != required_dim
                                           : output_dim_ < required_dim;
  if (invalid_dim) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] model action dimension does not match required outputs");
  }
  if (grasp_reference_motion_) {
    if (!dex1_device_ || joint_ids_map_.size() != 29 || output_dim_ != 31) {
      throw std::runtime_error(
          "[PolicySlot:" + name_ +
          "] grasp policy requires 29 G1 actions, 2 Dex1 actions, and a Dex1 device");
    }
  }

  std::cout << "[PolicySlot:" << name_ << "] init done. input_dim=" << input_dim_
            << " output_dim=" << output_dim_ << std::endl;
}

void PolicySlot::reset(const LeggedState& state) {
  std::fill(input_buf_.begin(), input_buf_.end(), 0.0f);
  gait_phase_motion_active_ = false;
  gait_phase_elapsed_sec_ = 0.0f;
  std::fill(last_action_.begin(), last_action_.end(), 0.0f);
  std::fill(obs_now_.begin(), obs_now_.end(), 0.0f);
  std::fill(velocity_command_.begin(), velocity_command_.end(), 0.0f);
  for (auto& now : term_now_) std::fill(now.begin(), now.end(), 0.0f);
  for (auto& hist : term_hist_) hist.clear();
  has_valid_output_ = false;
  policy_runner_->reset();
  for (auto& external : external_inputs_) external.second->reset();
  history_warmup_pending_ = repeat_first_history_;

  const auto& q = state.joint_pos();
  for (size_t i = 0; i < joint_ids_map_.size(); ++i) {
    const size_t j = joint_ids_map_[i];
    if (j < static_cast<size_t>(q.size())) {
      output_buf_[i] = static_cast<float>(q[j]);
      continue;
    }
    output_buf_[i] = 0.0f;
  }

  if (mimic_source_) {
    mimic_source_->reset(state, policy_dt_);
  }
  if (grasp_reference_motion_) {
    grasp_reference_motion_->reset();
    std::fill(grasp_smoothed_residual_.begin(), grasp_smoothed_residual_.end(),
              0.0f);
    grasp_dex1_smoothed_residual_.fill(0.0f);
    grasp_action_initialized_ = false;
  }

  std::cout << "[PolicySlot:" << name_ << "] reset." << std::endl;
}

void PolicySlot::registryObsTerms(YAML::Node node) {
  obs_terms_.clear();
  obs_term_indices_.clear();
  term_default_lags_.clear();
  has_mimic_term_ = false;
  has_grasp_observation_ = false;
  mimic_params_ = YAML::Node();

  if (!node || !node.IsMap()) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] observations.terms missing or not a map");
  }

  size_t off = 0;
  for (auto it = node.begin(); it != node.end(); ++it) {
    ObsTerm t;
    t.name = it->first.as<std::string>();

    YAML::Node term_node = it->second;
    t.params = term_node["params"];
    if (!t.params || t.params.IsNull()) {
      t.params = YAML::Node(YAML::NodeType::Map);
    }

    calculateObsTerm(t);
    t.offset = off;
    off += t.dim;

    t.has_default_length = static_cast<bool>(term_node["length"]);
    t.default_length = term_node["length"].as<size_t>(1);
    if (t.default_length == 0) {
      throw std::runtime_error("[PolicySlot:" + name_ + "] observations.terms." + t.name +
                               ".length must be > 0");
    }
    t.default_order = parseOrderSpec(term_node["order"]);
    t.default_history_warmup =
        parseWarmup(term_node["history_warmup"], HistoryWarmupMode::RepeatFirst);

    if (t.default_order.mode == OrderMode::Explicit && t.has_default_length &&
        t.default_length != t.default_order.lags.size()) {
      throw std::runtime_error("[PolicySlot:" + name_ + "] observations.terms." + t.name +
                               ".length must match explicit order size");
    }

    auto maybe = Processor::TryLoad(term_node);
    if (maybe) t.proc = std::move(*maybe);

    obs_term_indices_.emplace(t.name, obs_terms_.size());
    if (t.name == "mimic") {
      has_mimic_term_ = true;
      mimic_params_ = t.params;
    } else if (t.name == "grasp_observation") {
      has_grasp_observation_ = true;
    }
    obs_terms_.push_back(std::move(t));
  }

  obs_dim_ = off;
  obs_now_.assign(obs_dim_, 0.0f);
  term_now_.assign(obs_terms_.size(), {});
  term_zero_.assign(obs_terms_.size(), {});
  term_hist_.assign(obs_terms_.size(), {});
  term_history_capacity_.assign(obs_terms_.size(), 0);
  term_default_lags_.reserve(obs_terms_.size());

  for (size_t i = 0; i < obs_terms_.size(); ++i) {
    const auto& term = obs_terms_[i];
    term_now_[i].assign(term.dim, 0.0f);
    term_zero_[i].assign(term.dim, 0.0f);
    term_default_lags_.push_back(resolveLags(term.default_order, term.default_length));
  }
}

void PolicySlot::calculateObsTerm(ObsTerm& term) {
  if (term.name == "constants") {
    if (!term.params || !term.params["vec"]) {
      throw std::runtime_error("[PolicySlot:" + name_ + "] constants requires params.vec");
    }
    term.dim = term.params["vec"].as<std::vector<float>>().size();
    return;
  }

  if (term.name == "joystick_buttons") {
    if (!term.params || !term.params["keys"]) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] joystick_buttons requires params.keys");
    }
    term.dim = term.params["keys"].as<std::vector<std::string>>().size();
    return;
  }

  if (term.name == "mimic") {
    const bool has_terms = term.params["terms"] && term.params["terms"].IsSequence();
    const std::vector<std::string> mimic_terms = loadMimicTerms(term.params);
    size_t inferred = 0;
    for (const auto& t : mimic_terms) {
      if (t == "joint_pos" || t == "joint_vel") {
        inferred += robot_model_.nJoints();
      } else if (t == "motion_anchor_ori_b") {
        inferred += 6;
      } else {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] mimic.params.terms contains unsupported term: " + t);
      }
    }

    if (term.params["dim"]) {
      term.dim = term.params["dim"].as<size_t>();
      if (term.dim == 0) {
        throw std::runtime_error("[PolicySlot:" + name_ + "] mimic.params.dim must be > 0");
      }
      if (has_terms && term.dim != inferred) {
        throw std::runtime_error(
            "[PolicySlot:" + name_ + "] mimic.params.dim mismatch: inferred=" +
            std::to_string(inferred) + " cfg=" + std::to_string(term.dim));
      }
    } else {
      term.dim = inferred;
    }
    return;
  }

  if (term.name == "grasp_observation") {
    const size_t phase_count = term.params["phase_count"].as<size_t>(13);
    const size_t state_joint_count =
        joint_ids_map_.size() + 2 * kDex1Dof;
    const size_t inferred = state_joint_count * 4 + 6 + output_dim_ +
                            phase_count + 1;
    term.dim = term.params["dim"].as<size_t>(inferred);
    if (term.dim != inferred) {
      throw std::runtime_error(
          "[PolicySlot:" + name_ +
          "] grasp_observation dim mismatch: inferred=" +
          std::to_string(inferred) + " cfg=" + std::to_string(term.dim));
    }
    return;
  }

  if (term.name == "gait_phase_2") term.dim = 2;
  if (term.name == "hop_command") term.dim = 1;
  if (term.name == "base_pos") term.dim = 3;
  if (term.name == "base_quat_w") term.dim = 4;
  if (term.name == "base_lin_vel_W") term.dim = 3;
  if (term.name == "base_lin_vel_B") term.dim = 3;
  if (term.name == "base_ang_vel_W") term.dim = 3;
  if (term.name == "base_ang_vel_B") term.dim = 3;
  if (term.name == "projected_gravity") term.dim = 3;
  if (term.name == "eulerZYX_rpy") term.dim = 3;
  if (term.name == "roll_pitch") term.dim = 2;
  if (term.name == "velocity_commands") {
    term.dim = term.params["dim"].as<size_t>(3);
    if (term.dim != 2 && term.dim != 3) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] velocity_commands dim must be 2 or 3");
    }
  }
  if (term.name == "joint_pos") term.dim = robot_model_.nJoints();
  if (term.name == "joint_vel") term.dim = robot_model_.nJoints();
  if (term.name == "last_action") term.dim = output_dim_;

  if (term.dim == 0) {
    throw std::runtime_error("[PolicySlot:" + name_ + "] Unknown obs term: " + term.name);
  }
}

void PolicySlot::parseAssemble(const YAML::Node& observations) {
  assemble_blocks_.clear();
  use_assemble_ = false;

  const YAML::Node assemble = observations["assemble"];
  if (!assemble) {
    size_t expected_dim = 0;
    for (size_t i = 0; i < obs_terms_.size(); ++i) {
      expected_dim += obs_terms_[i].dim * term_default_lags_[i].size();
    }
    if (expected_dim != input_dim_) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] input_dim mismatch: default term-major expected=" +
                               std::to_string(expected_dim) + " cfg input_dim=" +
                               std::to_string(input_dim_));
    }
    return;
  }

  if (!assemble.IsSequence() || assemble.size() == 0) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] observations.assemble must be a non-empty sequence");
  }

  use_assemble_ = true;
  size_t expected_dim = 0;
  for (const auto& bnode : assemble) {
    if (!bnode.IsMap()) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] each observations.assemble block must be a map");
    }

    AssembleBlock block;
    const YAML::Node terms = bnode["terms"];
    if (!terms || !terms.IsSequence() || terms.size() == 0) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] assemble block requires non-empty terms sequence");
    }

    for (const auto& tnode : terms) {
      const std::string tname = tnode.as<std::string>();
      const auto it = obs_term_indices_.find(tname);
      if (it == obs_term_indices_.end()) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] assemble block unknown term: " + tname);
      }
      block.term_indices.push_back(it->second);
      block.dim += obs_terms_[it->second].dim;
    }

    block.order = parseOrderSpec(bnode["order"]);
    block.has_length = static_cast<bool>(bnode["length"]);
    block.length = bnode["length"].as<size_t>(1);
    if (block.length == 0) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] assemble block length must be > 0");
    }
    if (block.order.mode == OrderMode::Explicit && block.has_length &&
        block.length != block.order.lags.size()) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] assemble block length must match explicit order size");
    }

    block.history_warmup =
        parseWarmup(bnode["history_warmup"], HistoryWarmupMode::RepeatFirst);
    block.lags = resolveLags(block.order, block.length);
    expected_dim += block.dim * block.lags.size();
    assemble_blocks_.push_back(std::move(block));
  }

  if (expected_dim != input_dim_) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] input_dim mismatch: assemble expected=" +
                             std::to_string(expected_dim) + " cfg input_dim=" +
                             std::to_string(input_dim_));
  }
}

void PolicySlot::computeTermHistoryCapacities() {
  term_history_capacity_.assign(obs_terms_.size(), 0);

  for (size_t i = 0; i < obs_terms_.size(); ++i) {
    term_history_capacity_[i] = maxLag(term_default_lags_[i]);
  }

  for (const auto& block : assemble_blocks_) {
    const size_t block_max_lag = maxLag(block.lags);
    for (const size_t term_idx : block.term_indices) {
      term_history_capacity_[term_idx] =
          std::max(term_history_capacity_[term_idx], block_max_lag);
    }
  }
}

void PolicySlot::initGraspObservation() {
  if (!has_grasp_observation_) return;

  const YAML::Node term = policyNode_["observations"]["terms"]
                              ["grasp_observation"];
  const YAML::Node params = term["params"];
  const std::string path = policyNode_["reference_motion_path"]
                               .as<std::string>("");
  if (path.empty()) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] grasp_observation requires reference_motion_path");
  }
  const size_t phase_count = params["phase_count"].as<size_t>(13);
  const size_t transition_frames =
      params["phase_transition_frames"].as<size_t>(0);
  if (phase_count == 0) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] grasp_observation phase_count must be > 0");
  }
  const std::string resolved_path =
      legged_base::getEnv("WORKSPACE") + "/" + path;
  // Preserve the NPZ's 33-joint observation order. The action path selects
  // the 29 G1 joints explicitly and uses the remaining four as Dex1 references.
  std::vector<size_t> reference_joint_ids(33);
  for (size_t i = 0; i < reference_joint_ids.size(); ++i) {
    reference_joint_ids[i] = i;
  }
  grasp_reference_motion_ = std::make_unique<GraspReferenceMotion>(
      resolved_path, reference_joint_ids, reference_joint_ids.size(), phase_count,
      transition_frames, policy_dt_);

  if (params["default_joint_position"]) {
    grasp_observation_default_position_ =
        params["default_joint_position"].as<std::vector<float>>();
  } else {
    grasp_reference_motion_->readInitialPosition(
        grasp_observation_default_position_);
  }
  if (grasp_observation_default_position_.size() !=
          kGraspReferenceJointCount ||
      !std::all_of(grasp_observation_default_position_.begin(),
                   grasp_observation_default_position_.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::runtime_error(
        "[PolicySlot:" + name_ +
        "] grasp default_joint_position must contain 33 finite values");
  }

  const YAML::Node action = policyNode_["actions"]["JointPositionAction"];
  if (!action || !action["scale"]) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] grasp action requires JointPositionAction.scale");
  }
  grasp_action_scale_ = action["scale"].as<std::vector<float>>();
  if (grasp_action_scale_.size() != joint_ids_map_.size()) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] grasp action scale must match the 29 G1 joints");
  }
  grasp_smoothed_residual_.assign(joint_ids_map_.size(), 0.0f);
}

void PolicySlot::initMimicSource() {
  if (!has_mimic_term_) return;

  const std::string source = mimic_params_["source"].as<std::string>("local");
  const size_t mimic_dim = getObsTermByName("mimic").dim;

  if (source == "local") {
    const YAML::Node local = mimic_params_["local"];
    if (!local || !local.IsMap()) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] mimic.params.local is required for source=local");
    }

    LocalMimicAdapter::Config cfg;
    cfg.file = legged_base::getEnv("WORKSPACE") + "/" + local["file"].as<std::string>();
    cfg.fps = local["fps"].as<float>(50.0f);
    cfg.time_start = local["time_start"].as<float>(0.0f);
    cfg.time_end = local["time_end"].as<float>(-1.0f);
    cfg.hardware_order = local["hardware_order"].as<bool>(true);
    cfg.terms = loadMimicTerms(mimic_params_);

    mimic_source_ = std::make_unique<LocalMimicAdapter>(cfg, robot_model_, joint_ids_map_,
                                                         mimic_dim);
    std::cout << "[PolicySlot:" << name_ << "] mimic source: local" << std::endl;
    return;
  }

  if (source == "redis") {
    const YAML::Node redis = mimic_params_["redis"];
    if (!redis || !redis.IsMap()) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] mimic.params.redis is required for source=redis");
    }

    RedisMimicAdapter::Config cfg;
    cfg.host = redis["host"].as<std::string>("127.0.0.1");
    cfg.port = redis["port"].as<int>(6379);
    cfg.db = redis["db"].as<int>(0);
    cfg.key = redis["key"].as<std::string>();
    cfg.timeout_ms = redis["timeout_ms"].as<int>(5);
    cfg.fallback = redis["fallback"].as<std::string>("hold_last");
    cfg.motion_start_trigger = redis["motion_start_trigger"].as<std::string>("");
    if (redis["init"] && redis["init"].IsSequence()) {
      cfg.init = redis["init"].as<std::vector<float>>();
    }

    mimic_source_ = std::make_unique<RedisMimicAdapter>(cfg, mimic_dim);
    std::cout << "[PolicySlot:" << name_ << "] mimic source: redis" << std::endl;
    return;
  }

  throw std::runtime_error("[PolicySlot:" + name_ +
                           "] mimic.params.source must be local or redis");
}

void PolicySlot::initExternalInputs() {
  runtime_inputs_.clear();
  external_input_buffers_.clear();
  external_inputs_.clear();
  has_dex1_input_ = false;

  const YAML::Node configs = policyNode_["external_inputs"];
  std::unordered_set<std::string> configured_names;
  for (const auto& input : policy_runner_->runtimeInputSpecs()) {
    if (input.source == "observations") {
      runtime_inputs_.push_back({input.source, input_buf_.data(), input_buf_.size()});
      continue;
    }
    constexpr const char* prefix = "external.";
    if (input.source.rfind(prefix, 0) != 0) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] unsupported runtime input " + input.source);
    }
    const std::string external_name =
        input.source.substr(std::char_traits<char>::length(prefix));
    const YAML::Node config = configs ? configs[external_name] : YAML::Node();
    if (!config) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] missing external_inputs." + external_name);
    }
    configured_names.emplace(external_name);
    if (external_name == "dex1") {
      if (!dex1_device_) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] external.dex1 requires a top-level dex1 device");
      }
      if (input.size != kDex1InputDim) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] external.dex1 must have six values");
      }
      has_dex1_input_ = true;
      runtime_inputs_.push_back(
          {input.source, dex1_input_.data(), dex1_input_.size()});
    } else {
      auto inserted = external_input_buffers_.emplace(
          input.source, std::vector<float>(input.size, 0.0f));
      external_inputs_.emplace(
          input.source,
          std::make_unique<RosImageTensorInput>(node_, input.source, config,
                                                 input.shape));
      runtime_inputs_.push_back(
          {input.source, inserted.first->second.data(), inserted.first->second.size()});
    }
  }

  if (configs) {
    if (!configs.IsMap()) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] external_inputs must be a map");
    }
    for (auto it = configs.begin(); it != configs.end(); ++it) {
      const std::string name = it->first.as<std::string>();
      if (configured_names.count(name) == 0) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] unused external_inputs." + name);
      }
    }
  }
}

void PolicySlot::updateVelocityCommand(
    const unitree::common::Gamepad& gamepad) {
  std::vector<float> target;
  if (velocity_command_.size() == 2) {
    target = {gamepad.ly, -gamepad.rx};
  } else {
    target = {gamepad.ly, -gamepad.lx, -gamepad.rx};
  }
  const auto processor = commands_.find("base_velocity");
  if (processor != commands_.end()) processor->second.process(target);

  if (velocity_rate_limit_.empty()) {
    velocity_command_ = std::move(target);
    return;
  }
  for (size_t i = 0; i < velocity_command_.size(); ++i) {
    const float max_delta = velocity_rate_limit_[i] * policy_dt_;
    const float delta = std::clamp(target[i] - velocity_command_[i],
                                   -max_delta, max_delta);
    velocity_command_[i] += delta;
  }
}

void PolicySlot::assembleObsFrame(const LeggedState& state,
                                  const unitree::common::Gamepad& gamepad,
                                  size_t loop_cnt, double ll_dt) {
  std::fill(obs_now_.begin(), obs_now_.end(), 0.0f);
  updateVelocityCommand(gamepad);

  if (mimic_source_) {
    mimic_source_->step(state);
  }

  std::vector<float> grasp_reference;
  std::vector<float> grasp_phase;
  if (grasp_reference_motion_) {
    if (!dex1_device_) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] grasp_observation requires a Dex1 device");
    }
    grasp_reference_motion_->read(grasp_reference, grasp_phase);
  }

  for (size_t term_idx = 0; term_idx < obs_terms_.size(); ++term_idx) {
    const auto& term = obs_terms_[term_idx];
    std::vector<float> v(term.dim, 0.0f);

    if (term.name == "constants") {
      v = term.params["vec"].as<std::vector<float>>();

    } else if (term.name == "joystick_buttons") {
      const auto keys = term.params["keys"].as<std::vector<std::string>>();
      for (size_t i = 0; i < keys.size(); ++i) {
        unitree::common::Button btn;
        if (keys[i] == "A")
          btn = gamepad.A;
        else if (keys[i] == "B")
          btn = gamepad.B;
        else if (keys[i] == "X")
          btn = gamepad.X;
        else if (keys[i] == "Y")
          btn = gamepad.Y;
        else if (keys[i] == "up")
          btn = gamepad.up;
        else if (keys[i] == "down")
          btn = gamepad.down;
        else if (keys[i] == "left")
          btn = gamepad.left;
        else if (keys[i] == "right")
          btn = gamepad.right;
        else if (keys[i] == "L1")
          btn = gamepad.L1;
        else if (keys[i] == "L2")
          btn = gamepad.L2;
        else if (keys[i] == "R1")
          btn = gamepad.R1;
        else if (keys[i] == "R2")
          btn = gamepad.R2;
        else if (keys[i] == "start")
          btn = gamepad.start;
        else if (keys[i] == "select")
          btn = gamepad.select;
        else
          throw std::runtime_error("[PolicySlot:" + name_ +
                                   "] Unknown joystick button: " + keys[i]);
        v[i] = btn.pressed ? 1.0f : 0.0f;
      }

    } else if (term.name == "gait_phase_2") {
      const float cycle_time = term.params["cycle_time"].as<float>();
      const float command_threshold =
          term.params["command_threshold"].as<float>(-1.0f);
      const bool reset_on_motion =
          term.params["reset_on_motion"].as<bool>(false);

      if (!std::isfinite(cycle_time) || cycle_time <= 0.0f) {
        throw std::runtime_error(
            "[PolicySlot:" + name_ +
            "] gait_phase_2 cycle_time must be finite and positive");
      }

      float command_norm_squared = 0.0f;
      for (const float command : velocity_command_) {
        command_norm_squared += command * command;
      }
      const float command_norm = std::sqrt(command_norm_squared);

      const bool is_moving =
          command_threshold < 0.0f || command_norm >= command_threshold;

      constexpr float kTwoPi = 6.28318530718f;

      if (!is_moving) {
        // Training contract: stationary phase observation is [0, 0].
        v[0] = 0.0f;
        v[1] = 0.0f;

        if (reset_on_motion) {
          gait_phase_motion_active_ = false;
          gait_phase_elapsed_sec_ = 0.0f;
        }
      } else if (reset_on_motion) {
        if (!gait_phase_motion_active_) {
          // First moving frame must be phase=0 -> [sin(0), cos(0)] = [0, 1].
          gait_phase_motion_active_ = true;
          gait_phase_elapsed_sec_ = 0.0f;

          std::cout << "[PolicySlot:" << name_
                    << "] gait phase reset on motion start: [0, 1]"
                    << std::endl;
        }

        const float phase = gait_phase_elapsed_sec_ / cycle_time;
        v[0] = std::sin(kTwoPi * phase);
        v[1] = std::cos(kTwoPi * phase);

        // assembleObsFrame() runs once per policy inference.
        gait_phase_elapsed_sec_ += policy_dt_;
      } else {
        // Preserve legacy global-phase behavior for other policies.
        const float phase =
            static_cast<float>(loop_cnt * ll_dt / cycle_time);
        v[0] = std::sin(kTwoPi * phase);
        v[1] = std::cos(kTwoPi * phase);
      }

    } else if (term.name == "hop_command") {
      v[0] = term.params["peak_height"].as<float>(0.7f);

    } else if (term.name == "base_pos") {
      v[0] = state.base_pos()[0];
      v[1] = state.base_pos()[1];
      v[2] = state.base_pos()[2];

    } else if (term.name == "base_quat_w") {
      const auto& q = state.base_quat();
      const double sign = q.w() < 0.0 ? -1.0 : 1.0;
      v[0] = static_cast<float>(sign * q.w());
      v[1] = static_cast<float>(sign * q.x());
      v[2] = static_cast<float>(sign * q.y());
      v[3] = static_cast<float>(sign * q.z());

    } else if (term.name == "base_lin_vel_W") {
      v[0] = state.base_lin_vel_W()[0];
      v[1] = state.base_lin_vel_W()[1];
      v[2] = state.base_lin_vel_W()[2];

    } else if (term.name == "base_lin_vel_B") {
      v[0] = state.base_lin_vel_B()[0];
      v[1] = state.base_lin_vel_B()[1];
      v[2] = state.base_lin_vel_B()[2];

    } else if (term.name == "base_ang_vel_W") {
      v[0] = state.base_ang_vel_W()[0];
      v[1] = state.base_ang_vel_W()[1];
      v[2] = state.base_ang_vel_W()[2];

    } else if (term.name == "base_ang_vel_B") {
      v[0] = state.base_ang_vel_B()[0];
      v[1] = state.base_ang_vel_B()[1];
      v[2] = state.base_ang_vel_B()[2];

    } else if (term.name == "eulerZYX_rpy") {
      v = quatToRpy(state.base_quat());

    } else if (term.name == "roll_pitch") {
      const std::vector<float> rpy = quatToRpy(state.base_quat());
      v[0] = rpy[0];
      v[1] = rpy[1];

    } else if (term.name == "projected_gravity") {
      Eigen::Vector3d g =
          state.base_quat().conjugate() * Eigen::Vector3d(0, 0, -1);
      v[0] = static_cast<float>(g[0]);
      v[1] = static_cast<float>(g[1]);
      v[2] = static_cast<float>(g[2]);

    } else if (term.name == "velocity_commands") {
      v = velocity_command_;

    } else if (term.name == "joint_pos") {
      for (size_t i = 0; i < robot_model_.nJoints(); ++i) {
        v[i] = state.joint_pos()[joint_ids_map_[i]];
      }

    } else if (term.name == "joint_vel") {
      for (size_t i = 0; i < robot_model_.nJoints(); ++i) {
        v[i] = state.joint_vel()[joint_ids_map_[i]];
      }

    } else if (term.name == "last_action") {
      v = last_action_;

    } else if (term.name == "mimic") {
      if (!mimic_source_) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] mimic term requires a configured mimic source");
      }
      mimic_source_->read(v);
      if (v.size() != term.dim) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] mimic read dim mismatch");
      }

    } else if (term.name == "grasp_observation") {
      if (!grasp_reference_motion_) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] grasp_observation requires a reference motion");
      }
      const size_t n = joint_ids_map_.size();
      const size_t state_joint_count = kGraspReferenceJointCount;
      const size_t expected = state_joint_count * 4 + 6 + last_action_.size() +
                              grasp_phase.size();
      if (grasp_reference.size() != state_joint_count * 2 ||
          expected != term.dim) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] grasp_observation internal dimension mismatch");
      }
      const auto& default_position = grasp_observation_default_position_;
      if (default_position.size() != state_joint_count) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] grasp default position dimension mismatch");
      }
      std::array<float, kGraspReferenceJointCount> measured_position{};
      std::array<float, kGraspReferenceJointCount> measured_velocity{};
      for (size_t i = 0; i < 22; ++i) {
        measured_position[i] =
            static_cast<float>(state.joint_pos()[joint_ids_map_[i]]) -
            default_position[i];
        measured_velocity[i] =
            static_cast<float>(state.joint_vel()[joint_ids_map_[i]]);
      }
      measured_position[22] = dex1_input_[0] - default_position[22];
      measured_position[23] = dex1_input_[0] - default_position[23];
      measured_velocity[22] = dex1_input_[2];
      measured_velocity[23] = dex1_input_[2];
      for (size_t i = 22; i < n; ++i) {
        measured_position[i + 2] =
            static_cast<float>(state.joint_pos()[joint_ids_map_[i]]) -
            default_position[i + 2];
        measured_velocity[i + 2] =
            static_cast<float>(state.joint_vel()[joint_ids_map_[i]]);
      }
      measured_position[31] = dex1_input_[1] - default_position[31];
      measured_position[32] = dex1_input_[1] - default_position[32];
      measured_velocity[31] = dex1_input_[3];
      measured_velocity[32] = dex1_input_[3];

      size_t out = 0;
      std::copy(grasp_reference.begin(), grasp_reference.end(), v.begin() + out);
      out += grasp_reference.size();
      const Eigen::Vector3d gravity =
          state.base_quat().conjugate() * Eigen::Vector3d(0, 0, -1);
      v[out++] = static_cast<float>(gravity[0]);
      v[out++] = static_cast<float>(gravity[1]);
      v[out++] = static_cast<float>(gravity[2]);
      v[out++] = static_cast<float>(state.base_ang_vel_B()[0]);
      v[out++] = static_cast<float>(state.base_ang_vel_B()[1]);
      v[out++] = static_cast<float>(state.base_ang_vel_B()[2]);
      std::copy(measured_position.begin(), measured_position.end(), v.begin() + out);
      out += measured_position.size();
      std::copy(measured_velocity.begin(), measured_velocity.end(), v.begin() + out);
      out += measured_velocity.size();
      std::copy(last_action_.begin(), last_action_.end(), v.begin() + out);
      out += last_action_.size();
      std::copy(grasp_phase.begin(), grasp_phase.end(), v.begin() + out);
      out += grasp_phase.size();
      if (out != v.size()) {
        throw std::runtime_error("[PolicySlot:" + name_ +
                                 "] grasp_observation output size mismatch");
      }

    } else {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] Unknown obs term: " + term.name);
    }

    if (term.proc) term.proc->process(v);
    term_now_[term_idx] = v;
    std::copy(v.begin(), v.end(), obs_now_.begin() + term.offset);
  }
}

void PolicySlot::assembleDefaultTermMajor() {
  size_t out = 0;
  for (size_t term_idx = 0; term_idx < obs_terms_.size(); ++term_idx) {
    for (const size_t lag : term_default_lags_[term_idx]) {
      const auto& sample =
          sampleTermAtLag(term_idx, lag, obs_terms_[term_idx].default_history_warmup);
      std::copy(sample.begin(), sample.end(), input_buf_.begin() + out);
      out += sample.size();
    }
  }

  if (out != input_buf_.size()) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] internal error: default term-major packed dim mismatch");
  }
}

void PolicySlot::assembleFromBlocks() {
  size_t out = 0;
  for (const auto& block : assemble_blocks_) {
    for (const size_t lag : block.lags) {
      for (const size_t term_idx : block.term_indices) {
        const auto& sample = sampleTermAtLag(term_idx, lag, block.history_warmup);
        std::copy(sample.begin(), sample.end(), input_buf_.begin() + out);
        out += sample.size();
      }
    }
  }

  if (out != input_buf_.size()) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] internal error: assemble packed dim mismatch");
  }
}

void PolicySlot::pushTermHistory() {
  for (size_t term_idx = 0; term_idx < obs_terms_.size(); ++term_idx) {
    const size_t cap = term_history_capacity_[term_idx];
    if (cap == 0) continue;
    auto& hist = term_hist_[term_idx];
    hist.push_back(term_now_[term_idx]);
    while (hist.size() > cap) hist.pop_front();
  }
}

void PolicySlot::processGraspAction(const std::vector<float>& raw_action) {
  constexpr size_t kBodyActionDim = 29;
  if (!grasp_reference_motion_ || !dex1_device_ ||
      raw_action.size() < kBodyActionDim + kDex1Dof ||
      output_buf_.size() != kBodyActionDim ||
      grasp_action_scale_.size() != kBodyActionDim) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] invalid grasp action dimensions or device");
  }

  std::vector<float> reference;
  grasp_reference_motion_->readPosition(reference);
  if (reference.size() != 33 || robot_model_.qjMinOrder().size() < kBodyActionDim ||
      robot_model_.qjMaxOrder().size() < kBodyActionDim) {
    throw std::runtime_error("[PolicySlot:" + name_ +
                             "] grasp reference or joint-limit dimension mismatch");
  }

  const auto& q_min = robot_model_.qjMinOrder();
  const auto& q_max = robot_model_.qjMaxOrder();
  for (size_t i = 0; i < kBodyActionDim; ++i) {
    const float raw = raw_action[i];
    const float scale = grasp_action_scale_[i];
    const size_t reference_id = kGraspBodyReferenceIds[i];
    if (!std::isfinite(raw) || !std::isfinite(scale) ||
        !std::isfinite(reference[reference_id])) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] grasp action contains NaN/Inf");
    }

    const float desired_residual = raw * scale;
    float& residual = grasp_smoothed_residual_[i];
    if (!grasp_action_initialized_) {
      residual = desired_residual;
    } else {
      const float step = std::clamp(desired_residual - residual,
                                    -kGraspResidualMaxStepRad,
                                    kGraspResidualMaxStepRad);
      residual += kGraspResidualSmoothingAlpha * step;
    }

    const float residual_min = static_cast<float>(q_min[i]) - reference[reference_id];
    const float residual_max = static_cast<float>(q_max[i]) - reference[reference_id];
    if (residual_min > residual_max) {
      throw std::runtime_error("[PolicySlot:" + name_ +
                               "] invalid G1 joint limits for grasp action");
    }
    residual = std::clamp(residual, residual_min, residual_max);
    output_buf_[i] = std::clamp(reference[reference_id] + residual,
                                static_cast<float>(q_min[i]),
                                static_cast<float>(q_max[i]));
  }

  const std::array<float, kDex1Dof> dex1_reference{
      0.5f * (reference[22] + reference[23]),
      0.5f * (reference[31] + reference[32])};
  std::vector<float> dex1_target(kDex1Dof, 0.0f);
  for (size_t side = 0; side < kDex1Dof; ++side) {
    const float normalized = std::clamp(raw_action[kBodyActionDim + side],
                                        -1.0f, 1.0f);
    const float desired_residual = normalized * kGraspDex1ScaleM;
    float& residual = grasp_dex1_smoothed_residual_[side];
    if (!grasp_action_initialized_) {
      residual = desired_residual;
    } else {
      const float step = std::clamp(desired_residual - residual,
                                    -kGraspDex1MaxStepM,
                                    kGraspDex1MaxStepM);
      residual += kGraspDex1SmoothingAlpha * step;
    }
    dex1_target[side] = std::clamp(
        dex1_reference[side] + residual, kGraspDex1MinPositionM,
        kGraspDex1MaxPositionM);
  }
  dex1_device_->publishPosition(dex1_target);
  grasp_action_initialized_ = true;
}

void PolicySlot::updatePolicy(const LeggedState& state,
                              const unitree::common::Gamepad& gamepad,
                              size_t loop_cnt, double ll_dt) {
  if (dex1_device_ && (has_dex1_input_ || grasp_reference_motion_)) {
    dex1_device_->read(dex1_input_);
  }
  assembleObsFrame(state, gamepad, loop_cnt, ll_dt);

  if (use_assemble_) {
    assembleFromBlocks();
  } else {
    assembleDefaultTermMajor();
  }
  pushTermHistory();

  for (auto& external : external_inputs_) {
    external.second->read(external_input_buffers_.at(external.first));
  }
  if (history_warmup_pending_) {
    initializeHistoryFromCurrentFrame();
    history_warmup_pending_ = false;
  }
  policy_runner_->infer(runtime_inputs_, raw_output_.data());
  last_action_ = raw_output_;
  if (grasp_reference_motion_) {
    processGraspAction(raw_output_);
  } else {
    std::copy_n(raw_output_.begin(), joint_ids_map_.size(), output_buf_.begin());

    auto it = actions_.find("JointPositionAction");
    if (it != actions_.end()) it->second.process(output_buf_);

    if (has_dex1_input_) {
      std::copy_n(raw_output_.begin() + joint_ids_map_.size(), dex1_action_.size(),
                  dex1_action_.begin());
      actions_.at("Dex1Action").process(dex1_action_);
      if (dex1_device_->isPositionMode()) {
        dex1_device_->publishPosition(dex1_action_);
      } else {
        dex1_device_->publishTorque(dex1_action_);
      }
    }
  }
  if (grasp_reference_motion_) {
    grasp_reference_motion_->advance();
  }
  has_valid_output_ = true;
}

void PolicySlot::initializeHistoryFromCurrentFrame() {
  const size_t expected_frame_size =
      history_frame_dim_ != 0
          ? history_frame_dim_
          : (has_dex1_input_ ? 101 : input_buf_.size());
  std::vector<float> frame;
  frame.reserve(expected_frame_size);

  if (has_dex1_input_) {
    if (input_buf_.size() < 66) {
      throw std::runtime_error("observations are too small for Dex1 history initialization");
    }
    frame.insert(frame.end(), input_buf_.begin(), input_buf_.begin() + 66);
    if (expected_frame_size == 103) {
      for (size_t i = 0; i < dex1_input_.size(); ++i) {
        frame.push_back(
            (dex1_input_[i] - (i < kDex1Dof ? 1.697f : 0.0f)) *
            kDex1ObservationScaleWithPosition[i]);
      }
    } else if (expected_frame_size == 101) {
      for (size_t i = 2; i < dex1_input_.size(); ++i) {
        frame.push_back(dex1_input_[i] * kDex1ObservationScale[i - 2]);
      }
    } else {
      throw std::runtime_error(
          "Dex1 policy history must have 101 or 103 values");
    }
    frame.insert(frame.end(), input_buf_.begin() + 66, input_buf_.end());
  } else {
    frame = input_buf_;
  }

  if (frame.size() != expected_frame_size) {
    throw std::runtime_error(
        "policy history frame size does not match its observation contract");
  }

  policy_runner_->initializeState("history", frame.data(), frame.size());
}

void PolicySlot::update(const LeggedState& state,
                        const unitree::common::Gamepad& gamepad,
                        size_t loop_cnt, double ll_dt) {
  if (mimic_source_) {
    mimic_source_->onGamepad(gamepad);
  }

  const int decim = std::max(1, static_cast<int>(std::lround(policy_dt_ / ll_dt)));
  if ((loop_cnt % decim) == 0) {
    updatePolicy(state, gamepad, loop_cnt, ll_dt);
  }
}

const PolicySlot::ObsTerm& PolicySlot::getObsTermByName(
    const std::string& name) const {
  const auto it = obs_term_indices_.find(name);
  if (it == obs_term_indices_.end()) {
    throw std::runtime_error("[PolicySlot:" + name_ + "] obs term not found: " + name);
  }
  return obs_terms_[it->second];
}

PolicySlot::ObsOrderSpec PolicySlot::parseOrderSpec(const YAML::Node& node) {
  ObsOrderSpec spec;
  if (!node || node.IsNull()) return spec;

  if (node.IsScalar()) {
    const std::string order = node.as<std::string>();
    if (order == "oldest_first") {
      spec.mode = OrderMode::OldestFirst;
      return spec;
    }
    if (order == "newest_first") {
      spec.mode = OrderMode::NewestFirst;
      return spec;
    }
    throw std::runtime_error("order must be oldest_first, newest_first, or an integer "
                             "sequence");
  }

  if (!node.IsSequence() || node.size() == 0) {
    throw std::runtime_error("explicit order must be a non-empty integer sequence");
  }

  spec.mode = OrderMode::Explicit;
  spec.lags.reserve(node.size());
  for (const auto& lnode : node) {
    const int lag = lnode.as<int>();
    if (lag < 0) {
      throw std::runtime_error("explicit order entries must be >= 0");
    }
    spec.lags.push_back(static_cast<size_t>(lag));
  }
  return spec;
}

std::vector<size_t> PolicySlot::resolveLags(const ObsOrderSpec& spec, size_t length) {
  if (spec.mode == OrderMode::Explicit) return spec.lags;
  if (length == 0) {
    throw std::runtime_error("length must be > 0 when order is not explicit");
  }

  std::vector<size_t> lags;
  lags.reserve(length);
  if (spec.mode == OrderMode::NewestFirst) {
    for (size_t lag = 0; lag < length; ++lag) lags.push_back(lag);
    return lags;
  }

  for (size_t lag = length; lag-- > 0;) lags.push_back(lag);
  return lags;
}

PolicySlot::HistoryWarmupMode PolicySlot::parseWarmup(
    const YAML::Node& node, HistoryWarmupMode default_mode) {
  if (!node || node.IsNull()) return default_mode;

  const std::string mode = node.as<std::string>();
  if (mode == "repeat_first") return HistoryWarmupMode::RepeatFirst;
  if (mode == "zero") return HistoryWarmupMode::Zero;
  throw std::runtime_error("history_warmup must be repeat_first or zero");
}

const std::vector<float>& PolicySlot::sampleTermAtLag(
    size_t term_idx, size_t lag, HistoryWarmupMode warmup) const {
  if (lag == 0) return term_now_[term_idx];

  const auto& hist = term_hist_[term_idx];
  if (hist.size() >= lag) {
    return hist[hist.size() - lag];
  }
  if (warmup == HistoryWarmupMode::Zero) {
    return term_zero_[term_idx];
  }
  if (!hist.empty()) {
    return hist.front();
  }
  return term_now_[term_idx];
}

std::vector<std::string> PolicySlot::loadMimicTerms(const YAML::Node& params) {
  if (params["terms"] && params["terms"].IsSequence()) {
    return params["terms"].as<std::vector<std::string>>();
  }
  return {"joint_pos", "joint_vel", "motion_anchor_ori_b"};
}

} // namespace legged_rl_deploy
