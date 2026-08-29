#include "legged_rl_deploy/external/ros_image_tensor_input.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace legged_rl_deploy {

RosImageTensorInput::RosImageTensorInput(
    rclcpp::Node& node, const std::string& source_name,
    const YAML::Node& config, const std::vector<int64_t>& tensor_shape)
    : source_name_(source_name) {
  if (!config || !config.IsMap()) {
    throw std::runtime_error(source_name_ + " external input config must be a map");
  }
  if (config["type"].as<std::string>() != "ros_image") {
    throw std::runtime_error(source_name_ + " type must be ros_image");
  }
  if (tensor_shape.size() != 4 || tensor_shape[0] != 1 ||
      tensor_shape[1] <= 0 || tensor_shape[2] <= 0 || tensor_shape[3] <= 0) {
    throw std::runtime_error(source_name_ +
                             " ros_image shape must be [1, history, H, W]");
  }
  history_length_ = static_cast<size_t>(tensor_shape[1]);
  height_ = static_cast<size_t>(tensor_shape[2]);
  width_ = static_cast<size_t>(tensor_shape[3]);
  frame_size_ = height_ * width_;
  const size_t configured_history =
      config["history_length"].as<size_t>(history_length_);
  if (configured_history != history_length_) {
    throw std::runtime_error(source_name_ +
                             " history_length must match model channel dimension");
  }
  encoding_ = config["encoding"].as<std::string>();
  if (encoding_ != "32FC1") {
    throw std::runtime_error(source_name_ + " encoding must be 32FC1");
  }
  const double timeout_sec = config["timeout_sec"].as<double>();
  if (!std::isfinite(timeout_sec) || timeout_sec <= 0.0) {
    throw std::runtime_error(source_name_ + " timeout_sec must be finite and > 0");
  }
  timeout_ = std::chrono::duration<double>(timeout_sec);

  if (config["value_range"]) {
    const auto range = config["value_range"].as<std::vector<float>>();
    if (range.size() != 2 || !std::isfinite(range[0]) ||
        !std::isfinite(range[1]) || range[0] > range[1]) {
      throw std::runtime_error(source_name_ +
                               " value_range must be [finite_min, finite_max]");
    }
    check_range_ = true;
    min_value_ = range[0];
    max_value_ = range[1];
  }

  latest_frame_.assign(frame_size_, 0.0f);
  history_.assign(history_length_ * frame_size_, 0.0f);
  const std::string topic = config["topic"].as<std::string>();
  if (topic.empty()) throw std::runtime_error(source_name_ + " topic must not be empty");
  subscription_ = node.create_subscription<sensor_msgs::msg::Image>(
      topic, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::Image::SharedPtr message) {
        callback(*message);
      });
}

void RosImageTensorInput::callback(const sensor_msgs::msg::Image& message) {
  std::string error;
  if (message.encoding != encoding_) {
    error = "encoding is " + message.encoding + ", expected " + encoding_;
  } else if (message.is_bigendian) {
    error = "big-endian images are unsupported";
  } else if (message.height != height_ || message.width != width_) {
    error = "image dimensions do not match model input";
  } else if (message.step != width_ * sizeof(float) ||
             message.data.size() != height_ * message.step) {
    error = "image buffer is not tightly packed 32FC1";
  }

  if (!error.empty()) {
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = std::move(error);
    received_ = false;
    return;
  }

  std::vector<float> frame(frame_size_);
  std::memcpy(frame.data(), message.data.data(), frame_size_ * sizeof(float));

  for (const float value : frame) {
    if (!std::isfinite(value)) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = "image contains NaN/Inf";
      received_ = false;
      return;
    }
    if (check_range_ && (value < min_value_ || value > max_value_)) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = "image value is outside configured value_range";
      received_ = false;
      return;
    }
  }

  std::lock_guard<std::mutex> lock(mutex_);
  latest_frame_ = std::move(frame);
  received_at_ = std::chrono::steady_clock::now();
  error_.clear();
  received_ = true;
}

void RosImageTensorInput::read(std::vector<float>& destination) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!received_) {
    throw std::runtime_error(source_name_ +
                             (error_.empty() ? " has not received an image"
                                             : ": " + error_));
  }
  if (std::chrono::steady_clock::now() - received_at_ > timeout_) {
    throw std::runtime_error(source_name_ + " image is stale");
  }
  if (!history_initialized_) {
    for (size_t history = 0; history < history_length_; ++history) {
      std::copy(latest_frame_.begin(), latest_frame_.end(),
                history_.begin() + history * frame_size_);
    }
    history_initialized_ = true;
  } else {
    std::move(history_.begin() + frame_size_, history_.end(), history_.begin());
    std::copy(latest_frame_.begin(), latest_frame_.end(),
              history_.end() - frame_size_);
  }
  destination = history_;
}

void RosImageTensorInput::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::fill(history_.begin(), history_.end(), 0.0f);
  history_initialized_ = false;
}

}  // namespace legged_rl_deploy
