// ONNX Runtime inference engine: frames in, keypoints out.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "sipose/core.hpp"

namespace sipose {

enum class Device { kCpu, kCuda };

struct EngineOptions {
  Device device = Device::kCpu;
  int intra_op_threads = 0;  // 0 = ONNX Runtime default
  bool subpixel = true;
  bool reference_preprocess = false;  // use the unfused two-pass preprocessing
};

struct StageTimes {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double decode_ms = 0.0;
};

class Engine {
 public:
  Engine(const std::string& model_path, const EngineOptions& opts);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Raw network call on an already-preprocessed NCHW batch; returns N*K*H*W heatmaps.
  std::vector<float> run_raw(const float* input, int batch, int* k, int* h, int* w);

  // Full pipeline for a batch of RGB frames. One keypoint vector per frame.
  std::vector<std::vector<Keypoint>> infer(const std::vector<Image>& frames, StageTimes* times = nullptr);

  std::string provider() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sipose
