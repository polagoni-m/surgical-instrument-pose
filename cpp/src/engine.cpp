#include "sipose/engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <chrono>
#include <stdexcept>

namespace sipose {

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

struct Engine::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "sipose"};
  Ort::SessionOptions so;
  std::unique_ptr<Ort::Session> session;
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::string provider = "CPUExecutionProvider";
  EngineOptions opts;
};

Engine::Engine(const std::string& model_path, const EngineOptions& opts) : impl_(std::make_unique<Impl>()) {
  impl_->opts = opts;
  impl_->so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (opts.intra_op_threads > 0) impl_->so.SetIntraOpNumThreads(opts.intra_op_threads);
  if (opts.device == Device::kCuda) {
    OrtCUDAProviderOptions cuda{};
    cuda.device_id = 0;
    impl_->so.AppendExecutionProvider_CUDA(cuda);  // throws if the CUDA EP is unavailable
    impl_->provider = "CUDAExecutionProvider";
  }
  impl_->session = std::make_unique<Ort::Session>(impl_->env, model_path.c_str(), impl_->so);
}

Engine::~Engine() = default;

std::string Engine::provider() const { return impl_->provider; }

std::vector<float> Engine::run_raw(const float* input, int batch, int* k, int* h, int* w) {
  const std::array<int64_t, 4> shape{batch, 3, kInH, kInW};
  const size_t n = static_cast<size_t>(batch) * 3 * kInH * kInW;
  Ort::Value in = Ort::Value::CreateTensor<float>(impl_->mem, const_cast<float*>(input), n, shape.data(), shape.size());
  const char* in_names[] = {"image"};
  const char* out_names[] = {"heatmaps"};
  auto outs = impl_->session->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
  auto info = outs[0].GetTensorTypeAndShapeInfo();
  const auto oshape = info.GetShape();
  if (oshape.size() != 4 || oshape[0] != batch) throw std::runtime_error("unexpected output shape");
  *k = static_cast<int>(oshape[1]);
  *h = static_cast<int>(oshape[2]);
  *w = static_cast<int>(oshape[3]);
  const float* p = outs[0].GetTensorData<float>();
  return std::vector<float>(p, p + info.GetElementCount());
}

std::vector<std::vector<Keypoint>> Engine::infer(const std::vector<Image>& frames, StageTimes* times) {
  const int batch = static_cast<int>(frames.size());
  const size_t per = static_cast<size_t>(3) * kInH * kInW;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<float> input(per * batch);
  for (int b = 0; b < batch; ++b) {
    if (impl_->opts.reference_preprocess)
      preprocess_reference(frames[b], input.data() + per * b);
    else
      preprocess(frames[b], input.data() + per * b);
  }
  const double t_pre = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  int k = 0, h = 0, w = 0;
  const std::vector<float> hm = run_raw(input.data(), batch, &k, &h, &w);
  const double t_inf = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<Keypoint>> out(batch);
  for (int b = 0; b < batch; ++b)
    out[b] = decode(hm.data() + static_cast<size_t>(b) * k * h * w, k, h, w, frames[b].width, frames[b].height,
                    impl_->opts.subpixel);
  if (times) *times = {t_pre, t_inf, ms_since(t0)};
  return out;
}

}  // namespace sipose
