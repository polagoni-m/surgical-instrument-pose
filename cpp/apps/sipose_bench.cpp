// sipose_bench: latency benchmark of the full C++ pipeline (preprocess + ONNX Runtime + decode).
//
//   sipose_bench --model M.onnx --image frame.png [--device cpu|cuda] [--batches 1,8]
//                [--warmup 20] [--iters 200] [--threads N] [--json out.json] [--reference-preprocess]
//
// Reports p50/p95/p99/mean of end-to-end wall time per call, per-frame throughput, and the
// median of each stage. Warmup calls are excluded.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sipose/engine.hpp"
#include "sipose/stats.hpp"

int main(int argc, char** argv) {
  std::string model, image, json_path, label;
  sipose::EngineOptions opts;
  std::vector<int> batches{1, 8};
  int warmup = 20, iters = 200;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model = next();
    else if (a == "--image") image = next();
    else if (a == "--device") opts.device = next() == "cuda" ? sipose::Device::kCuda : sipose::Device::kCpu;
    else if (a == "--warmup") warmup = std::stoi(next());
    else if (a == "--iters") iters = std::stoi(next());
    else if (a == "--threads") opts.intra_op_threads = std::stoi(next());
    else if (a == "--json") json_path = next();
    else if (a == "--label") label = next();
    else if (a == "--reference-preprocess") opts.reference_preprocess = true;
    else if (a == "--batches") {
      batches.clear();
      std::stringstream ss(next());
      for (std::string t; std::getline(ss, t, ',');) batches.push_back(std::stoi(t));
    } else {
      std::cerr << "unknown arg " << a << "\n";
      return 2;
    }
  }
  if (model.empty() || image.empty()) {
    std::cerr << "need --model and --image\n";
    return 2;
  }
  try {
    sipose::Engine eng(model, opts);
    const sipose::Image frame = sipose::load_image(image);
    std::ostringstream js;
    js << "{\"model\": \"" << label << "\", \"provider\": \"" << eng.provider() << "\", \"frame\": [" << frame.width
       << ", " << frame.height << "], \"warmup\": " << warmup << ", \"iters\": " << iters
       << ", \"threads\": " << opts.intra_op_threads
       << ", \"preprocess\": \"" << (opts.reference_preprocess ? "reference" : "fused") << "\", \"results\": [";
    std::printf("provider=%s frame=%dx%d warmup=%d iters=%d\n", eng.provider().c_str(), frame.width, frame.height, warmup, iters);
    std::printf("%6s %9s %9s %9s %9s %12s %9s %9s %9s\n", "batch", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "frames_per_s",
                "pre_p50", "inf_p50", "dec_p50");
    for (size_t bi = 0; bi < batches.size(); ++bi) {
      const int b = batches[bi];
      const std::vector<sipose::Image> frames(b, frame);
      for (int w = 0; w < warmup; ++w) eng.infer(frames);
      std::vector<double> total, pre, inf, dec;
      for (int it = 0; it < iters; ++it) {
        sipose::StageTimes t;
        const auto t0 = std::chrono::steady_clock::now();
        eng.infer(frames, &t);
        total.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        pre.push_back(t.preprocess_ms);
        inf.push_back(t.inference_ms);
        dec.push_back(t.decode_ms);
      }
      const auto s = sipose::summarize(total);
      const double fps = 1000.0 * b / s.mean;
      std::printf("%6d %9.2f %9.2f %9.2f %9.2f %12.1f %9.2f %9.2f %9.2f\n", b, s.p50, s.p95, s.p99, s.mean, fps,
                  sipose::percentile(pre, 50), sipose::percentile(inf, 50), sipose::percentile(dec, 50));
      js << (bi ? ", " : "") << "{\"batch\": " << b << ", \"p50_ms\": " << s.p50 << ", \"p95_ms\": " << s.p95
         << ", \"p99_ms\": " << s.p99 << ", \"mean_ms\": " << s.mean << ", \"min_ms\": " << s.min
         << ", \"frames_per_s\": " << fps << ", \"preprocess_p50_ms\": " << sipose::percentile(pre, 50)
         << ", \"inference_p50_ms\": " << sipose::percentile(inf, 50)
         << ", \"decode_p50_ms\": " << sipose::percentile(dec, 50) << "}";
    }
    js << "]}\n";
    if (!json_path.empty()) std::ofstream(json_path) << js.str();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
