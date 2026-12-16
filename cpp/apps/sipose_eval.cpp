// sipose_eval: batch inference over a raw uint8 image dump (N x 320 x 448 x 3, RGB) written by
// scripts/eval_cpp.py. Writes N x K x 3 float32 (x, y, score) in INPUT-image pixels, so the
// Python side can map them to frame pixels and score them with the same metric code.
//
//   sipose_eval --model M.onnx --images imgs.u8 --n N --out pred.f32 [--device cpu|cuda] [--batch 8]
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sipose/engine.hpp"

int main(int argc, char** argv) {
  std::string model, images, out;
  int n = 0, batch = 8;
  sipose::EngineOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model = next();
    else if (a == "--images") images = next();
    else if (a == "--out") out = next();
    else if (a == "--n") n = std::stoi(next());
    else if (a == "--batch") batch = std::stoi(next());
    else if (a == "--device") opts.device = next() == "cuda" ? sipose::Device::kCuda : sipose::Device::kCpu;
    else {
      std::cerr << "unknown arg " << a << "\n";
      return 2;
    }
  }
  if (model.empty() || images.empty() || out.empty() || n <= 0) {
    std::cerr << "need --model --images --n --out\n";
    return 2;
  }
  try {
    sipose::Engine eng(model, opts);
    std::ifstream in(images, std::ios::binary);
    std::ofstream of(out, std::ios::binary);
    const size_t per = static_cast<size_t>(sipose::kInW) * sipose::kInH * 3;
    for (int s = 0; s < n; s += batch) {
      const int b = std::min(batch, n - s);
      std::vector<sipose::Image> frames(b);
      for (auto& f : frames) {
        f.width = sipose::kInW;
        f.height = sipose::kInH;
        f.data.resize(per);
        in.read(reinterpret_cast<char*>(f.data.data()), static_cast<std::streamsize>(per));
        if (!in) throw std::runtime_error("short read on image dump");
      }
      for (const auto& kps : eng.infer(frames))
        for (const auto& k : kps) {
          const float v[3] = {k.x, k.y, k.score};
          of.write(reinterpret_cast<const char*>(v), sizeof(v));
        }
    }
    std::printf("wrote %d predictions with %s\n", n, eng.provider().c_str());
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
