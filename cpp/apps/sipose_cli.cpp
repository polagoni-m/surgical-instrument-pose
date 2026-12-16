// sipose_cli: run keypoint inference on image files, print JSON (one object per image).
//
//   sipose_cli --model model.onnx [--device cpu|cuda] [--no-subpixel] img1.png [img2.png ...]
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "sipose/engine.hpp"

int main(int argc, char** argv) {
  std::string model;
  sipose::EngineOptions opts;
  std::vector<std::string> images;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (a == "--device" && i + 1 < argc) {
      opts.device = std::strcmp(argv[++i], "cuda") == 0 ? sipose::Device::kCuda : sipose::Device::kCpu;
    } else if (a == "--no-subpixel") {
      opts.subpixel = false;
    } else if (a == "--threads" && i + 1 < argc) {
      opts.intra_op_threads = std::stoi(argv[++i]);
    } else if (a == "-h" || a == "--help") {
      std::cout << "usage: sipose_cli --model M.onnx [--device cpu|cuda] [--threads N] [--no-subpixel] IMG...\n";
      return 0;
    } else {
      images.push_back(a);
    }
  }
  if (model.empty() || images.empty()) {
    std::cerr << "need --model and at least one image\n";
    return 2;
  }
  try {
    sipose::Engine eng(model, opts);
    const auto& names = sipose::keypoint_names();
    std::cout << "[\n";
    for (size_t n = 0; n < images.size(); ++n) {
      sipose::StageTimes t;
      const auto kps = eng.infer({sipose::load_image(images[n])}, &t)[0];
      std::printf("{\"image\": \"%s\", \"provider\": \"%s\", \"ms\": {\"pre\": %.3f, \"infer\": %.3f, \"decode\": %.3f}, \"keypoints\": {",
                  images[n].c_str(), eng.provider().c_str(), t.preprocess_ms, t.inference_ms, t.decode_ms);
      for (size_t j = 0; j < kps.size(); ++j)
        std::printf("%s\"%s\": [%.3f, %.3f, %.4f]", j ? ", " : "", j < names.size() ? names[j].c_str() : "kp",
                    kps[j].x, kps[j].y, kps[j].score);
      std::printf("}}%s\n", n + 1 < images.size() ? "," : "");
    }
    std::cout << "]\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
