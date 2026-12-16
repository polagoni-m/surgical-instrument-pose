// Cross-language parity against fixtures written by scripts/make_cpp_fixture.py.
// Skipped when SIPOSE_FIXTURE_DIR is unset or empty.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "sipose/engine.hpp"

using namespace sipose;

namespace {
std::string fixture_dir() {
  const char* d = std::getenv("SIPOSE_FIXTURE_DIR");
  return d ? std::string(d) : std::string();
}

std::vector<float> read_f32(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("missing " + path);
  const auto n = static_cast<size_t>(f.tellg()) / sizeof(float);
  std::vector<float> v(n);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  return v;
}

#define REQUIRE_FIXTURE()                                              \
  const std::string dir = fixture_dir();                               \
  if (dir.empty()) GTEST_SKIP() << "SIPOSE_FIXTURE_DIR not set";
}  // namespace

TEST(Parity, PreprocessMatchesPython) {
  REQUIRE_FIXTURE();
  const Image frame = load_image(dir + "/frame.png");
  std::vector<float> x(3 * kInH * kInW);
  preprocess(frame, x.data());
  const auto ref = read_f32(dir + "/preproc.f32");
  ASSERT_EQ(ref.size(), x.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < x.size(); ++i) max_diff = std::max(max_diff, static_cast<double>(std::fabs(x[i] - ref[i])));
  RecordProperty("max_abs_diff", std::to_string(max_diff));
  EXPECT_LT(max_diff, 1e-5);
}

TEST(Parity, OrtHeatmapsMatchPython) {
  REQUIRE_FIXTURE();
  Engine eng(dir + "/model.onnx", EngineOptions{});
  const auto x = read_f32(dir + "/preproc.f32");
  int k = 0, h = 0, w = 0;
  const auto hm = eng.run_raw(x.data(), 1, &k, &h, &w);
  const auto ref = read_f32(dir + "/heatmaps.f32");
  ASSERT_EQ(hm.size(), ref.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < hm.size(); ++i) max_diff = std::max(max_diff, static_cast<double>(std::fabs(hm[i] - ref[i])));
  EXPECT_LT(max_diff, 1e-4);
}

TEST(Parity, DecodeMatchesPython) {
  REQUIRE_FIXTURE();
  const Image frame = load_image(dir + "/frame.png");
  std::ifstream sf(dir + "/shape.txt");
  int k = 0, h = 0, w = 0;
  sf >> k >> h >> w;
  const auto hm = read_f32(dir + "/heatmaps.f32");
  const auto kps = decode(hm.data(), k, h, w, frame.width, frame.height, true);
  std::ifstream kf(dir + "/keypoints.txt");
  for (int j = 0; j < k; ++j) {
    float x = 0, y = 0, s = 0;
    kf >> x >> y >> s;
    EXPECT_NEAR(kps[j].x, x, 1e-3) << "kp " << j;
    EXPECT_NEAR(kps[j].y, y, 1e-3) << "kp " << j;
    EXPECT_NEAR(kps[j].score, s, 1e-5) << "kp " << j;
  }
}

TEST(Engine, EndToEndBatchConsistent) {
  REQUIRE_FIXTURE();
  Engine eng(dir + "/model.onnx", EngineOptions{});
  const Image frame = load_image(dir + "/frame.png");
  const auto one = eng.infer({frame});
  const auto three = eng.infer({frame, frame, frame});
  ASSERT_EQ(three.size(), 3u);
  for (int b = 0; b < 3; ++b)
    for (size_t j = 0; j < one[0].size(); ++j) {
      EXPECT_NEAR(three[b][j].x, one[0][j].x, 1e-2);
      EXPECT_NEAR(three[b][j].y, one[0][j].y, 1e-2);
    }
}

TEST(Engine, MissingModelThrows) { EXPECT_ANY_THROW(Engine("/nonexistent/model.onnx", EngineOptions{})); }
