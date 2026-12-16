#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "sipose/core.hpp"
#include "sipose/stats.hpp"

using namespace sipose;

namespace {
Image make_image(int w, int h, unsigned seed) {
  Image img;
  img.width = w;
  img.height = h;
  img.data.resize(static_cast<size_t>(w) * h * 3);
  unsigned s = seed;
  for (auto& v : img.data) {
    s = s * 1103515245u + 12345u;
    v = static_cast<std::uint8_t>((s >> 16) & 0xFF);
  }
  return img;
}

std::vector<float> gaussian_map(int w, int h, double cx, double cy, double sigma) {
  std::vector<float> m(static_cast<size_t>(w) * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      m[y * w + x] = static_cast<float>(std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
  return m;
}
}  // namespace

TEST(Resize, IdentityWhenSameSize) {
  const Image a = make_image(kInW, kInH, 1);
  const Image b = resize_bilinear(a, kInW, kInH);
  EXPECT_EQ(a.data, b.data);
}

TEST(Resize, ConstantStaysConstant) {
  Image a;
  a.width = 1400;
  a.height = 986;
  a.data.assign(1400 * 986 * 3, 77);
  const Image b = resize_bilinear(a, kInW, kInH);
  for (auto v : b.data) ASSERT_EQ(v, 77);
}

TEST(Resize, TwoPixelInterpolation) {
  // 2x1 image [0, 100] upsampled to 4x1: half-pixel centres -> src x = -0.25, 0.25, 0.75, 1.25
  Image a;
  a.width = 2;
  a.height = 1;
  a.data = {0, 0, 0, 100, 100, 100};
  const Image b = resize_bilinear(a, 4, 1);
  EXPECT_EQ(b.data[0], 0);    // clamped
  EXPECT_EQ(b.data[3], 25);   // 0.25 * 100
  EXPECT_EQ(b.data[6], 75);   // 0.75 * 100
  EXPECT_EQ(b.data[9], 100);  // clamped
}

TEST(Resize, RejectsBadImage) {
  Image a;
  a.width = 4;
  a.height = 4;
  a.data.resize(5);
  EXPECT_THROW(resize_bilinear(a, 2, 2), std::invalid_argument);
}

TEST(Normalize, LayoutAndValues) {
  Image a;
  a.width = kInW;
  a.height = kInH;
  a.data.assign(static_cast<size_t>(kInW) * kInH * 3, 0);
  for (size_t i = 0; i < a.data.size(); i += 3) a.data[i] = 255;  // R = 255
  std::vector<float> x(3 * kInW * kInH);
  normalize_chw(a, x.data());
  EXPECT_NEAR(x[0], (1.0f - kMean[0]) / kStd[0], 1e-6);
  EXPECT_NEAR(x[kInW * kInH + 7], (0.0f - kMean[1]) / kStd[1], 1e-6);
}

TEST(Preprocess, FusedIsBitIdenticalToReference) {
  for (const auto& wh : {std::pair<int, int>{1400, 986}, {kInW, kInH}, {301, 207}}) {
    const Image a = make_image(wh.first, wh.second, 7);
    std::vector<float> fused(3 * kInW * kInH), ref(3 * kInW * kInH);
    preprocess(a, fused.data());
    preprocess_reference(a, ref.data());
    ASSERT_EQ(0, std::memcmp(fused.data(), ref.data(), fused.size() * sizeof(float))) << wh.first << "x" << wh.second;
  }
}

TEST(Decode, SubpixelRecoversGaussianCentre) {
  const double cx = 37.3, cy = 21.8;
  const auto m = gaussian_map(kHmW, kHmH, cx, cy, 2.0);
  // frame == input size and stride 4: frame coord = (hm + 0.5) * 4 - 0.5
  const auto kp = decode(m.data(), 1, kHmH, kHmW, kInW, kInH, true);
  EXPECT_NEAR(kp[0].x, (cx + 0.5) * 4 - 0.5, 0.08);
  EXPECT_NEAR(kp[0].y, (cy + 0.5) * 4 - 0.5, 0.08);
  const auto kp0 = decode(m.data(), 1, kHmH, kHmW, kInW, kInH, false);
  EXPECT_NEAR(kp0[0].x, (37 + 0.5) * 4 - 0.5, 1e-4);
  EXPECT_GT(kp[0].score, 0.9f);
}

TEST(Decode, BorderPeakHasNoOffset) {
  std::vector<float> m(kHmW * kHmH, 0.f);
  m[0] = 1.f;
  float dx = 1.f, dy = 1.f;
  subpixel_offset(m.data(), kHmW, kHmH, 0, 0, &dx, &dy);
  EXPECT_EQ(dx, 0.f);
  EXPECT_EQ(dy, 0.f);
}

TEST(Decode, ScalesToFrame) {
  const auto m = gaussian_map(kHmW, kHmH, 10, 10, 2.0);
  const auto kp = decode(m.data(), 1, kHmH, kHmW, 1400, 986, true);
  EXPECT_NEAR(kp[0].x, ((10 + 0.5) * 4) * (1400.0 / kInW) - 0.5, 0.05);
  EXPECT_NEAR(kp[0].y, ((10 + 0.5) * 4) * (986.0 / kInH) - 0.5, 0.05);
}

TEST(Stats, PercentileMatchesNumpyDefinition) {
  const std::vector<double> v{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  EXPECT_DOUBLE_EQ(percentile(v, 50), 5.5);
  EXPECT_DOUBLE_EQ(percentile(v, 95), 9.55);
  EXPECT_DOUBLE_EQ(percentile(v, 0), 1.0);
  EXPECT_DOUBLE_EQ(percentile(v, 100), 10.0);
  const auto s = summarize(v);
  EXPECT_DOUBLE_EQ(s.mean, 5.5);
  EXPECT_THROW(percentile({}, 50), std::invalid_argument);
}

TEST(Names, TenKeypoints) {
  ASSERT_EQ(keypoint_names().size(), 10u);
  EXPECT_EQ(keypoint_names()[0], "psm1_shaft");
  EXPECT_EQ(keypoint_names()[9], "psm3_tip_b");
}
