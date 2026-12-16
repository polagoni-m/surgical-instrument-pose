#include "sipose/core.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNM
#include "stb/stb_image.h"

namespace sipose {

const std::vector<std::string>& keypoint_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> n;
    for (const char* arm : {"psm1", "psm3"})
      for (const char* part : {"shaft", "wrist", "jaw_base", "tip_a", "tip_b"})
        n.push_back(std::string(arm) + "_" + part);
    return n;
  }();
  return names;
}

namespace {
struct Axis {
  std::vector<int> i0, i1;
  std::vector<float> w;
};

Axis make_axis(int n_out, int n_in) {
  Axis a;
  a.i0.resize(n_out);
  a.i1.resize(n_out);
  a.w.resize(n_out);
  const float scale = static_cast<float>(n_in) / static_cast<float>(n_out);
  for (int i = 0; i < n_out; ++i) {
    float src = (static_cast<float>(i) + 0.5f) * scale - 0.5f;
    src = std::min(std::max(src, 0.0f), static_cast<float>(n_in - 1));
    const int i0 = static_cast<int>(std::floor(src));
    a.i0[i] = i0;
    a.i1[i] = std::min(i0 + 1, n_in - 1);
    a.w[i] = src - static_cast<float>(i0);
  }
  return a;
}
}  // namespace

Image resize_bilinear(const Image& src, int out_w, int out_h) {
  if (src.width <= 0 || src.height <= 0 || src.data.size() != static_cast<size_t>(src.width) * src.height * src.channels)
    throw std::invalid_argument("resize_bilinear: bad source image");
  const Axis ax = make_axis(out_w, src.width);
  const Axis ay = make_axis(out_h, src.height);
  const int c = src.channels;
  Image dst;
  dst.width = out_w;
  dst.height = out_h;
  dst.channels = c;
  dst.data.resize(static_cast<size_t>(out_w) * out_h * c);
  const auto px = [&](int y, int x, int ch) { return static_cast<float>(src.data[(static_cast<size_t>(y) * src.width + x) * c + ch]); };
  for (int y = 0; y < out_h; ++y) {
    const int y0 = ay.i0[y], y1 = ay.i1[y];
    const float wy = ay.w[y], wy0 = 1.0f - wy;
    for (int x = 0; x < out_w; ++x) {
      const int x0 = ax.i0[x], x1 = ax.i1[x];
      const float wx = ax.w[x], wx0 = 1.0f - wx;
      for (int ch = 0; ch < c; ++ch) {
        const float top = px(y0, x0, ch) * wx0 + px(y0, x1, ch) * wx;
        const float bot = px(y1, x0, ch) * wx0 + px(y1, x1, ch) * wx;
        const float v = top * wy0 + bot * wy;
        const float r = std::floor(v + 0.5f);
        dst.data[(static_cast<size_t>(y) * out_w + x) * c + ch] = static_cast<std::uint8_t>(std::min(std::max(r, 0.0f), 255.0f));
      }
    }
  }
  return dst;
}

void normalize_chw(const Image& img, float* dst) {
  if (img.width != kInW || img.height != kInH || img.channels != 3)
    throw std::invalid_argument("normalize_chw: image must be 448x320 RGB");
  const size_t plane = static_cast<size_t>(kInW) * kInH;
  for (size_t i = 0; i < plane; ++i)
    for (int ch = 0; ch < 3; ++ch) {
      const float v = static_cast<float>(img.data[i * 3 + ch]) / 255.0f;
      dst[ch * plane + i] = (v - kMean[ch]) / kStd[ch];
    }
}

void preprocess_reference(const Image& frame, float* dst) {
  if (frame.width == kInW && frame.height == kInH) {
    normalize_chw(frame, dst);
    return;
  }
  normalize_chw(resize_bilinear(frame, kInW, kInH), dst);
}

namespace {
// 256-entry table per channel: lut[ch][v] == (v / 255 - mean) / std, computed with the same
// float operations as normalize_chw, so the fused path is bit-identical to the reference.
struct NormLut {
  float v[3][256];
  NormLut() {
    for (int ch = 0; ch < 3; ++ch)
      for (int i = 0; i < 256; ++i) v[ch][i] = (static_cast<float>(i) / 255.0f - kMean[ch]) / kStd[ch];
  }
};
const NormLut& norm_lut() {
  static const NormLut lut;
  return lut;
}
}  // namespace

void preprocess(const Image& frame, float* dst) {
  if (frame.channels != 3 || frame.data.size() != static_cast<size_t>(frame.width) * frame.height * 3)
    throw std::invalid_argument("preprocess: expected an RGB image");
  const NormLut& lut = norm_lut();
  const size_t plane = static_cast<size_t>(kInW) * kInH;
  float* out[3] = {dst, dst + plane, dst + 2 * plane};
  if (frame.width == kInW && frame.height == kInH) {
    const std::uint8_t* p = frame.data.data();
    for (size_t i = 0; i < plane; ++i, p += 3)
      for (int ch = 0; ch < 3; ++ch) out[ch][i] = lut.v[ch][p[ch]];
    return;
  }
  // Fused resize + round + normalise: same arithmetic as resize_bilinear, no uint8 image pass.
  const Axis ax = make_axis(kInW, frame.width);
  const Axis ay = make_axis(kInH, frame.height);
  std::vector<int> off0(kInW), off1(kInW);
  for (int x = 0; x < kInW; ++x) {
    off0[x] = ax.i0[x] * 3;
    off1[x] = ax.i1[x] * 3;
  }
  const size_t stride = static_cast<size_t>(frame.width) * 3;
  for (int y = 0; y < kInH; ++y) {
    const std::uint8_t* r0 = frame.data.data() + ay.i0[y] * stride;
    const std::uint8_t* r1 = frame.data.data() + ay.i1[y] * stride;
    const float wy = ay.w[y], wy0 = 1.0f - wy;
    const size_t row = static_cast<size_t>(y) * kInW;
    for (int x = 0; x < kInW; ++x) {
      const float wx = ax.w[x], wx0 = 1.0f - wx;
      const std::uint8_t* a = r0 + off0[x];
      const std::uint8_t* b = r0 + off1[x];
      const std::uint8_t* c = r1 + off0[x];
      const std::uint8_t* d = r1 + off1[x];
      for (int ch = 0; ch < 3; ++ch) {
        const float top = static_cast<float>(a[ch]) * wx0 + static_cast<float>(b[ch]) * wx;
        const float bot = static_cast<float>(c[ch]) * wx0 + static_cast<float>(d[ch]) * wx;
        const float v = std::floor(top * wy0 + bot * wy + 0.5f);
        const int q = v < 0.0f ? 0 : (v > 255.0f ? 255 : static_cast<int>(v));
        out[ch][row + x] = lut.v[ch][q];
      }
    }
  }
}

void subpixel_offset(const float* hm, int w, int h, int x, int y, float* dx, float* dy) {
  constexpr double kEps = 1e-6;
  const auto lg = [&](int yy, int xx) { return std::log(std::max(static_cast<double>(hm[yy * w + xx]), kEps)); };
  double ox = 0.0, oy = 0.0;
  if (x > 0 && x < w - 1) {
    const double l = lg(y, x - 1), c = lg(y, x), r = lg(y, x + 1);
    const double den = l - 2.0 * c + r;
    if (den < -kEps) ox = std::clamp(0.5 * (l - r) / den, -0.5, 0.5);
  }
  if (y > 0 && y < h - 1) {
    const double u = lg(y - 1, x), c = lg(y, x), d = lg(y + 1, x);
    const double den = u - 2.0 * c + d;
    if (den < -kEps) oy = std::clamp(0.5 * (u - d) / den, -0.5, 0.5);
  }
  *dx = static_cast<float>(ox);
  *dy = static_cast<float>(oy);
}

std::vector<Keypoint> decode(const float* heatmaps, int k, int h, int w, int frame_w, int frame_h, bool subpixel) {
  std::vector<Keypoint> out(k);
  const double stride_x = static_cast<double>(kInW) / w;
  const double stride_y = static_cast<double>(kInH) / h;
  const double sx = static_cast<double>(frame_w) / kInW;
  const double sy = static_cast<double>(frame_h) / kInH;
  for (int j = 0; j < k; ++j) {
    const float* hm = heatmaps + static_cast<size_t>(j) * h * w;
    int best = 0;
    for (int i = 1; i < h * w; ++i)
      if (hm[i] > hm[best]) best = i;
    const int px = best % w, py = best / w;
    float dx = 0.f, dy = 0.f;
    if (subpixel) subpixel_offset(hm, w, h, px, py, &dx, &dy);
    const double ux = (px + static_cast<double>(dx) + 0.5) * stride_x - 0.5;  // input pixels
    const double uy = (py + static_cast<double>(dy) + 0.5) * stride_y - 0.5;
    out[j].x = static_cast<float>((ux + 0.5) * sx - 0.5);
    out[j].y = static_cast<float>((uy + 0.5) * sy - 0.5);
    out[j].score = hm[best];
  }
  return out;
}

Image load_image(const std::string& path) {
  int w = 0, h = 0, c = 0;
  unsigned char* p = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!p) throw std::runtime_error("cannot read image: " + path);
  Image img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.data.assign(p, p + static_cast<size_t>(w) * h * 3);
  stbi_image_free(p);
  return img;
}

}  // namespace sipose
