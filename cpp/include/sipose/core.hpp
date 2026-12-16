// Preprocessing and heatmap decoding. Pure C++17, no ONNX Runtime dependency.
// The arithmetic mirrors sipose/preprocess.py and sipose/decode.py exactly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sipose {

inline constexpr int kInW = 448;
inline constexpr int kInH = 320;
inline constexpr int kStride = 4;
inline constexpr int kHmW = kInW / kStride;
inline constexpr int kHmH = kInH / kStride;
inline constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

const std::vector<std::string>& keypoint_names();

struct Image {
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<std::uint8_t> data;  // HWC, RGB
};

// Bilinear resize, half-pixel centres, edge clamp, float32 math, round-half-up to uint8.
Image resize_bilinear(const Image& src, int out_w, int out_h);

// uint8 HWC RGB (must already be kInW x kInH) -> float32 CHW normalised, written to `dst`
// (dst must hold 3 * kInH * kInW floats).
void normalize_chw(const Image& img, float* dst);

// Full preprocessing of one RGB frame into dst (3 * kInH * kInW floats). Fused single pass
// (resize + round + table-based normalisation), bit-identical to preprocess_reference.
void preprocess(const Image& frame, float* dst);

// Straightforward two-pass version (resize_bilinear then normalize_chw), kept as the
// readable reference and for the before/after latency comparison.
void preprocess_reference(const Image& frame, float* dst);

struct Keypoint {
  float x = 0.f;  // original-frame pixels
  float y = 0.f;
  float score = 0.f;  // heatmap peak value
};

// Sub-pixel offset of the peak (x, y) in one heatmap (row-major h x w).
void subpixel_offset(const float* hm, int w, int h, int x, int y, float* dx, float* dy);

// Decode K heatmaps (K x h x w, row-major) into keypoints in original frame pixels.
std::vector<Keypoint> decode(const float* heatmaps, int k, int h, int w, int frame_w, int frame_h,
                             bool subpixel = true);

Image load_image(const std::string& path);  // via stb_image, forced to RGB

}  // namespace sipose
