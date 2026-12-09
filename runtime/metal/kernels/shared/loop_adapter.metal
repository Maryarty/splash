#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// A looped Qwen4's adapter (model/Qwen4Loop.hpp), on rows of the fp32 streams
// [streams][hidden]: the entry into a pass after the first and the mixers
// inside it, each scaling a projection's values to a reference stream's RMS,
// rms(x) = sqrt(mean(x^2) + eps) per stream. A threadgroup of kRowThreads
// threads per row, kernels for each width of HYPER_CONNECTION_NORM_WIDTHS.

// streams = anchor + gs (n rms(anchor) / rms(n) - anchor)
//         + gm delta rms(anchor) / rms(delta), per stream,
// of streams the pass before's exit e, which it keeps in `exits`, and n its
// RMS norm times `norm`.
template <uint Hidden>
inline void loop_entry_row(device float *streams, device float *exits, device const float *anchor,
                           device const float *delta, device const float *norm, device const float *state_gate,
                           device const float *mix_gate, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float anchors[kStreams] = {}, exit_squares[kStreams] = {}, normed[kStreams] = {}, deltas[kStreams] = {};
  float a_reg[kStreams][kValues], ew_reg[kStreams][kValues], d_reg[kStreams][kValues];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = anchor[base + c], e = streams[base + c], w = norm[c], d = delta[base + c];
      exits[base + c] = e;
      a_reg[s][i] = a;
      ew_reg[s][i] = e * w;
      d_reg[s][i] = d;
      anchors[s] += a * a;
      exit_squares[s] += e * e;
      normed[s] += e * e * w * w;
      deltas[s] += d * d;
    }
  }
  constexpr uint kStride = kStreams * 4u;
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    const float sa = simd_sum(anchors[s]);
    const float se = simd_sum(exit_squares[s]);
    const float sn = simd_sum(normed[s]);
    const float sd = simd_sum(deltas[s]);
    if (lane == 0) {
      scratch[sg * kStride + s] = sa;
      scratch[sg * kStride + kStreams + s] = se;
      scratch[sg * kStride + 2u * kStreams + s] = sn;
      scratch[sg * kStride + 3u * kStreams + s] = sd;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    float ta = 0.0f, te = 0.0f, tn = 0.0f, td = 0.0f;
#pragma unroll
    for (uint g = 0; g < kSimdgroups; ++g) {
      ta += scratch[g * kStride + s];
      te += scratch[g * kStride + kStreams + s];
      tn += scratch[g * kStride + 2u * kStreams + s];
      td += scratch[g * kStride + 3u * kStreams + s];
    }
    const float rms_anchor = sqrt(ta / Hidden + kRmsEpsilon);
    const float inverse = rsqrt(te / Hidden + kRmsEpsilon);
    // n = e w inverse, whose RMS is inverse sqrt(mean(e^2 w^2)).
    const float state_scale = inverse * rms_anchor / sqrt(inverse * inverse * tn / Hidden + kRmsEpsilon);
    const float delta_scale = rms_anchor / sqrt(td / Hidden + kRmsEpsilon);
#pragma unroll
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = a_reg[s][i];
      streams[base + c] =
          a + state_gate[c] * (ew_reg[s][i] * state_scale - a) + mix_gate[c] * d_reg[s][i] * delta_scale;
    }
  }
}

// streams = kappa streams + gamma delta rms(streams) / rms(delta), per stream.
template <uint Hidden>
inline void loop_mixer_row(device float *streams, device const float *delta, device const float *kappa,
                           device const float *gamma, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float squares[kStreams] = {}, deltas[kStreams] = {};
  float x_reg[kStreams][kValues], d_reg[kStreams][kValues];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float x = streams[base + c], d = delta[base + c];
      x_reg[s][i] = x;
      d_reg[s][i] = d;
      squares[s] += x * x;
      deltas[s] += d * d;
    }
  }
  constexpr uint kStride = kStreams * 2u;
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    const float sx = simd_sum(squares[s]);
    const float sd = simd_sum(deltas[s]);
    if (lane == 0) {
      scratch[sg * kStride + s] = sx;
      scratch[sg * kStride + kStreams + s] = sd;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    float tx = 0.0f, td = 0.0f;
#pragma unroll
    for (uint g = 0; g < kSimdgroups; ++g) {
      tx += scratch[g * kStride + s];
      td += scratch[g * kStride + kStreams + s];
    }
    const float scale = sqrt(tx / Hidden + kRmsEpsilon) / sqrt(td / Hidden + kRmsEpsilon);
#pragma unroll
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      streams[base + c] = kappa[c] * x_reg[s][i] + gamma[c] * d_reg[s][i] * scale;
    }
  }
}

#define LOOP_ADAPTER_KERNELS(hidden)                                                                            \
  kernel void loop_adapter_entry_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device float *exits [[buffer(1)]],                                    \
      device const float *anchor [[buffer(2)]], device const float *delta [[buffer(3)]],                         \
      device const float *norm [[buffer(4)]], device const float *state_gate [[buffer(5)]],                      \
      device const float *mix_gate [[buffer(6)]], constant HyperConnectionParams &p [[buffer(7)]],               \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                     \
    threadgroup float scratch[kSimdgroups * kStreams * 4u];                                                      \
    if (row >= p.rows) return;                                                                                   \
    loop_entry_row<hidden>(streams, exits, anchor, delta, norm, state_gate, mix_gate, row, tid, lane, sg,        \
                           scratch);                                                                             \
  }                                                                                                              \
  kernel void loop_adapter_mixer_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device const float *delta [[buffer(1)]],                              \
      device const float *kappa [[buffer(2)]], device const float *gamma [[buffer(3)]],                          \
      constant HyperConnectionParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[kSimdgroups * kStreams * 2u];                                                      \
    if (row >= p.rows) return;                                                                                   \
    loop_mixer_row<hidden>(streams, delta, kappa, gamma, row, tid, lane, sg, scratch);                           \
  }

HYPER_CONNECTION_NORM_WIDTHS(LOOP_ADAPTER_KERNELS)

#undef LOOP_ADAPTER_KERNELS
