#include "metal/abi/KernelABI.h"
#include "metal/abi/Normalization.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/rms_inverse.h"

// Fast branchless BF16 <-> FP32 bit conversions (100% IEEE-754 RNE bit-exact,
// avoids Apple7 software bfloat scalarization and conversion overhead).
inline float bf16_to_f32(ushort u) {
  return as_type<float>(uint(u) << 16);
}
inline float2 bf16_to_f32_2(ushort2 u) {
  return as_type<float2>(uint2(u) << 16);
}
inline float4 bf16_to_f32_4(ushort4 u) {
  return as_type<float4>(uint4(u) << 16);
}
inline ushort f32_to_bf16(float x) {
  const uint u = as_type<uint>(x);
  const uint rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint nan_bits = (u >> 16) | 0x0040u;
  return ushort(select(rne, nan_bits, (u & 0x7FFFFFFFu) > 0x7F800000u));
}
inline ushort2 f32_to_bf16_2(float2 x) {
  const uint2 u = as_type<uint2>(x);
  const uint2 rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint2 nan_bits = (u >> 16) | 0x0040u;
  return ushort2(select(rne, nan_bits, (u & 0x7FFFFFFFu) > 0x7F800000u));
}
inline ushort4 f32_to_bf16_4(float4 x) {
  const uint4 u = as_type<uint4>(x);
  const uint4 rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint4 nan_bits = (u >> 16) | 0x0040u;
  return ushort4(select(rne, nan_bits, (u & 0x7FFFFFFFu) > 0x7F800000u));
}

// Single-barrier inverse RMS over Simdgroups simdgroups (1..32).
template <ushort Simdgroups = 8>
inline float fast_rms_inverse_of_sums(float sum, uint width,
                                      threadgroup float *reductions,
                                      uint lane, uint simd_group) {
  sum = simd_sum(sum);
  if (lane == 0)
    reductions[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float partial = lane < Simdgroups ? reductions[lane] : 0.0f;
  const float total = simd_sum(partial);
  return rsqrt(total / float(width) + kRmsEpsilon);
}

template <class W>
inline float load_norm_w1(device const W *weight, uint idx) {
  if constexpr (metal::is_same_v<W, bfloat>)
    return bf16_to_f32(reinterpret_cast<device const ushort *>(weight)[idx]);
  else
    return weight[idx];
}

template <class W>
inline float2 load_norm_w2(device const W *weight, uint pair_idx) {
  if constexpr (metal::is_same_v<W, bfloat>)
    return bf16_to_f32_2(reinterpret_cast<device const ushort2 *>(weight)[pair_idx]);
  else
    return float2(reinterpret_cast<device const packed_float2 *>(weight)[pair_idx]);
}

template <class W>
inline float4 load_norm_w4(device const W *weight, uint vec_idx) {
  if constexpr (metal::is_same_v<W, bfloat>)
    return bf16_to_f32_4(reinterpret_cast<device const ushort4 *>(weight)[vec_idx]);
  else
    return float4(reinterpret_cast<device const packed_float4 *>(weight)[vec_idx]);
}

// Every norm reads its weights in their stored type W: bfloat for an MLX
// target's and the draft's, float for a GGUF's F32 norms (the _f32 entry
// points). Both widen to fp32 exactly, so W changes only the loads.
constant constexpr uint kNormColumns = 32;
constant constexpr uint kNormThreads = 256;
constant constexpr uint kNormChunk = kNormThreads * kNormColumns;
constant constexpr uint kNormVecColumns = kNormColumns / 4;
constant constexpr uint kNormVecChunk = kNormThreads * kNormVecColumns;
constant constexpr uint kNormStreamingWidth = kNormThreads * 8;

template <class W>
inline void norm_rms_row(device const bfloat *input, device const W *weight,
                         device bfloat *output, uint width, uint row,
                         uint thread_index, uint lane, uint simd_group,
                         threadgroup float *reductions) {
  device const bfloat *row_input = input + ulong(row) * width;
  device bfloat *row_output = output + ulong(row) * width;

  if ((width & 3u) == 0u) {
    const uint vectors = width >> 2;
    device const ushort4 *in4 = reinterpret_cast<device const ushort4 *>(row_input);
    device ushort4 *out4 = reinterpret_cast<device ushort4 *>(row_output);

    if (width <= kNormStreamingWidth) {
      // Single-pass register-cached path: at most 2 float4 (8 elements) per thread.
      constexpr uint SmallVecs = kNormStreamingWidth / (kNormThreads * 4);
      float4 xf[SmallVecs];
      float4 wf[SmallVecs];
      float sum = 0.0f;
#pragma unroll
      for (uint i = 0; i < SmallVecs; ++i) {
        const uint col = thread_index + kNormThreads * i;
        if (col < vectors) {
          xf[i] = bf16_to_f32_4(in4[col]);
          wf[i] = load_norm_w4(weight, col);
          sum += xf[i].x * xf[i].x + xf[i].y * xf[i].y +
                 xf[i].z * xf[i].z + xf[i].w * xf[i].w;
        }
      }
      const float inverse =
          fast_rms_inverse_of_sums<8>(sum, width, reductions, lane, simd_group);
#pragma unroll
      for (uint i = 0; i < SmallVecs; ++i) {
        const uint col = thread_index + kNormThreads * i;
        if (col < vectors)
          out4[col] = f32_to_bf16_4((xf[i] * inverse) * wf[i]);
      }
      return;
    }

    // Wide vectorized path: cache first chunk (8192 elements = 8 ushort4/thread)
    // in registers so single-pass for all hidden sizes <= 8192.
    ushort4 x_bits[kNormVecColumns];
    using WStore = metal::conditional_t<metal::is_same_v<W, bfloat>, ushort4, float4>;
    WStore w_store[kNormVecColumns];
    float sum = 0.0f;
    for (uint i = 0; i < kNormVecColumns; ++i) {
      const uint col = thread_index + kNormThreads * i;
      if (col < vectors) {
        const ushort4 xv = in4[col];
        x_bits[i] = xv;
        if constexpr (metal::is_same_v<W, bfloat>)
          w_store[i] = reinterpret_cast<device const ushort4 *>(weight)[col];
        else
          w_store[i] = float4(reinterpret_cast<device const packed_float4 *>(weight)[col]);
        const float4 xf = bf16_to_f32_4(xv);
        sum += xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
      } else {
        x_bits[i] = ushort4(0);
      }
    }
    for (uint begin = kNormVecChunk; begin < vectors; begin += kNormVecChunk) {
      for (uint i = 0; i < kNormVecColumns; ++i) {
        const uint col = begin + thread_index + kNormThreads * i;
        if (col < vectors) {
          const float4 xf = bf16_to_f32_4(in4[col]);
          sum += xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
        }
      }
    }
    const float inverse_rms =
        fast_rms_inverse_of_sums<8>(sum, width, reductions, lane, simd_group);
    for (uint begin = 0; begin < vectors; begin += kNormVecChunk) {
      if (begin) {
        for (uint i = 0; i < kNormVecColumns; ++i) {
          const uint col = begin + thread_index + kNormThreads * i;
          if (col < vectors) {
            x_bits[i] = in4[col];
            if constexpr (metal::is_same_v<W, bfloat>)
              w_store[i] = reinterpret_cast<device const ushort4 *>(weight)[col];
            else
              w_store[i] = float4(reinterpret_cast<device const packed_float4 *>(weight)[col]);
          }
        }
      }
      for (uint i = 0; i < kNormVecColumns; ++i) {
        const uint col = begin + thread_index + kNormThreads * i;
        if (col < vectors) {
          const float4 xf = bf16_to_f32_4(x_bits[i]);
          const float4 wf = [&]() {
            if constexpr (metal::is_same_v<W, bfloat>)
              return bf16_to_f32_4(w_store[i]);
            else
              return w_store[i];
          }();
          out4[col] = f32_to_bf16_4((xf * inverse_rms) * wf);
        }
      }
    }
    return;
  }

  // Scalar fallback for widths not divisible by 4.
  device const ushort *in1 = reinterpret_cast<device const ushort *>(row_input);
  device ushort *out1 = reinterpret_cast<device ushort *>(row_output);
  float sum = 0.0f;
  for (uint column = thread_index; column < width; column += kNormThreads) {
    const float v = bf16_to_f32(in1[column]);
    sum += v * v;
  }
  const float inverse =
      fast_rms_inverse_of_sums<8>(sum, width, reductions, lane, simd_group);
  for (uint column = thread_index; column < width; column += kNormThreads) {
    const float v = bf16_to_f32(in1[column]);
    out1[column] = f32_to_bf16((v * inverse) * load_norm_w1(weight, column));
  }
}
#define NORM_RMS(Name, W) \
  kernel void Name(device const bfloat *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device bfloat *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_row(input, weight, output, width, row, tid, lane, sg, reductions); \
  }
NORM_RMS(norm_rms, bfloat)
NORM_RMS(norm_rms_f32, float)
#undef NORM_RMS

// LayerNorm with bias of an fp32 row, a tower's residual stream
// (ops/Normalization.hpp, addLayer): fp32 mean and variance over the row,
// one threadgroup of 256 threads per row, into bf16 rows (norm_layer), or
// into fp32 rows (norm_layer_f32) that may be its input's: each thread
// writes only the values it reads after the row's statistics (Inkling 2's
// LayerNorm before its tower's blocks, which starts its residual stream).
template <typename Output>
inline void norm_layer_row(
    device const float *input,
    device const bfloat *weight,
    device const bfloat *bias,
    device Output *output,
    constant LayerNormParams &params,
    uint group,
    uint thread_index,
    uint simd_lane,
    uint simd_group,
    threadgroup float *reductions)
{
    device const float *row = input + ulong(group) * params.width;
    device Output *out = output + ulong(group) * params.width;
    const float inv_width = 1.0f / float(params.width);

    if ((params.width & 3u) == 0u) {
        const uint vectors = params.width >> 2;
        device const packed_float4 *row4 = reinterpret_cast<device const packed_float4 *>(row);
        device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(weight);
        device const ushort4 *b4 = reinterpret_cast<device const ushort4 *>(bias);

        if (params.width <= 4096u) {
            // Single DRAM read of input: cache up to 4 float4 per thread in registers.
            constexpr uint MaxVecs = 4;
            float4 x[MaxVecs];
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < MaxVecs; ++i) {
                const uint col = thread_index + 256u * i;
                if (col < vectors) {
                    const float4 v = float4(row4[col]);
                    x[i] = v;
                    sum += (v.x + v.y) + (v.z + v.w);
                }
            }
            sum = simd_sum(sum);
            if (simd_lane == 0) reductions[simd_group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float total = simd_sum(simd_lane < 8u ? reductions[simd_lane] : 0.0f);
            const float mean = total * inv_width;

            float squares = 0.0f;
            #pragma unroll
            for (uint i = 0; i < MaxVecs; ++i) {
                const uint col = thread_index + 256u * i;
                if (col < vectors) {
                    const float4 c = x[i] - mean;
                    x[i] = c;
                    squares += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
            squares = simd_sum(squares);
            if (simd_lane == 0) reductions[8u + simd_group] = squares;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float var_sum = simd_sum(simd_lane < 8u ? reductions[8u + simd_lane] : 0.0f);
            const float inverse = rsqrt(var_sum * inv_width + params.epsilon);

            #pragma unroll
            for (uint i = 0; i < MaxVecs; ++i) {
                const uint col = thread_index + 256u * i;
                if (col < vectors) {
                    const float4 res = (x[i] * inverse) * bf16_to_f32_4(w4[col]) +
                                       bf16_to_f32_4(b4[col]);
                    if constexpr (metal::is_same_v<Output, bfloat>)
                        reinterpret_cast<device ushort4 *>(out)[col] = f32_to_bf16_4(res);
                    else
                        reinterpret_cast<device packed_float4 *>(out)[col] = packed_float4(res);
                }
            }
            return;
        }

        // Wide vectorized fallback (width > 4096, multiple of 4).
        float sum = 0.0f;
        for (uint col = thread_index; col < vectors; col += 256u) {
            const float4 v = float4(row4[col]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        sum = simd_sum(sum);
        if (simd_lane == 0) reductions[simd_group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = simd_sum(simd_lane < 8u ? reductions[simd_lane] : 0.0f);
        const float mean = total * inv_width;

        float squares = 0.0f;
        for (uint col = thread_index; col < vectors; col += 256u) {
            const float4 c = float4(row4[col]) - mean;
            squares += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        }
        squares = simd_sum(squares);
        if (simd_lane == 0) reductions[8u + simd_group] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float var_sum = simd_sum(simd_lane < 8u ? reductions[8u + simd_lane] : 0.0f);
        const float inverse = rsqrt(var_sum * inv_width + params.epsilon);

        for (uint col = thread_index; col < vectors; col += 256u) {
            const float4 res = ((float4(row4[col]) - mean) * inverse) * bf16_to_f32_4(w4[col]) +
                               bf16_to_f32_4(b4[col]);
            if constexpr (metal::is_same_v<Output, bfloat>)
                reinterpret_cast<device ushort4 *>(out)[col] = f32_to_bf16_4(res);
            else
                reinterpret_cast<device packed_float4 *>(out)[col] = packed_float4(res);
        }
        return;
    }

    // Scalar fallback for widths not divisible by 4.
    device const ushort *w1 = reinterpret_cast<device const ushort *>(weight);
    device const ushort *b1 = reinterpret_cast<device const ushort *>(bias);
    float sum = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256u) {
        sum += row[column];
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) reductions[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(simd_lane < 8u ? reductions[simd_lane] : 0.0f);
    const float mean = total * inv_width;

    float squares = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256u) {
        const float centered = row[column] - mean;
        squares += centered * centered;
    }
    squares = simd_sum(squares);
    if (simd_lane == 0) reductions[8u + simd_group] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var_sum = simd_sum(simd_lane < 8u ? reductions[8u + simd_lane] : 0.0f);
    const float inverse = rsqrt(var_sum * inv_width + params.epsilon);

    for (uint column = thread_index; column < params.width; column += 256u) {
        const float res = (row[column] - mean) * inverse * bf16_to_f32(w1[column]) +
                          bf16_to_f32(b1[column]);
        if constexpr (metal::is_same_v<Output, bfloat>)
            reinterpret_cast<device ushort *>(out)[column] = f32_to_bf16(res);
        else
            out[column] = res;
    }
}

#define NORM_LAYER(Name, Output)                                              \
  kernel void Name(                                                           \
      device const float *input [[buffer(0)]],                                \
      device const bfloat *weight [[buffer(1)]],                              \
      device const bfloat *bias [[buffer(2)]],                                \
      device Output *output [[buffer(3)]],                                    \
      constant LayerNormParams &params [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint simd_lane [[thread_index_in_simdgroup]],                           \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[16];                                         \
    norm_layer_row(input, weight, bias, output, params, group, thread_index,  \
                   simd_lane, simd_group, reductions);                        \
  }
NORM_LAYER(norm_layer, bfloat)
NORM_LAYER(norm_layer_f32, float)
#undef NORM_LAYER

// Plain norms of few rows of at most 2048 columns (ops/Normalization.cpp):
// each active thread holds its single ushort4 vector in registers directly
// (no threadgroup staging array, single barrier instead of three).
static_assert(SPLASH_STAGED_NORM_WIDTH % 4 == 0, "the staged row is a whole number of vectors");
static_assert(SPLASH_STAGED_NORM_THREADS % 256 == 0, "rms_inverse's 256 threads are whole simdgroups");
static_assert(SPLASH_STAGED_NORM_WIDTH <= SPLASH_STAGED_NORM_THREADS * 4,
              "each thread in norm_rms_staged holds at most one vector");
template <class WV>
inline void norm_rms_staged_row(device const bfloat4 *input, device const WV *weight,
                                device bfloat4 *output, uint width, uint row, uint tid,
                                uint lane, uint sg, threadgroup float *reductions) {
  const uint vectors = width >> 2;
  const bool active = tid < vectors;
  float4 xf = float4(0.0f);
  float4 wf = float4(0.0f);
  float sum = 0.0f;
  if (active) {
    const ushort4 x_bits =
        reinterpret_cast<device const ushort4 *>(input)[ulong(row) * vectors + tid];
    xf = bf16_to_f32_4(x_bits);
    if constexpr (metal::is_same_v<WV, bfloat4>)
      wf = bf16_to_f32_4(reinterpret_cast<device const ushort4 *>(weight)[tid]);
    else
      wf = float4(weight[tid]);
    sum = xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
  }
  const float inverse = fast_rms_inverse_of_sums<SPLASH_STAGED_NORM_THREADS / 32>(
      sum, width, reductions, lane, sg);
  if (active) {
    reinterpret_cast<device ushort4 *>(output)[ulong(row) * vectors + tid] =
        f32_to_bf16_4((xf * inverse) * wf);
  }
}
#define NORM_RMS_STAGED(Name, WV) \
  [[max_total_threads_per_threadgroup(SPLASH_STAGED_NORM_THREADS)]] kernel void Name(device const bfloat4 *input [[buffer(0)]], \
      device const WV *weight [[buffer(1)]], device bfloat4 *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[SPLASH_STAGED_NORM_THREADS / 32]; \
    norm_rms_staged_row(input, weight, output, width, row, tid, lane, sg, reductions); \
  }
NORM_RMS_STAGED(norm_rms_staged, bfloat4)
NORM_RMS_STAGED(norm_rms_staged_f32, packed_float4)
#undef NORM_RMS_STAGED

// Keep the ordinary output for non-matrix consumers, and emit the consumer's
// matrix operand table (Table: gguf_sg::Table16 / Table16F) from the same
// rounded bfloat values. Each simdgroup owns 64-column spans (2 elements per
// lane), so the first chunk's spans are loaded once into registers and reused
// for both the RMS sum-of-squares reduction and the output/table writes.
template <class Table, class W>
inline void norm_rms_table(device const bfloat *input, device const W *weight,
                           device bfloat *output, device typename Table::Elem *table, device float *sums,
                           uint width, uint row, uint lane, uint sg,
                           threadgroup float *reductions) {
  device const ushort2 *row_in2 =
      reinterpret_cast<device const ushort2 *>(input + ulong(row) * width);
  device ushort2 *row_out2 =
      reinterpret_cast<device ushort2 *>(output + ulong(row) * width);
  device typename Table::Elem *table_tile = table + ulong(row / 8) * width * 8;
  device float *sums_tile = sums + ulong(row / 8) * Table::sums_per_tile(width);
  const uint row_in_tile = row & 7u;
  const uint total_spans = width >> 6;

  if (width <= kNormStreamingWidth) {
    // Single-pass register-cached path: at most 4 spans per simdgroup.
    constexpr uint SmallSpans = kNormStreamingWidth / 64 / 8;
    ushort2 in_bits[SmallSpans];
    float2 wf[SmallSpans];
    float sum = 0.0f;
#pragma unroll
    for (uint j = 0; j < SmallSpans; ++j) {
      const uint g = sg + 8u * j;
      if (g < total_spans) {
        const uint pair_idx = g * 32u + lane;
        const ushort2 iv = row_in2[pair_idx];
        in_bits[j] = iv;
        wf[j] = load_norm_w2(weight, pair_idx);
        const float2 xf = bf16_to_f32_2(iv);
        sum += xf.x * xf.x + xf.y * xf.y;
      }
    }
    const float inverse =
        fast_rms_inverse_of_sums<8>(sum, width, reductions, lane, sg);
#pragma unroll
    for (uint j = 0; j < SmallSpans; ++j) {
      const uint g = sg + 8u * j;
      if (g >= total_spans)
        break;
      const float2 xf = bf16_to_f32_2(in_bits[j]);
      const ushort2 ab = f32_to_bf16_2((xf * inverse) * wf[j]);
      row_out2[g * 32u + lane] = ab;
      Table::write(table_tile, sums_tile, width, g, row_in_tile, lane,
                   as_type<bfloat>(ab.x), as_type<bfloat>(ab.y));
    }
    return;
  }

  constexpr uint Spans = kNormChunk / 64 / 8;  // 16 spans per simdgroup and chunk
  constexpr bool Clamped = metal::is_same_v<Table, gguf_sg::Table16F>;
  using WPair = metal::conditional_t<metal::is_same_v<W, bfloat>, ushort2, float2>;
  ushort2 in_bits[Spans];
  WPair w_pair[Spans];
  const uint last_pair = (width >> 1) - 1u;

  const auto load_spans = [&](uint begin_span) {
    for (uint j = 0; j < Spans; ++j) {
      const uint g = begin_span + sg + 8u * j;
      const uint pair_idx = g * 32u + lane;
      if (Clamped) {
        const uint at = min(pair_idx, last_pair);
        const ushort2 iv = row_in2[at];
        in_bits[j] = g < total_spans ? iv : ushort2(0);
        if constexpr (metal::is_same_v<W, bfloat>) {
          const ushort2 wv = reinterpret_cast<device const ushort2 *>(weight)[at];
          w_pair[j] = g < total_spans ? wv : ushort2(0);
        } else {
          const float2 wv = float2(reinterpret_cast<device const packed_float2 *>(weight)[at]);
          w_pair[j] = g < total_spans ? wv : float2(0.0f);
        }
      } else {
        if (g < total_spans) {
          in_bits[j] = row_in2[pair_idx];
          if constexpr (metal::is_same_v<W, bfloat>)
            w_pair[j] = reinterpret_cast<device const ushort2 *>(weight)[pair_idx];
          else
            w_pair[j] = float2(reinterpret_cast<device const packed_float2 *>(weight)[pair_idx]);
        } else {
          in_bits[j] = ushort2(0);
          w_pair[j] = WPair(0);
        }
      }
    }
  };

  // Load first chunk once and reuse for both RMS sum and output/table writes.
  load_spans(0);
  float sum = 0.0f;
  for (uint j = 0; j < Spans; ++j) {
    const float2 xf = bf16_to_f32_2(in_bits[j]);
    sum += xf.x * xf.x + xf.y * xf.y;
  }
  constexpr uint ChunkSpans = kNormChunk / 64;
  for (uint begin_span = ChunkSpans; begin_span < total_spans; begin_span += ChunkSpans) {
    for (uint j = 0; j < Spans; ++j) {
      const uint g = begin_span + sg + 8u * j;
      if (g < total_spans) {
        const float2 xf = bf16_to_f32_2(row_in2[g * 32u + lane]);
        sum += xf.x * xf.x + xf.y * xf.y;
      }
    }
  }
  const float inverse =
      fast_rms_inverse_of_sums<8>(sum, width, reductions, lane, sg);
  for (uint begin_span = 0; begin_span < total_spans; begin_span += ChunkSpans) {
    if (begin_span)
      load_spans(begin_span);
    for (uint j = 0; j < Spans; ++j) {
      const uint g = begin_span + sg + 8u * j;
      if (g >= total_spans)
        break;
      const float2 xf = bf16_to_f32_2(in_bits[j]);
      const float2 wf = [&]() {
        if constexpr (metal::is_same_v<W, bfloat>)
          return bf16_to_f32_2(w_pair[j]);
        else
          return w_pair[j];
      }();
      const ushort2 ab = f32_to_bf16_2((xf * inverse) * wf);
      row_out2[g * 32u + lane] = ab;
      Table::write(table_tile, sums_tile, width, g, row_in_tile, lane,
                   as_type<bfloat>(ab.x), as_type<bfloat>(ab.y));
    }
  }
}
#define NORM_RMS_TABLE(Name, Table, W) \
  kernel void Name(device const bfloat *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device bfloat *output [[buffer(2)]], \
      device Table::Elem *table [[buffer(3)]], device float *sums [[buffer(4)]], \
      constant uint &width [[buffer(5)]], uint row [[threadgroup_position_in_grid]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_table<Table>(input, weight, output, table, sums, width, row, lane, sg, reductions); \
  }
// Table16 feeds the register-tile projections, from a GGUF target's F32 norms and from an MLX target's and the
// draft's bf16 norms.
NORM_RMS_TABLE(norm_rms_table16_decode, gguf_sg::Table16, bfloat)
NORM_RMS_TABLE(norm_rms_table16_decode_f32, gguf_sg::Table16, float)
NORM_RMS_TABLE(norm_rms_table16f_decode, gguf_sg::Table16F, bfloat)
NORM_RMS_TABLE(norm_rms_table16f_decode_f32, gguf_sg::Table16F, float)
#undef NORM_RMS_TABLE
