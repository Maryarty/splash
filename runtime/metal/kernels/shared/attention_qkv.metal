#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_qkv_prepare.h"

// The q/k norms and RoPE of a layer's packed projection rows, which stage
// its queries and store its keys and values in their pages, over the rows of
// a dispatch's sequences (SplashAttentionParams): a threadgroup per (head,
// row, sequence), each sequence's rows from the command's layout (`layout`,
// a SplashLaneRows a sequence).

// Fast branchless BF16 <-> FP32 bit conversions (IEEE-754 RNE bit-exact) for
// Apple7 without native hardware bfloat instructions.
inline float qkv_bf16_to_f32(ushort u) {
  return as_type<float>(uint(u) << 16);
}
inline ushort qkv_f32_to_bf16(float x) {
  const uint u = as_type<uint>(x);
  const uint rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint nan_bits = (u >> 16) | 0x0040u;
  return ushort(select(rne, nan_bits, (u & 0x7FFFFFFFu) > 0x7F800000u));
}

// Optimized Apple7 QKV storage phase:
// - Bit-shift BF16 unpack & branchless RNE pack via ushort (no software bfloat)
// - Single-barrier RMS reduction (down from 2) with exact power-of-2 reciprocal
// - Overlaps norm weight and RoPE sin/cos loads with threadgroup barriers
// - Zero normalized[] threadgroup staging or barrier for NoPE (RotaryPairs == 0)
// - Only stages the 2*RotaryPairs rotated dimensions in threadgroup memory
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated, class W, typename CacheElement,
          bool ValuesTokenMajor>
inline void full_qkv_storage_phase_fast(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device const SplashKvPage *page_table, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, threadgroup float *reductions, threadgroup ushort *normalized,
    threadgroup float *maxima, uint3 group, uint thread_index, uint lane, uint simd_group) {
  static_assert(QHeads % KHeads == 0);
  static_assert(2 * RotaryPairs <= HeadDim, "the rotated pairs are dimensions of the head");
  constexpr uint QStride = Gated ? 2 * HeadDim : HeadDim;
  constexpr uint PackedStride = QHeads * QStride + 2 * KHeads * HeadDim;
  constexpr uint QWidth = QHeads * QStride, KWidth = KHeads * HeadDim;
  constexpr uint Groups = HeadDim / 32;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = group.x < QHeads;
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const ushort *source = reinterpret_cast<device const ushort *>(
      query ? qkv + packed * PackedStride + head_index * QStride
            : qkv + packed * PackedStride + QWidth + head_index * HeadDim);
  device const W *weight = query ? q_norm : k_norm;

  // Issue element, value, and norm weight loads before the reduction barrier.
  const float element = qkv_bf16_to_f32(source[thread_index]);
  const ushort value_bits = query ? ushort(0) : source[KWidth + thread_index];
  const float w = [&]() {
    if constexpr (metal::is_same_v<W, bfloat>)
      return qkv_bf16_to_f32(reinterpret_cast<device const ushort *>(weight)[thread_index]);
    else
      return weight[thread_index];
  }();

  // Single-barrier RMS inverse reduction across HeadDim/32 simdgroups.
  const float sg_sum = simd_sum(element * element);
  if (lane == 0)
    reductions[simd_group] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = simd_sum(lane < Groups ? reductions[lane] : 0.0f);
  const float inverse = rsqrt(total * (1.0f / float(HeadDim)) + kRmsEpsilon);

  ushort result_bits = qkv_f32_to_bf16(element * inverse * w);

  if constexpr (RotaryPairs != 0) {
    const bool rotated = thread_index < 2 * RotaryPairs;
    uint pair = 0;
    float cosine = 0.0f, sine = 0.0f;
    if (rotated) {
      normalized[thread_index] = result_bits;
      pair = thread_index < RotaryPairs ? thread_index : thread_index - RotaryPairs;
      // Prefetch RoPE table entries before the barrier.
      cosine = rope_cos[packed * RotaryPairs + pair];
      sine = rope_sin[packed * RotaryPairs + pair];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rotated) {
      const float first = qkv_bf16_to_f32(normalized[pair]);
      const float second = qkv_bf16_to_f32(normalized[pair + RotaryPairs]);
      result_bits = qkv_f32_to_bf16(thread_index < RotaryPairs
                                        ? (first * cosine - second * sine)
                                        : (second * cosine + first * sine));
    }
  }

  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    reinterpret_cast<device ushort *>(queries)
        [((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
              (QHeads / KHeads) +
          local_head) *
             HeadDim +
         thread_index] = result_bits;
    return;
  }
  splash_store_kv_slot<KHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      page, sequence, params.kv, maxima, head_index, sequence_row,
      as_type<bfloat>(result_bits), as_type<bfloat>(value_bits), thread_index, lane, simd_group);
}

// W: the q/k norm weights' stored type (float: a GGUF's F32 norms, _f32);
// CacheElement and ValuesTokenMajor: the layer's pages' (int8_t for q8_, and
// token-major values for the selected blocks' readers); HeadDim, RotaryPairs
// and Gated: full_qkv_storage_phase's. A sequence's page table is its binding
// among the eight (SPLASH_LANE_BINDING).
#define ATTENTION_QKV(Name, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, ValuesTokenMajor)     \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device const float *rope_cos [[buffer(3)]],                                                            \
      device const float *rope_sin [[buffer(4)]],                                                            \
      device bfloat *queries [[buffer(5)]],                                                                  \
      device const SplashKvPage *page_table0 [[buffer(6)]],                                                  \
      device const SplashKvPage *page_table1 [[buffer(7)]],                                                  \
      device const SplashKvPage *page_table2 [[buffer(8)]],                                                  \
      device const SplashKvPage *page_table3 [[buffer(9)]], device const SplashKvPage *page_table4 [[buffer(10)]], device const SplashKvPage *page_table5 [[buffer(11)]], device const SplashKvPage *page_table6 [[buffer(12)]], device const SplashKvPage *page_table7 [[buffer(13)]],                                                  \
      device const SplashLaneRows *layout [[buffer(14)]],                                                    \
      constant SplashAttentionParams &params [[buffer(15)]],                                                 \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup ushort normalized[2 * RotaryPairs];                                                          \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase_fast<QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, ValuesTokenMajor>(  \
        qkv, q_norm, k_norm, rope_cos, rope_sin, queries,                                                    \
        SPLASH_LANE_BINDING(group.z, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7), layout, params,     \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }

// A layer without RoPE (NoPE) binds no tables and needs no normalized[] staging.
#define ATTENTION_QKV_NOPE(Name, QHeads, KHeads, HeadDim, Gated, W, CacheElement, ValuesTokenMajor)            \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device bfloat *queries [[buffer(3)]],                                                                  \
      device const SplashKvPage *page_table0 [[buffer(4)]],                                                  \
      device const SplashKvPage *page_table1 [[buffer(5)]],                                                  \
      device const SplashKvPage *page_table2 [[buffer(6)]],                                                  \
      device const SplashKvPage *page_table3 [[buffer(7)]], device const SplashKvPage *page_table4 [[buffer(8)]], device const SplashKvPage *page_table5 [[buffer(9)]], device const SplashKvPage *page_table6 [[buffer(10)]], device const SplashKvPage *page_table7 [[buffer(11)]],                                                  \
      device const SplashLaneRows *layout [[buffer(12)]],                                                    \
      constant SplashAttentionParams &params [[buffer(13)]],                                                 \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase_fast<QHeads, KHeads, HeadDim, 0, Gated, W, CacheElement, ValuesTokenMajor>(       \
        qkv, q_norm, k_norm, nullptr, nullptr, queries,                                                      \
        SPLASH_LANE_BINDING(group.z, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7), layout, params,     \
        reductions, nullptr, maxima, group, thread_index, lane, simd_group);                                 \
  }
// Each geometry's instances for its pages' formats and the norm types its
// families load: bf16 (an MLX target's) and F32, or F32 alone for the Qwen4
// families' (_kv2_g12_vt and _kv2_g8_vt, whose pages hold token-major values) and
// Flint's (_kv4_g8_d128), whose MLX images widen their norms to the F32 their
// GGUFs hold (model/SafetensorsImage.hpp float32Norms).
#define ATTENTION_QKV_FORMATS(Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, ValuesTokenMajor)         \
  ATTENTION_QKV(attention_q8_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, int8_t,               \
                ValuesTokenMajor)                                                                            \
  ATTENTION_QKV(attention_bf16_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, bfloat,             \
                ValuesTokenMajor)
ATTENTION_QKV_FORMATS(, 24, 4, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g8, 16, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_f32, 24, 4, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g8_f32, 16, 2, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g12_vt_f32, 24, 2, 256, 32, true, float, true)
ATTENTION_QKV_FORMATS(_kv2_g8_vt_f32, 16, 2, 256, 32, true, float, true)
ATTENTION_QKV_FORMATS(_kv2_g16, 32, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g16_f32, 32, 2, 256, 32, true, float, false)
// Four KV heads of 128 dimensions without an output gate, their whole heads
// rotated (64 pairs) or unrotated.
ATTENTION_QKV_FORMATS(_kv4_g8_d128_f32, 32, 4, 128, 64, false, float, false)
ATTENTION_QKV_NOPE(attention_q8_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, int8_t, false)
ATTENTION_QKV_NOPE(attention_bf16_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, bfloat, false)
#undef ATTENTION_QKV_FORMATS
#undef ATTENTION_QKV_NOPE
#undef ATTENTION_QKV
