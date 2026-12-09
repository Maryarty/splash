#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/sgmatrix.h"

constant constexpr uint GdnScanBlock = 16;
constant constexpr uint GdnScanChunk = 32;

// Threadgroup scratch for prefill GDN scan. Sized for C=32 chunkwise WY+UT
// transform (27.5 KiB for HeadDim=128, <= 28 KiB Apple7 budget) and aliased by
// the 16-token sequential tail fallback without extra threadgroup memory.
template <uint HeadDim> struct GdnScanScratch {
  alignas(16) half keys[GdnScanChunk * HeadDim];
  alignas(16) half queries[GdnScanChunk * HeadDim];
  alignas(16) half state_half[SPLASH_GDN_SCAN_STATE_ROWS * HeadDim];
  alignas(16) float a_mat[GdnScanChunk * GdnScanChunk];
  alignas(16) float values[GdnScanChunk * SPLASH_GDN_SCAN_STATE_ROWS];
  alignas(16) half delta[GdnScanChunk * SPLASH_GDN_SCAN_STATE_ROWS];
  alignas(16) float gates[4 * GdnScanChunk];
};

// One threadgroup carries SPLASH_GDN_SCAN_STATE_ROWS (16) rows of a value
// head's 128 x 128 recurrent state through the prompt chunk in fp32:
//   S_t = d_t S_{t-1} + delta_t k_t^T,   delta_t = beta_t (v_t - d_t S_{t-1} k_t),
//   o_t = S_t q_t.
// For full 32-token chunks (when HeadDim == 128), runs the exact Chunkwise WY +
// UT transform using Apple7 FP16 simdgroup_half8x8 MMA with FP32 accumulators:
//   g_t = sum_{m=0}^t log(d_m),
//   T_{i,j} = beta_i exp(g_i - g_j) (k_i . k_j)  (i > j),   A = (I + T)^{-1},
//   U = A (beta V),   W = A (beta exp(g) K),   Delta = U - W S_{-1}^T,
//   O = exp(g) (Q S_{-1}^T) + (causal(Q K^T * exp(g_i - g_j))) Delta,
//   S_{31} = exp(g_{31}) S_{-1} + Delta^T (exp(g_{31} - g) K).
// Any trailing < 32 tokens (or HeadDim != 128) run the exact token-by-token
// recurrence over the same FP32 state.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens,
    threadgroup GdnScanScratch<HeadDim> &scratch, uint group, uint thread_index,
    uint lane, uint simd_group) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint Rows = SPLASH_GDN_SCAN_STATE_ROWS;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Block = GdnScanBlock;
  constexpr uint Chunk = GdnScanChunk;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Rows == (Threads / 32) * (32 / LanesPerRow),
                "the simdgroups of a threadgroup cover its state rows");
  static_assert(Block * HeadDim == Threads * 16,
                "every thread stages sixteen keys and sixteen queries");
  static_assert(Block * Rows == 32 * 8,
                "the first simdgroup stages the value block");
  static_assert(sizeof(GdnScanScratch<HeadDim>) <= 28u * 1024u,
                "threadgroup scratch must stay within 28 KiB");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint row = simd_group * (32 / LanesPerRow) + lane / LanesPerRow;
  const uint column = (lane % LanesPerRow) * Columns;
  const ulong state_base =
      (ulong(value_head) * HeadDim + row_base + row) * HeadDim + column;

  float4 state[Columns / 4];
  const uint chunk_tokens = (HeadDim == 128u) ? (tokens & ~(Chunk - 1u)) : 0u;

  if (chunk_tokens > 0u) {
    const sgmatrix::Lane sl = sgmatrix::lane_map(lane);
    const uint ti = simd_group;

    // Load the 16 x 128 state slice directly into the 8x8 MMA fragment layout:
    // each simdgroup owns all 16 rows (vr = 0..1) and 32 columns (kc = 0..3).
    float2 s_frag[2][4];
#pragma unroll
    for (uint vr = 0; vr < 2; ++vr) {
      const ulong s_row =
          (ulong(value_head) * HeadDim + row_base + vr * 8u + sl.fm) * HeadDim +
          simd_group * 32u + sl.fn;
#pragma unroll
      for (uint kc = 0; kc < 4; ++kc) {
        s_frag[vr][kc] = float2(*reinterpret_cast<device const vec<State, 2> *>(
            state_in + s_row + kc * 8u));
      }
    }

    for (uint start = 0; start < chunk_tokens; start += Chunk) {
      // Phase 0: Load K[32][128], Q[32][128], V[32][16], compute cumulative
      // log-decay g[t] and decay tables, and stage S_half[16][128].
#pragma unroll
      for (uint n = 0; n < 4; ++n) {
        const uint element = (n * Threads + thread_index) * 8u;
        const uint tok = element / HeadDim;
        const uint col = element % HeadDim;
        const ulong base =
            (ulong(start + tok) * KeyHeads + key_head) * HeadDim + col;
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          reinterpret_cast<threadgroup half4 *>(scratch.keys + element)[h] =
              half4(float4(reinterpret_cast<device const bfloat4 *>(k + base)[h]));
          reinterpret_cast<threadgroup half4 *>(scratch.queries + element)[h] =
              half4(float4(reinterpret_cast<device const bfloat4 *>(q + base)[h]));
        }
      }
      {
        const uint v_tok = thread_index / 4u;
        const uint v_row = (thread_index % 4u) * 4u;
        const ulong v_base =
            (ulong(start + v_tok) * ValueHeads + value_head) * HeadDim +
            row_base + v_row;
        *reinterpret_cast<threadgroup float4 *>(scratch.values + v_tok * Rows +
                                                v_row) =
            float4(*reinterpret_cast<device const bfloat4 *>(v + v_base));
      }
      if (simd_group == 0u) {
        const uint gate_idx = (start + lane) * ValueHeads + value_head;
        const float d = decay[gate_idx];
        const float b = float(beta[gate_idx]);
        const float log_d = (d > 1e-38f) ? log(d) : -88.0f;
        const float g_val = simd_prefix_inclusive_sum(log_d);
        const float g_last = simd_broadcast(g_val, 31);
        scratch.gates[lane] = g_val;
        scratch.gates[Chunk + lane] = exp(g_val);
        scratch.gates[2u * Chunk + lane] = b;
        scratch.gates[3u * Chunk + lane] = exp(g_last - g_val);
      }
#pragma unroll
      for (uint vr = 0; vr < 2; ++vr) {
        const uint sr = vr * 8u + sl.fm;
        const uint sc_base = simd_group * 32u + sl.fn;
#pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
          *reinterpret_cast<threadgroup half2 *>(scratch.state_half +
                                                 sr * HeadDim + sc_base +
                                                 kc * 8u) = half2(s_frag[vr][kc]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 1: Strictly lower-triangular T[i][j] = beta[i] * exp(g[i] - g[j])
      // * dot(k[i], k[j]) for i > j, else 0.
      const uint row_i = ti * 8u + sl.fm;
      const float bi = scratch.gates[2u * Chunk + row_i];
      const float gi = scratch.gates[row_i];
      for (uint tj = 0; tj < 4; ++tj) {
        const uint col_j0 = tj * 8u + sl.fn;
        const uint col_j1 = col_j0 + 1u;
        if (tj > ti) {
          scratch.a_mat[row_i * Chunk + col_j0] = 0.0f;
          scratch.a_mat[row_i * Chunk + col_j1] = 0.0f;
        } else {
          float2 acc = float2(0.0f);
          for (uint d = 0; d < HeadDim; d += 8u) {
            const half2 a_h = *reinterpret_cast<const threadgroup half2 *>(
                scratch.keys + row_i * HeadDim + d + sl.fn);
            const half2 b_h = half2(
                scratch.keys[col_j0 * HeadDim + d + sl.fm],
                scratch.keys[col_j1 * HeadDim + d + sl.fm]);
            sgmatrix::mma_acc(acc, a_h, b_h);
          }
          scratch.a_mat[row_i * Chunk + col_j0] =
              (row_i > col_j0) ? (acc.x * bi * exp(gi - scratch.gates[col_j0]))
                               : 0.0f;
          scratch.a_mat[row_i * Chunk + col_j1] =
              (row_i > col_j1) ? (acc.y * bi * exp(gi - scratch.gates[col_j1]))
                               : 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 2: Unit lower-triangular inverse A = (I + T)^{-1} in FP32
      // (simd_group 0) overlapped with V_scaled = beta * V (simd_group 1).
      if (simd_group == 0u) {
        if (lane == 0u) {
          scratch.a_mat[0] = 1.0f;
        }
        for (uint i = 1; i < Chunk; ++i) {
          const float t_i =
              (lane < i) ? scratch.a_mat[i * Chunk + lane] : 0.0f;
          float acc = -t_i;
          for (uint kk = 1; kk < i; ++kk) {
            const float t_ik = simd_broadcast(t_i, kk);
            if (lane < kk) {
              acc = fma(-t_ik, scratch.a_mat[kk * Chunk + lane], acc);
            }
          }
          if (lane < i) {
            scratch.a_mat[i * Chunk + lane] = acc;
          } else if (lane == i) {
            scratch.a_mat[i * Chunk + i] = 1.0f;
          }
        }
      } else if (simd_group == 1u) {
        const float b_tok = scratch.gates[2u * Chunk + lane];
#pragma unroll
        for (uint r = 0; r < Rows; r += 4u) {
          *reinterpret_cast<threadgroup float4 *>(scratch.values + lane * Rows +
                                                  r) *= b_tok;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 3 + 4 (fused):
      //   U = A @ (beta * V)          [32, 32] x [32, 16] in exact FP32 MMA
      //   W = (A * diag(beta*exp(g))) @ K   streamed in 32-col blocks in regs
      //   Delta = U - W @ S_{-1}^T    [32, 16] -> scratch.delta (half)
      float2 u_frag[2] = {float2(0.0f), float2(0.0f)};
      half2 a_tilde[4];
      for (uint tk = 0; tk <= ti; ++tk) {
        const float2 a_f = *reinterpret_cast<const threadgroup float2 *>(
            scratch.a_mat + row_i * Chunk + tk * 8u + sl.fn);
#pragma unroll
        for (uint vc = 0; vc < 2; ++vc) {
          const float2 v_f = *reinterpret_cast<const threadgroup float2 *>(
              scratch.values + (tk * 8u + sl.fm) * Rows + vc * 8u + sl.fn);
          sgmatrix::mma_acc(u_frag[vc], a_f, v_f);
        }
        const uint j0 = tk * 8u + sl.fn;
        const uint j1 = j0 + 1u;
        a_tilde[tk] = half2(
            a_f.x * scratch.gates[2u * Chunk + j0] * scratch.gates[Chunk + j0],
            a_f.y * scratch.gates[2u * Chunk + j1] * scratch.gates[Chunk + j1]);
      }

      float2 ws_acc[2] = {float2(0.0f), float2(0.0f)};
      for (uint kc_blk = 0; kc_blk < HeadDim / 8u; kc_blk += 4u) {
        float2 w_acc[4] = {float2(0.0f), float2(0.0f), float2(0.0f),
                           float2(0.0f)};
        for (uint tk = 0; tk <= ti; ++tk) {
          const half2 a_h = a_tilde[tk];
          const uint k_row = (tk * 8u + sl.fm) * HeadDim + sl.fn;
#pragma unroll
          for (uint u = 0; u < 4; ++u) {
            const half2 k_h = *reinterpret_cast<const threadgroup half2 *>(
                scratch.keys + k_row + (kc_blk + u) * 8u);
            sgmatrix::mma_acc(w_acc[u], a_h, k_h);
          }
        }
#pragma unroll
        for (uint u = 0; u < 4; ++u) {
          const half2 w_h = half2(w_acc[u]);
          const uint d = (kc_blk + u) * 8u;
#pragma unroll
          for (uint vc = 0; vc < 2; ++vc) {
            const half2 s_h = half2(
                scratch.state_half[(vc * 8u + sl.fn) * HeadDim + d + sl.fm],
                scratch.state_half[(vc * 8u + sl.fn + 1u) * HeadDim + d +
                                   sl.fm]);
            sgmatrix::mma_acc(ws_acc[vc], w_h, s_h);
          }
        }
      }
#pragma unroll
      for (uint vc = 0; vc < 2; ++vc) {
        *reinterpret_cast<threadgroup half2 *>(
            scratch.delta + row_i * Rows + vc * 8u + sl.fn) =
            half2(u_frag[vc] - ws_acc[vc]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 5: Output O = exp(g) * (Q @ S_{-1}^T) + (causal(Q @ K^T *
      // exp(g_i - g_j))) @ Delta, written directly to global output.
      float2 o_frag[2] = {float2(0.0f), float2(0.0f)};
      for (uint d = 0; d < HeadDim; d += 8u) {
        const half2 q_h = *reinterpret_cast<const threadgroup half2 *>(
            scratch.queries + row_i * HeadDim + d + sl.fn);
#pragma unroll
        for (uint vc = 0; vc < 2; ++vc) {
          const half2 s_h = half2(
              scratch.state_half[(vc * 8u + sl.fn) * HeadDim + d + sl.fm],
              scratch.state_half[(vc * 8u + sl.fn + 1u) * HeadDim + d + sl.fm]);
          sgmatrix::mma_acc(o_frag[vc], q_h, s_h);
        }
      }
      const float exp_gi = scratch.gates[Chunk + row_i];
      o_frag[0] *= exp_gi;
      o_frag[1] *= exp_gi;

      for (uint tj = 0; tj <= ti; ++tj) {
        const uint col_j0 = tj * 8u + sl.fn;
        const uint col_j1 = col_j0 + 1u;
        float2 m_acc = float2(0.0f);
        for (uint d = 0; d < HeadDim; d += 8u) {
          const half2 q_h = *reinterpret_cast<const threadgroup half2 *>(
              scratch.queries + row_i * HeadDim + d + sl.fn);
          const half2 k_h = half2(
              scratch.keys[col_j0 * HeadDim + d + sl.fm],
              scratch.keys[col_j1 * HeadDim + d + sl.fm]);
          sgmatrix::mma_acc(m_acc, q_h, k_h);
        }
        const half2 m_h = half2(
            (row_i >= col_j0) ? (m_acc.x * exp(gi - scratch.gates[col_j0]))
                              : 0.0f,
            (row_i >= col_j1) ? (m_acc.y * exp(gi - scratch.gates[col_j1]))
                              : 0.0f);
#pragma unroll
        for (uint vc = 0; vc < 2; ++vc) {
          const half2 d_h = *reinterpret_cast<const threadgroup half2 *>(
              scratch.delta + (tj * 8u + sl.fm) * Rows + vc * 8u + sl.fn);
          sgmatrix::mma_acc(o_frag[vc], m_h, d_h);
        }
      }
      {
        const ulong out_row =
            (ulong(start + row_i) * ValueHeads + value_head) * HeadDim +
            row_base + sl.fn;
#pragma unroll
        for (uint vc = 0; vc < 2; ++vc) {
          *reinterpret_cast<device bfloat2 *>(output + out_row + vc * 8u) =
              bfloat2(o_frag[vc]);
        }
      }

      // Phase 6: Recurrent state update in registers:
      //   S_{31} = exp(g_{31}) S_{-1} + (diag(exp(g_{31} - g)) Delta)^T @ K.
      const float exp_g31 = scratch.gates[Chunk + (Chunk - 1u)];
#pragma unroll
      for (uint vr = 0; vr < 2; ++vr) {
#pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
          s_frag[vr][kc] *= exp_g31;
        }
      }
      for (uint tj = 0; tj < 4; ++tj) {
        const uint j0 = tj * 8u + sl.fn;
        const uint j1 = j0 + 1u;
        const float e0 = scratch.gates[3u * Chunk + j0];
        const float e1 = scratch.gates[3u * Chunk + j1];
        const half2 d_t0 = half2(
            float(scratch.delta[j0 * Rows + sl.fm]) * e0,
            float(scratch.delta[j1 * Rows + sl.fm]) * e1);
        const half2 d_t1 = half2(
            float(scratch.delta[j0 * Rows + 8u + sl.fm]) * e0,
            float(scratch.delta[j1 * Rows + 8u + sl.fm]) * e1);
        const uint k_row =
            (tj * 8u + sl.fm) * HeadDim + simd_group * 32u + sl.fn;
#pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
          const half2 k_h = *reinterpret_cast<const threadgroup half2 *>(
              scratch.keys + k_row + kc * 8u);
          sgmatrix::mma_acc(s_frag[0][kc], d_t0, k_h);
          sgmatrix::mma_acc(s_frag[1][kc], d_t1, k_h);
        }
      }
      if (start + Chunk < tokens) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    if (chunk_tokens == tokens) {
#pragma unroll
      for (uint vr = 0; vr < 2; ++vr) {
        const ulong s_row =
            (ulong(value_head) * HeadDim + row_base + vr * 8u + sl.fm) *
                HeadDim +
            simd_group * 32u + sl.fn;
#pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
          *reinterpret_cast<device vec<State, 2> *>(state_out + s_row +
                                                    kc * 8u) =
              vec<State, 2>(s_frag[vr][kc]);
        }
      }
      return;
    }

    // Exact FP32 handoff from MMA fragment layout to the sequential tail layout
    // via scratch.keys (8192 bytes == 16 * 128 floats).
    threadgroup float *state_bridge =
        reinterpret_cast<threadgroup float *>(scratch.keys);
#pragma unroll
    for (uint vr = 0; vr < 2; ++vr) {
      const uint sr = vr * 8u + sl.fm;
      const uint sc_base = simd_group * 32u + sl.fn;
#pragma unroll
      for (uint kc = 0; kc < 4; ++kc) {
        *reinterpret_cast<threadgroup float2 *>(state_bridge + sr * HeadDim +
                                                sc_base + kc * 8u) =
            s_frag[vr][kc];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint c = 0; c < Columns / 4; ++c) {
      state[c] = reinterpret_cast<const threadgroup float4 *>(
          state_bridge + row * HeadDim + column)[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint c = 0; c < Columns / 4; ++c) {
      state[c] = float4(reinterpret_cast<device const vec<State, 4> *>(
          state_in + state_base)[c]);
    }
  }

  threadgroup half *keys = scratch.keys;
  threadgroup half *queries = scratch.queries;
  threadgroup float *values = scratch.values;
  threadgroup float *gates = scratch.gates;

  bfloat4 key_fetch[2][2] = {}, query_fetch[2][2] = {}, value_fetch[2] = {};
  float decay_fetch = 0.0f, beta_fetch = 0.0f;
  // Registers for tokens at or past `tokens` keep their previous values and
  // are staged as they are: the compute loop stops at the chunk's token
  // count, so those slots are never read, and zeroing them would only add
  // instructions to the per-token chain.
  auto fetch = [&](uint start) {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      const uint token = start + element / HeadDim;
      if (token < tokens) {
        const ulong base =
            (ulong(token) * KeyHeads + key_head) * HeadDim + element % HeadDim;
        for (uint h = 0; h < 2; ++h) {
          key_fetch[n][h] = reinterpret_cast<device const bfloat4 *>(k + base)[h];
          query_fetch[n][h] =
              reinterpret_cast<device const bfloat4 *>(q + base)[h];
        }
      }
    }
    if (thread_index < 32) {
      const uint element = thread_index * 8;
      const uint token = start + element / Rows;
      if (token < tokens) {
        const ulong base = (ulong(token) * ValueHeads + value_head) * HeadDim +
                           row_base + element % Rows;
        for (uint h = 0; h < 2; ++h)
          value_fetch[h] = reinterpret_cast<device const bfloat4 *>(v + base)[h];
      }
    }
    if (thread_index < Block && start + thread_index < tokens) {
      const uint gate = (start + thread_index) * ValueHeads + value_head;
      decay_fetch = decay[gate];
      beta_fetch = float(beta[gate]);
    }
  };
  auto stage = [&]() {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup half4 *>(keys + element)[h] =
            half4(float4(key_fetch[n][h]));
        reinterpret_cast<threadgroup half4 *>(queries + element)[h] =
            half4(float4(query_fetch[n][h]));
      }
    }
    if (thread_index < 32) {
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup float4 *>(values + thread_index * 8)[h] =
            float4(value_fetch[h]);
      }
    }
    if (thread_index < Block) {
      gates[thread_index] = decay_fetch;
      gates[Block + thread_index] = beta_fetch;
    }
  };

  fetch(chunk_tokens);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = chunk_tokens; start < tokens; start += Block) {
    const bool more = start + Block < tokens;
    if (more)
      fetch(start + Block);
    const uint count = min(Block, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float d = gates[t], b = gates[Block + t];
      const threadgroup half4 *key = reinterpret_cast<const threadgroup half4 *>(
          keys + t * HeadDim + column);
      const threadgroup half4 *query =
          reinterpret_cast<const threadgroup half4 *>(queries + t * HeadDim +
                                                      column);
      float4 partial = 0.0f;
#pragma unroll
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] *= d;
        partial = fma(state[c], float4(key[c]), partial);
      }
      float memory = (partial.x + partial.y) + (partial.z + partial.w);
#pragma unroll
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        memory += simd_shuffle_xor(memory, s);
      const float delta = (values[t * Rows + row] - memory) * b;
      partial = 0.0f;
#pragma unroll
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] = fma(float4(key[c]), delta, state[c]);
        partial = fma(state[c], float4(query[c]), partial);
      }
      float result = (partial.x + partial.y) + (partial.z + partial.w);
#pragma unroll
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        result += simd_shuffle_xor(result, s);
      if (lane % LanesPerRow == 0) {
        output[(ulong(start + t) * ValueHeads + value_head) * HeadDim +
               row_base + row] = bfloat(result);
      }
    }
    if (more) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint c = 0; c < Columns / 4; ++c) {
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base)[c] =
        vec<State, 4>(state[c]);
  }
}

#define GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)    \
  kernel void Name(                                                           \
      device const bfloat *q [[buffer(0)]],                                   \
      device const bfloat *k [[buffer(1)]],                                   \
      device const bfloat *v [[buffer(2)]],                                   \
      device const float *decay [[buffer(3)]],                                \
      device const bfloat *beta [[buffer(4)]],                                \
      device const State *state_in [[buffer(5)]],                             \
      device State *state_out [[buffer(6)]],                                  \
      device bfloat *output [[buffer(7)]],                                    \
      constant GDNPrefillParams &params [[buffer(8)]],                        \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup GdnScanScratch<HeadDim> scratch;                              \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        scratch, group, thread_index, lane, simd_group);                      \
  }
// Each geometry's scan over an fp32 state and, as Name_bf16_state, a bf16 one.
#define GDN_SCAN_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)            \
  GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)          \
  GDN_SCAN_PREFILL_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,    \
                          bfloat)

GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan, 16, 48, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh32, 16, 32, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh64, 16, 64, 128)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

// Prepares one token of one key head: causal convolution, SiLU, q/k RMS
// normalization, value-head gates and (from the first token) convolution carry.
// Round q/k to bf16 before applying the 1/128 and 1/sqrt(128) scales.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth>
inline void gdn_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias,
    device float *decay, device bfloat *beta,
    constant GDNPrefillParams &params, threadgroup float *reductions,
    uint task, uint thread_index, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  static_assert(HeadDim == 4 * 32, "one simdgroup per 32 head dimensions");
  const uint token = task / KeyHeads;
  const uint key_head = task % KeyHeads;
  const uint query_channel = key_head * HeadDim + thread_index;
  const uint key_channel = KeyWidth + query_channel;
  const uint value_channel =
      2 * KeyWidth + key_head * HeadsPerKey * HeadDim + thread_index;

  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  const float query = float(gdn_conv_silu(taps, conv_weights, query_channel));
  const float key = float(gdn_conv_silu(taps, conv_weights, key_channel));
  const float query_sum = simd_sum(query * query);
  const float key_sum = simd_sum(key * key);
  if (lane == 0) {
    reductions[simd_group] = query_sum;
    reductions[4 + simd_group] = key_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    reductions[0] =
        rsqrt((reductions[0] + reductions[1] + reductions[2] + reductions[3]) /
                  HeadDim +
              kRmsEpsilon);
    reductions[4] =
        rsqrt((reductions[4] + reductions[5] + reductions[6] + reductions[7]) /
                  HeadDim +
              kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong key_row = ulong(token) * KeyWidth;
  q[key_row + query_channel] =
      bfloat(float(bfloat(query * reductions[0])) * 0.0078125f);
  k[key_row + query_channel] =
      bfloat(float(bfloat(key * reductions[4])) * 0.08838834765f);
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const uint gate = token * ValueHeads + head;
    const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias,
                                     a_scale, BOffset, AOffset, head);
    beta[gate] = gates.beta;
    decay[gate] = gates.decay;
  }
  if (token == 0) {
    const GdnConvHistory carry =
        gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = carry.at(row, channel);
      }
    }
  }
}

#define GDN_PREPARE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim,        \
                                  ConvDim, PackedWidth)                       \
  kernel void Name(                                                           \
      device const bfloat *packed [[buffer(0)]],                              \
      device const bfloat *conv_weights [[buffer(1)]],                        \
      device const bfloat *conv_state_in [[buffer(2)]],                       \
      device bfloat *conv_state_out [[buffer(3)]],                            \
      device bfloat *q [[buffer(4)]], device bfloat *k [[buffer(5)]],         \
      device bfloat *v [[buffer(6)]],                                         \
      device const float *a_scale [[buffer(7)]],                              \
      device const bfloat *dt_bias [[buffer(8)]],                             \
      device float *decay [[buffer(9)]], device bfloat *beta [[buffer(10)]],  \
      constant GDNPrefillParams &params [[buffer(11)]],                       \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                              PackedWidth>(                                   \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, reductions, task, thread_index, lane,   \
        simd_group);                                                          \
  }

GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh64, 16, 64, 128, 12288, 20736)
// Qwen3.8-Flash-Next packs the 48-head rows to 16512 columns.
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_ENTRY

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,  \
                               PackedWidth, W)                                \
  kernel void Name(                                                           \
      device const bfloat *recurrent [[buffer(0)]],                           \
      device const bfloat *packed [[buffer(1)]],                              \
      device const W *norm_weight [[buffer(2)]],                              \
      device bfloat *hidden [[buffer(3)]],                                    \
      constant GDNGatePrefillParams &params [[buffer(4)]],                    \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[4];                                          \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(      \
        recurrent, packed, norm_weight, hidden, task,                         \
        (params.flags & GDN_TILED_HEADS) != 0, reductions, thread_index,      \
        lane, simd_group, (params.flags & GDN_SIGMOID_GATE) != 0);            \
  }

GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32_f32, 16, 32, 128, 8192, 12544,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64_f32, 16, 64, 128, 12288, 20736,
                       float)
// Qwen3.8-Flash-Next's norms load as F32 from its GGUFs and its MLX images
// (model/SafetensorsImage.hpp float32Norms).
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_PREFILL_ENTRY
