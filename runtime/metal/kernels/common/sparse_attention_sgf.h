#pragma once

#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Apple7/8 (M1/M2) register-matrix sparse attention (the Register tile of
// sparse_attention_tile.h): the MPP tile's lists, partition, masks, partials
// and statistics, on q8sgf's fragments. Each of the tile's G simdgroups owns
// eight fused rows and keeps their scores, softmax and O^T in registers, as
// q8sgf::tile does over a page. A step takes kSparseSgfBlocks list entries,
// 32 tokens: the entries' pages and places, and the step's values transposed
// to [dimension][token] (the dense page's value layout, which PV reads as
// q8sgf::tile does), go through threadgroup memory; each lane reads its keys
// and scales from the cache itself. Tokens of a slot past the list's end, of
// a block a row does not attend, past a row's causal end or, in a tree, off
// the row's path never contribute.
namespace q8sgf {

constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");

template <typename CacheElement> struct SparseStage {
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  uint places[kSparseSgfBlocks];
  alignas(16) CacheElement values[SPLASH_KV_HEAD_DIMENSION * 32];
};

// Ping-pong double-buffered KV staging for INT8 (2 * 8288 = 16576 B <= 32 KiB)
// so loading the next step's values overlaps with PV MMA and cuts barriers from
// 3 to 1 per step. BF16 keeps 1 stage (16480 B; 2 stages would be 32960 B > 32 KiB).
template <typename CacheElement> struct SparseScratch {
  static constexpr constant uint kStages = is_same<CacheElement, int8_t>::value ? 2u : 1u;
  SparseStage<CacheElement> stage[kStages];
};

static_assert(sizeof(SparseScratch<int8_t>) <= 32768,
              "INT8 double-buffered SparseScratch must fit in 32 KiB threadgroup memory");
static_assert(sizeof(SparseScratch<bfloat>) <= 32768,
              "BF16 SparseScratch must fit in 32 KiB threadgroup memory");

struct SparseEntryInfo {
  uint entry;
  SplashKvPage page;
  uint place;
};

template <bool Located>
__attribute__((always_inline)) inline SparseEntryInfo sparse_resolve_entry(
    uint index, uint end, uint history, device const uint *list,
    device const SplashKvPage *page_table, device const uint *locations,
    device const SplashKvPage *location_pages) {
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr uint AllRows = (1u << 8) - 1u;
  uint entry = SplashSparseNoEntry;
  if (index < end)
    entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
  if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
    entry = SplashSparseNoEntry;
  const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
  SplashKvPage page = SplashKvPage(0);
  uint place = 0;
  if constexpr (Located) {
    const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
    const bool paged = location == SPLASH_ATTENTION_PAGED;
    page = entry == SplashSparseNoEntry ? SplashKvPage(0)
           : paged ? page_table[block / PageBlocks]
                   : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
    place = (paged ? block : location) % PageBlocks;
  } else {
    page = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
    place = block % PageBlocks;
  }
  return {entry, page, place};
}

// Loads a step's block metadata into a threadgroup stage (threads 0..kSparseSgfBlocks-1).
template <typename CacheElement, bool Located>
__attribute__((always_inline)) inline void sparse_load_stage_meta(
    threadgroup SparseStage<CacheElement> &stage, uint step, uint end, uint history,
    device const uint *list, device const SplashKvPage *page_table,
    device const uint *locations, device const SplashKvPage *location_pages,
    uint thread_index) {
  if (thread_index < kSparseSgfBlocks) {
    const SparseEntryInfo info = sparse_resolve_entry<Located>(
        step + thread_index, end, history, list, page_table, locations, location_pages);
    stage.entries[thread_index] = info.entry;
    stage.pages[thread_index] = info.page;
    stage.places[thread_index] = info.place;
  }
}

// Prefetches this thread's uint4 value chunks for `step` from device memory into
// registers without requiring a prior barrier on stage metadata.
template <uint KVHeads, uint Threads, typename CacheElement, bool Located, uint MaxChunks>
__attribute__((always_inline)) inline void sparse_prefetch_values(
    thread uint4 (&chunks)[MaxChunks], uint step, uint end, uint history,
    device const uint *list, device const SplashKvPage *page_table,
    device const uint *locations, device const SplashKvPage *location_pages,
    const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, CacheElement> addressing,
    uint thread_index) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint PerChunk = 16 / sizeof(CacheElement);
  constexpr uint RowChunks = D / PerChunk;
  constexpr uint TotalChunks = 32 * RowChunks;
#pragma unroll
  for (uint c = 0; c < MaxChunks; ++c) {
    const uint chunk = thread_index + c * Threads;
    uint4 data = 0;
    if (chunk < TotalChunks) {
      const uint token = chunk / RowChunks;
      const uint first = (chunk % RowChunks) * PerChunk;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      const SparseEntryInfo info = sparse_resolve_entry<Located>(
          step + slot, end, history, list, page_table, locations, location_pages);
      if (info.entry != SplashSparseNoEntry) {
        const uint page_token =
            info.place * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        device const CacheElement *row =
            addressing.page(info.page).values + ulong(page_token) * D + first;
        data = *reinterpret_cast<device const uint4 *>(row);
      }
    }
    chunks[c] = data;
  }
}

// Stores prefetched value chunks into `stage.values` transposed as [dimension][token].
template <uint Threads, typename CacheElement, uint MaxChunks>
__attribute__((always_inline)) inline void sparse_store_values(
    threadgroup SparseStage<CacheElement> &stage, thread const uint4 (&chunks)[MaxChunks],
    uint thread_index) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint PerChunk = 16 / sizeof(CacheElement);
  constexpr uint RowChunks = D / PerChunk;
  constexpr uint TotalChunks = 32 * RowChunks;
#pragma unroll
  for (uint c = 0; c < MaxChunks; ++c) {
    const uint chunk = thread_index + c * Threads;
    if (chunk < TotalChunks) {
      const uint token = chunk / RowChunks;
      const uint first = (chunk % RowChunks) * PerChunk;
      uint4 data = chunks[c];
      thread const CacheElement *element = reinterpret_cast<thread const CacheElement *>(&data);
#pragma unroll
      for (uint e = 0; e < PerChunk; ++e)
        stage.values[(first + e) * 32 + token] = element[e];
    }
  }
}

// One tile of eight query rows x G heads over its split's run of its block
// list (`list`, `count` entries), or with a null list over its history's
// blocks, as splash_sparse_attention_tile, a tree's rows (`tree`) each
// masked to its path's rows of its block and, through a list, to those its
// row mask holds (`attended`). Takes 32 x G threads; every thread reaches
// each barrier.
template <uint KVHeads, uint QueryHeadsPerKVHead, typename CacheElement, bool Located = false>
__attribute__((always_inline)) inline void sparse_tile(
    device const bfloat *tile_queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint first_position, uint active_rows, device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits, uint split, device float *partials,
    device float *statistics, ulong slot, threadgroup SparseScratch<CacheElement> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint sg, uint lane) {
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint G = QueryHeadsPerKVHead;
  constexpr uint M = 8 * G;
  constexpr uint N = 32;
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint Threads = 32 * G;
  constexpr uint PerChunk = 16 / sizeof(CacheElement);
  constexpr uint RowChunks = D / PerChunk;
  constexpr uint MaxChunks = (32 * RowChunks + Threads - 1) / Threads;
  constexpr bool DoubleBuffered = SparseScratch<CacheElement>::kStages == 2u;
  static_assert(D == 256, "fragment maps assume D = 256");
  static_assert(SPLASH_ATTENTION_TILE_ROWS == 8 && SPLASH_ATTENTION_BLOCK_ROW_BITS == 8,
                "one simdgroup per G fused rows of an eight-row tile");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  const uint thread_index = sg * 32 + lane;
  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // This lane's fused rows are row and row + 1, the columns of its fragments;
  // a tile row past the active ones mirrors the last active row.
  const uint row = sg * 8 + fn;
  const uint2 tile_row(min(row / G, active_rows - 1), min((row + 1) / G, active_rows - 1));
  const uint2 causal_end = first_position + tile_row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint2 anchor = tree.rows ? uint2(tree.anchor) : causal_end;
  uint2 ancestors(0);
  if (tree.rows)
    ancestors = uint2(tree.rows[tile_row.x].ancestors & (attended ? attended[tile_row.x] : ~0u),
                      tree.rows[tile_row.y].ancestors & (attended ? attended[tile_row.y] : ~0u));

  using QueryElem = conditional_t<Quantized, half2, uint>;
  QueryElem queries[4][8];
  {
    device const ushort *q0 = reinterpret_cast<device const ushort *>(tile_queries) + row * D;
    device const ushort *q1 = q0 + D;
#pragma unroll
    for (uint b = 0; b < 4; ++b)
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const uint d = 64 * b + block_dimension(fm, t);
        const uint packed = uint(q0[d]) | (uint(q1[d]) << 16);
        if constexpr (Quantized)
          queries[b][t] = half2(clamp(bfloat_pair(packed), -65504.0f, 65504.0f));
        else
          queries[b][t] = packed;
      }
  }
  float2 output[32];
#pragma unroll
  for (uint d = 0; d < 32; ++d)
    output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);
  const SplashKvAddressing<KVHeads, D, CacheElement> addressing(kv, kv_head);

  uint buf = 0;
  if constexpr (DoubleBuffered) {
    // Prologue: populate stage[0] metadata and values for `begin`, then publish
    // with one barrier before entering the ping-pong loop (1 barrier per step).
    sparse_load_stage_meta<CacheElement, Located>(
        scratch.stage[0], begin, end, history, list, page_table, locations, location_pages, thread_index);
    uint4 init_chunks[MaxChunks];
    sparse_prefetch_values<KVHeads, Threads, CacheElement, Located, MaxChunks>(
        init_chunks, begin, end, history, list, page_table, locations, location_pages, addressing, thread_index);
    sparse_store_values<Threads, CacheElement, MaxChunks>(scratch.stage[0], init_chunks, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint step = begin; step < end; step += kSparseSgfBlocks) {
    const uint cur = DoubleBuffered ? buf : 0u;
    const uint nxt = DoubleBuffered ? (buf ^ 1u) : 0u;
    const uint next_step = step + kSparseSgfBlocks;
    const bool has_next = next_step < end;

    if constexpr (DoubleBuffered) {
      // Stage next step's metadata into the free ping-pong buffer while QK runs on stage[cur].
      if (has_next) {
        sparse_load_stage_meta<CacheElement, Located>(
            scratch.stage[nxt], next_step, end, history, list, page_table, locations, location_pages, thread_index);
      }
    } else {
      // Single-buffered BF16: populate metadata and values directly without a
      // pre-gather barrier (2 barriers per step instead of 3).
      sparse_load_stage_meta<CacheElement, Located>(
          scratch.stage[0], step, end, history, list, page_table, locations, location_pages, thread_index);
      uint4 chunks[MaxChunks];
      sparse_prefetch_values<KVHeads, Threads, CacheElement, Located, MaxChunks>(
          chunks, step, end, history, list, page_table, locations, location_pages, addressing, thread_index);
      sparse_store_values<Threads, CacheElement, MaxChunks>(scratch.stage[0], chunks, thread_index);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // This lane's four score tokens page_token(fm, s): which rows attend
    // each, its key rows, and for INT8 its scales.
    bool2 allowed[4];
    device const CacheElement *key_rows[4];
    float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const uint token = page_token(fm, s), slot_index = token / BlockTokens;
      const uint entry = scratch.stage[cur].entries[slot_index];
      const bool valid = entry != SplashSparseNoEntry;
      const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
      allowed[s] = bool2(valid && ((entry >> tile_row.x) & 1u) && position < causal_end.x &&
                             (position < anchor.x || ((ancestors.x >> min(position - anchor.x, 31u)) & 1u)),
                         valid && ((entry >> tile_row.y) & 1u) && position < causal_end.y &&
                             (position < anchor.y || ((ancestors.y >> min(position - anchor.y, 31u)) & 1u)));
      key_rows[s] = nullptr;
      if (valid) {
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.stage[cur].pages[slot_index]);
        const uint page_token_index = scratch.stage[cur].places[slot_index] * BlockTokens + token % BlockTokens;
        key_rows[s] = tensors.keys + ulong(page_token_index) * D;
        if constexpr (Quantized) {
          key_scale[s] = tensors.key_scales[page_token_index];
          value_scale[s] = tensors.value_scales[page_token_index];
        }
      }
    }

    float2 scores[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s)
      scores[s] = float2(0.0f);
    KeyRun<CacheElement> key_runs[2];
    key_runs[0] = {};
    if (key_rows[0])
      key_runs[0].load(key_rows[0] + 8 * fn);
#pragma unroll
    for (uint idx = 0; idx < 16; ++idx) {
      const uint b = idx >> 2, s = idx & 3;
      const uint kcur = idx & 1, knxt = kcur ^ 1;
      if (idx + 1 < 16) {
        const uint nb = (idx + 1) >> 2, ns = (idx + 1) & 3;
        key_runs[knxt] = {};
        if (key_rows[ns])
          key_runs[knxt].load(key_rows[ns] + 64 * nb + 8 * fn);
      }
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        if constexpr (Quantized)
          mma(scores[s], key_runs[kcur].step(t), queries[b][t]);
        else
          mma(scores[s], key_runs[kcur].step(t), bfloat_pair(queries[b][t]));
      }
    }

    constexpr float kScoreScaleLog2E = 0.0625f * 1.4426950408889634f;
    float2 local_max(-INFINITY);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      float2 score = scores[s];
      if constexpr (Quantized)
        score *= key_scale[s];
      score *= kScoreScaleLog2E;
      scores[s] = float2(allowed[s].x ? score.x : -INFINITY, allowed[s].y ? score.y : -INFINITY);
      local_max = max(local_max, scores[s]);
    }
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
    local_max = max(local_max, simd_shuffle_xor(local_max, 16));
    const float2 next_max = max(row_max, local_max);
    float2 probability[4];
    float2 local_sum(0.0f);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      probability[s] = float2(allowed[s].x ? fast::exp2(scores[s].x - next_max.x) : 0.0f,
                              allowed[s].y ? fast::exp2(scores[s].y - next_max.y) : 0.0f);
      local_sum += probability[s];
    }
    local_sum += simd_shuffle_xor(local_sum, 2);
    local_sum += simd_shuffle_xor(local_sum, 4);
    local_sum += simd_shuffle_xor(local_sum, 16);
    const float2 scale(next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f : fast::exp2(row_max.x - next_max.x),
                       next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f : fast::exp2(row_max.y - next_max.y));
    row_sum = row_sum * scale + local_sum;
    row_max = next_max;
    if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
      for (uint d = 0; d < 32; ++d)
        output[d] *= scale;
    }
    using WeightElem = conditional_t<Quantized, half2, float2>;
    WeightElem weights[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      if constexpr (Quantized) {
        weights[s] = half2(clamp(float2(allowed[s].x ? probability[s].x * value_scale[s] : 0.0f,
                                        allowed[s].y ? probability[s].y * value_scale[s] : 0.0f),
                                 -65504.0f, 65504.0f));
      } else {
        weights[s] = float2(allowed[s].x ? float(bfloat(probability[s].x * value_scale[s])) : 0.0f,
                            allowed[s].y ? float(bfloat(probability[s].y * value_scale[s])) : 0.0f);
      }
    }

    // Issue DRAM loads for the next step's values before PV MMA so device read
    // latency overlaps with all 128 FP16 PV MMAs on stage[cur].values.
    uint4 next_chunks[DoubleBuffered ? MaxChunks : 1];
    if constexpr (DoubleBuffered) {
      if (has_next) {
        sparse_prefetch_values<KVHeads, Threads, CacheElement, Located, MaxChunks>(
            next_chunks, next_step, end, history, list, page_table, locations, location_pages, addressing, thread_index);
      }
    }

    threadgroup const CacheElement *value_row = scratch.stage[cur].values + fm * N + 4 * fn;
    ValueRun<CacheElement> val_runs[2];
    val_runs[0].load(value_row);
#pragma unroll
    for (uint d = 0; d < 32; ++d) {
      const uint vcur = d & 1, vnxt = vcur ^ 1;
      if (d + 1 < 32)
        val_runs[vnxt].load(value_row + (d + 1) * 8 * N);
      mma(output[d], val_runs[vcur].step(0), weights[0]);
      mma(output[d], val_runs[vcur].step(1), weights[1]);
      mma(output[d], val_runs[vcur].step(2), weights[2]);
      mma(output[d], val_runs[vcur].step(3), weights[3]);
    }

    if constexpr (DoubleBuffered) {
      if (has_next) {
        sparse_store_values<Threads, CacheElement, MaxChunks>(scratch.stage[nxt], next_chunks, thread_index);
        // Publishes stage[nxt] (metadata + values) for the next step and marks
        // stage[cur] free for overwrite in the step after that.
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      buf = nxt;
    } else if (has_next) {
      // PV's reads of the stage and every lane's reads of the entries end
      // before the next step replaces them.
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  device float *target = partials + slot * M * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    target[row * D + 8 * d + fm] = output[d].x;
    target[(row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    constexpr float kLn2 = 0.6931471805599453f;
    device float *stat = statistics + (slot * M + row) * 2;
    stat[0] = row_max.x * kLn2;
    stat[1] = row_sum.x;
    stat[2] = row_max.y * kLn2;
    stat[3] = row_sum.y;
  }
}
} // namespace q8sgf
