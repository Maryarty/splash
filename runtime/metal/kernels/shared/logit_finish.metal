#include "metal/abi/KernelABI.h"
#include "metal/abi/LogitFinish.h"

#include <metal_stdlib>

using namespace metal;

// The finish of a head's logits (metal/abi/LogitFinish.h), in place, a
// thread a logit: threadgroup (column group, row). tanh is the precise one,
// as the softcap's fp32 reference computes it.
kernel void logit_finish(device float *logits [[buffer(0)]], constant LogitFinishParams &p [[buffer(1)]],
                         uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.y;
  if (row >= p.rows) return;
  const uint tile_base = group.x * LOGIT_FINISH_THREADS;
  // Uniform fast exit when no softcap is active and the entire tile is in-bounds.
  if (p.softcap == 0.0f && tile_base + LOGIT_FINISH_THREADS <= p.tokens) return;
  const ulong row_base = ulong(row) * p.vocabulary;
  // Vectorized 128-bit -INFINITY fill for fully-padded tiles.
  if (tile_base >= p.tokens && (p.vocabulary & 3u) == 0u &&
      tile_base + LOGIT_FINISH_THREADS <= p.vocabulary) {
    if (tid < (LOGIT_FINISH_THREADS >> 2)) {
      reinterpret_cast<device float4 *>(logits + row_base + tile_base)[tid] =
          float4(-INFINITY);
    }
    return;
  }
  const uint token = tile_base + tid;
  if (token >= p.vocabulary) return;
  device float &logit = logits[row_base + token];
  if (token >= p.tokens)
    logit = -INFINITY;
  else if (p.softcap != 0.0f)
    logit = p.softcap * precise::tanh(logit / p.softcap);
}
