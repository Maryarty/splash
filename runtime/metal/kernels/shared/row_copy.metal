#include "metal/abi/KernelABI.h"

// Vectorized raw-bit BF16 row copy (ops::RowCopy).
// Preserves the host's 1-thread-per-element dispatch grid while coalescing
// into 128-bit (uint4, 8 bf16/thread) or 64-bit (ushort4, 4 bf16/thread)
// memory ops when row geometry is aligned, with an exact ushort fallback.
kernel void copy_rows_bf16(device const bfloat *source [[buffer(0)]],
                           device bfloat *destination [[buffer(1)]],
                           constant RowCopyParams &p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
  const uint align_mask = p.width | p.source_stride | p.source_column |
                          p.destination_stride | p.destination_column;
  if ((align_mask & 7u) == 0u) {
    const uint vec_width = p.width >> 3;
    const ulong total_vecs = ulong(p.rows) * vec_width;
    if (ulong(index) >= total_vecs)
      return;
    const uint row = index / vec_width;
    const uint col = index - row * vec_width;
    device const uint4 *src8 = reinterpret_cast<device const uint4 *>(source);
    device uint4 *dst8 = reinterpret_cast<device uint4 *>(destination);
    dst8[ulong(p.destination_row + row) * (p.destination_stride >> 3) +
         (p.destination_column >> 3) + col] =
        src8[ulong(p.source_row + row) * (p.source_stride >> 3) +
             (p.source_column >> 3) + col];
    return;
  }
  if ((align_mask & 3u) == 0u) {
    const uint vec_width = p.width >> 2;
    const ulong total_vecs = ulong(p.rows) * vec_width;
    if (ulong(index) >= total_vecs)
      return;
    const uint row = index / vec_width;
    const uint col = index - row * vec_width;
    device const ushort4 *src4 = reinterpret_cast<device const ushort4 *>(source);
    device ushort4 *dst4 = reinterpret_cast<device ushort4 *>(destination);
    dst4[ulong(p.destination_row + row) * (p.destination_stride >> 2) +
         (p.destination_column >> 2) + col] =
        src4[ulong(p.source_row + row) * (p.source_stride >> 2) +
             (p.source_column >> 2) + col];
    return;
  }
  if (ulong(index) >= ulong(p.rows) * p.width)
    return;
  const uint row = index / p.width;
  const uint column = index - row * p.width;
  reinterpret_cast<device ushort *>(destination)
      [ulong(p.destination_row + row) * p.destination_stride +
       p.destination_column + column] =
      reinterpret_cast<device const ushort *>(source)
          [ulong(p.source_row + row) * p.source_stride + p.source_column +
           column];
}
