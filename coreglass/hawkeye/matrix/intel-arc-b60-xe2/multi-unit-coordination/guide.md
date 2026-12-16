# multi-unit-coordination — intel-arc-b60-xe2

Within a sub-group, independent accumulator chains keep the SIMD pipes
issued. Unroll k, hold 4 accumulators, feed with vector loads. Xe also
dual-issues scalar/vector where the scheduler allows — scalar fixups hide
behind vector math.
