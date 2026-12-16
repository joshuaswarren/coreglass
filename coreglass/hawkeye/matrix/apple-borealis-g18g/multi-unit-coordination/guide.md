# multi-unit-coordination — apple-borealis

Within a simdgroup, independent accumulator chains keep the ALU pipes
issued. Unroll k, hold 4 accumulators, feed with vector loads. AGX also
dual-issues scalar/vector where the scheduler allows — scalar fixups hide
behind vector math.
