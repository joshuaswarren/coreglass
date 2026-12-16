# multi-unit-coordination — amd-rx9070-rdna4

Within a wave, independent accumulator chains keep the VALU pipes issued.
Unroll k, hold 4 accumulators, feed with float4 loads. RDNA also dual-issues
SALU/VALU where the scheduler allows — scalar fixups on a second pipe hide
behind vector math. Not to be confused with WMMA 'multi-unit' usage.
