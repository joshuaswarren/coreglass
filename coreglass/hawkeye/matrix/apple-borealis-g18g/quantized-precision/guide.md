# quantized-precision — apple-borealis

Narrow paths on AGX: int8/uint8 storage with integer dot, fp16/bf16 storage
with fp32 accumulate, and simdgroup matrix tiles for matmul. Loads shrink
with operand width; check shaderdb ALU/VMEM op counts plus agx_stats GPU
busy share.
