# quantized-precision — intel-arc-b60-xe2

Narrow paths on Xe2: int8/uint8 loads with integer MAC, fp16/bf16 storage with
fp32 accumulate, and XMX joint_matrix for the matmul case. The check is the
combination of EU busy share falling and XMX pipe rising where matrix tiles
apply; record byte-width of loads in the receipt.
