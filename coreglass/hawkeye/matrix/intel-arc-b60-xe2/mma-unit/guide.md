# mma-unit — intel-arc-b60-xe2

Xe2's matrix path is the XMX engine behind `joint_matrix` (oneAPI SYCL matrix
extension). Tiles of 16x16x16 in fp16/bf16, fp32 accumulate, accessed
per-sub-group. The naive scalar-FMA form never touches XMX; the check is
`xmx_pipe_active` in Level Zero metrics, not just wall time.
