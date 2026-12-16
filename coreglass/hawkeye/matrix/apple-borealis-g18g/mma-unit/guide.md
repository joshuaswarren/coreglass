# mma-unit — apple-borealis

AGX's matrix path is the cooperative/simdgroup matrix ops (GLSL: simdgroup
matrix extensions; Metal: `simdgroup_matrix` / `metal::matrix`). Stage
fp16/bf16 operands in threadgroup memory, accumulate fp32. If the installed
Mesa build lacks the matrix extension, the cell documents the fallback —
record which path the driver took.
