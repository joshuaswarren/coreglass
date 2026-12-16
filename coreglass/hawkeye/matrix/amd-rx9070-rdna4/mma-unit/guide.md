# mma-unit — amd-rx9070-rdna4

RDNA4's matrix path is WMMA: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
(fp16) via the `wmma::fragment` API in HIP, or `v_wmma_*` in inline asm. There
is no Hopper-style `wgmma`; MFMA (CDNA) does not exist on RDNA. Stage operands
in LDS with a padded stride, accumulate in f32. Check VALU instruction share
falls and VGPR count stays under the occupancy budget.
