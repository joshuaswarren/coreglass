# mma-unit — nvidia-sm120

`mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32` is the tensor path on SM120.
Fragments: `wmma::fragment` in CUDA, or raw PTX `mma.sync`/`ldmatrix` when the
wmma headers get in the way. Expected counters: `sm__inst_executed_pipe_tensor`
rises, `sm__inst_executed_pipe_fma` falls, DRAM share stays flat — the win is
math-pipe substitution, not less memory traffic. On SM120a parts also evaluate
`tcgen05.mma` + TMEM accumulators; consumer SM120 (non-`a`) does not expose
them.
