# async-pipelines — amd-rx9070-rdna4

No `cp.async` on RDNA. The pipeline primitive is: issue `global_load`/`buffer_load`
into registers or straight to LDS (`__builtin_amdgcn_global_load_lds`), then
`s_waitcnt vmcnt(N)` / `lgkmcnt` to order completion — overlapped with compute
on a second LDS buffer. `s_setprio` can demote prefetch traffic. Check VMEM
issue overlap and LDS bank conflicts, not just elapsed time.
