# async-pipelines — nvidia-sm120

`cp.async.cg.shared.global [dst],[src],16` moves 16 B global->shared without
registers or LSU wavefronts. The pipeline contract: issue N stages ahead,
`cp.async.commit_group`, `cp.async.wait_group N-1`, `__syncthreads`. On SM90+
prefer TMA + `mbarrier` for >16 KB tiles. Verification: warps_active during
copy phases rises; LSU instruction count for staging falls.
