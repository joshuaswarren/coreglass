# shared-memory-layout — intel-arc-b60-xe2

Xe local memory (SYCL `local_accessor`) is banked like other SIMT scratch:
pad the leading dimension or swizzle indices so a warp's column reads land
on different banks. There is no public bank-conflict counter in Level Zero
metrics — the honest check is EU stall/issue density plus the layout itself.
