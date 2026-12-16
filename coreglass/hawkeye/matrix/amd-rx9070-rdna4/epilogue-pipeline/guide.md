# epilogue-pipeline — amd-rx9070-rdna4

Fuse bias + activation + type convert + vector store into the producing
kernel. `__half2`/`float4` stores cut store instructions 2-4x. For split-K
reduction keep the cross-block combine in LDS/registers — never a second
global pass just for the tail.
