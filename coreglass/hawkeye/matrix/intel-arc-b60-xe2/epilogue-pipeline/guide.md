# epilogue-pipeline — intel-arc-b60-xe2

Fuse bias + activation + type convert + vector store into the producing
kernel. On Xe a second kernel reading the GEMM output pays a full extra
memory round-trip; fold the epilogue into the tile loop and write once.
