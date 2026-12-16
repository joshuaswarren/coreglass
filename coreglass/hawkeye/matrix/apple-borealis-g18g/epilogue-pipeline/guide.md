# epilogue-pipeline — apple-borealis

Fuse bias + activation + type convert + vector store into the producing
shader. A second pass reading the GEMM output pays a full extra memory
round-trip; fold the epilogue into the tile loop and write once. Use
float16_t stores where the consumer accepts them.
