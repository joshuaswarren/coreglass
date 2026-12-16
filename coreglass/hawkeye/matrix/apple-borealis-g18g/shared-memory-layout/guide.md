# shared-memory-layout — apple-borealis

AGX threadgroup memory conflicts when lanes hit the same bank phase.
Pad the leading dimension (64+1 elements) or swizzle the index. There is no
public bank-conflict counter in AGX shaderdb — check ALU issue density and
the layout itself.
