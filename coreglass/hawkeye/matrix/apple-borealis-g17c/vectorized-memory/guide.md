# vectorized-memory — apple-borealis

Use `vec4`/`uvec4`/`dvec2` element types so each invocation moves 16+ B.
Unaligned access decomposes to scalar ops on some drivers — pin buffer
alignment. Check shaderdb VMEM/ALU op counts and agx_stats GPU busy share.
