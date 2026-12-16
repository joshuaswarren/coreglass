# warp-wave-reduction — intel-arc-b60-xe2

Xe reductions belong in `sub_group::shuffle_*` butterfly ops, not local
memory + `group_barrier`. Use `shuffle_xor` when every lane needs the result,
`shuffle_down` for lane-0 only. One atomic per sub-group, not per work-item.
