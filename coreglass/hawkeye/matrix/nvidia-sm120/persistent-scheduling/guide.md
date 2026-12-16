# persistent-scheduling — nvidia-sm120

Replace `blockIdx -> tile` with a grid-stride loop over a *fixed* grid sized
to fill the device. Wins: prologue amortized, tail imbalance gone, L2 tile
reuse across consecutive tiles. Risks: register/shared footprint must fit the
max-active-blocks budget or occupancy drops below the naive version — check
`launch__occupancy_limit_registers` and warps_active.
