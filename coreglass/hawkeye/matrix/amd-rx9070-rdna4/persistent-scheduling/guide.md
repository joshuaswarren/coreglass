# persistent-scheduling — amd-rx9070-rdna4

Fixed grid + grid-stride over tiles: prologue amortized, tail gone, L2 reuse
across consecutive tiles. Keep the register/LDS footprint inside the
occupancy budget or persistence costs more than it saves — check VGPR/SGPR
counts in RADV shaderstats.
