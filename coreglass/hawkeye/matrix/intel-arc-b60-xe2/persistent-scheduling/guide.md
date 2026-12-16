# persistent-scheduling — intel-arc-b60-xe2

Fixed work-group count + grid-stride over tiles: prologue amortized, tail
gone, L2/L3 reuse across consecutive tiles. Keep the register/local-memory
footprint inside the occupancy budget or persistence costs more than it
saves.
