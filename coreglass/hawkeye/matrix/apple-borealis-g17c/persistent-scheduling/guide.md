# persistent-scheduling — apple-borealis

Fixed work-group count + grid-stride over tiles: prologue amortized, tail
gone, cache reuse across consecutive tiles. Keep the register/threadgroup
footprint inside the occupancy budget or persistence costs more than it
saves. AGX shaderdb reports gprs/threads — watch both.
