# producer-consumer — nvidia-sm120

The pattern: dedicated producer warps issue `cp.async`/`TMA` into a rotating
shared ring; consumer warps run the math. Synchronize per stage with named
barriers (`bar.sync id, count` / `bar.arrive`) so producers only wait on slot
reuse, never on math. On SM90+ `mbarrier` objects carry the arrival count and
phase — prefer them for >2 stages. Check `sm__warps_active` and issue-slot
utilization, not just wall time.
