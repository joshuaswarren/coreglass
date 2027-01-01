# The RAM and CPU of the screen-seeing loop (G26)

`receipts/action-loop-footprint/receipt.json` is the committed baseline: the resident set and the
CPU of the local screen-seeing loop, stage by stage, over the ten desktop tasks of
`coreglass.action_tasks`, measured on a mid-range desktop CPU inside the G26 budget of 4 CPUs and
8 GiB. This page says what was measured, what the numbers are, and how to read them.

## What runs

One turn of the loop is `coreglass.action_loop` plus the check that follows it:

| stage | what happens | program |
|---|---|---|
| `capture` | the whole screen is written to a PNG | `scrot -o` |
| `ocr` | the PNG is read into words with boxes | `tesseract IMAGE - --psm 11 tsv`, one OpenMP thread |
| `decide` | the runner picks the word group the instruction names | Python, in the runner |
| `click` | the pointer moves to the centre of the box and clicks; the pointer is read back | `xdotool mousemove X Y click 1`, then `xdotool getmouselocation` |
| `verify` | after a 150 ms settle the screen is captured and read again; the expected result must be on it | `scrot`, `tesseract` |

`turn` is capture through click, the screen-to-action latency the task suite gates on. `cycle` is
capture through the verified result: the whole turn. Nothing else is in the measured window: the
window the task is painted in is started before it, and the readiness of the window (OCR until the
title reads) is before it too.

The workflow is the ten desktop tasks of `coreglass.action_tasks` (`d01` to `d10`: Apply, Run
Bench, export, Save, Start 2, Apply & Close, Sync Now, Rename, Maximise, Confirm Order), each
painted in a Tk window on an Xvfb display of 800×520. Every task ran three times after one
unrecorded warm-up round, so the receipt has 30 turns. All thirty clicked their label, and the
result was read on screen at the first settle every time.

## The machine

| | |
|---|---|
| CPU | AMD FX-8370 Eight-Core Processor, 6 online |
| memory | 18 GiB in the guest; the run was held to **8 GiB** by `memory.max` |
| CPUs the loop could use | **4**, by `cpu.max` (`CPUQuota=400%`): the same limits as the `--cpus=4 --memory=8g` container of the CI jobs |
| system | Debian GNU/Linux 12 (bookworm), kernel 7.0.14-32-pve, Python 3.11.2 |
| tools | tesseract 5.3.0, scrot 1.8.1, xdotool 3.20160805.1, Xvfb 2:21.1.7, Tk 8.6 |
| load average when the run began | 5.65, 5.93, 7.18 (other work on the host; see "wall and CPU" below) |

```
systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G \
    python3 tools/bench_action_profile.py -o receipts/action-loop-footprint/receipt.json
```

## The profile

Each number is the mean over the 30 turns unless it says p50 or p95. RSS is the resident set of
the loop's process tree: the runner and the program of the stage, not the X server or the window.
100% CPU is one logical CPU.

| stage | wall p50 ms | wall p95 ms | wall mean ms | wall max ms | share of cycle | CPU ms (mean) | CPU % | RSS mean MiB | RSS peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capture | 29.71 | 67.69 | 33.64 | 76.51 | 4.0% | 28.22 | 83.89 | 26.5 | 31.3 |
| ocr | 235.03 | 375.43 | 258.35 | 510.56 | 30.7% | 247.08 | 95.64 | 49.1 | 61.5 |
| decide | 0.65 | 0.8 | 0.66 | 0.83 | 0.1% | 0.14 | 21.49 | 24.5 | 24.9 |
| click | 108.87 | 124.46 | 111.22 | 126.71 | 13.2% | 7.79 | 7.01 | 26.7 | 28.4 |
| verify | 425.5 | 518.09 | 438.71 | 618.03 | 52.1% | 277.89 | 63.34 | 40.1 | 61.5 |
| turn (capture to click) | 373.86 | 568.28 | 403.87 | 673.19 | 47.9% | 283.24 | 70.13 | 40.9 | 61.5 |
| cycle (capture to verified) | 807.58 | 1186.31 | 842.58 | 1191.28 | 100.0% | 561.13 | 66.6 | 40.5 | 61.5 |

The census runs each program the loop ran once more, five times, under `wait4`: the peak is the
program's own `VmHWM`, read from `/proc/PID/status` until it exited, and the CPU is the kernel's
`ru_utime+ru_stime` of the run. The peak is a lower bound: what a program allocates between the last
reading and its exit is not in it.

| program | command | runs | peak RSS MiB (max / mean) | CPU ms (mean / max) |
|---|---|---:|---:|---:|
| scrot | scrot -o census.png | 5 | 7.1 / 7.0 | 25.608 / 26.107 |
| tesseract | tesseract census.png - --psm 11 tsv | 5 | 37.6 / 37.6 | 305.544 / 324.32 |
| xdotool click | xdotool mousemove 204 167 click 1 | 5 | 3.4 / 3.4 | 3.454 / 3.788 |
| xdotool pointer | xdotool getmouselocation --shell | 5 | 3.5 / 3.5 | 3.243 / 3.515 |
| runner | python3 tools/bench_action_profile.py | - | 25.9 | - |

The resident set of the loop's tree over the two stages that hold memory, in 25 ms buckets since
the stage began (mean over the turns that reached the bucket):

| ms since the stage began | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | 325 | 375 | 400 | 425 | 450 | 475 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCR, loop resident MiB | 30.4 | 50.5 | 53.0 | 53.8 | 54.4 | 56.9 | 59.2 | 59.9 | 60.2 | 58.3 | 49.9 | 60.2 | 60.5 | 60.7 | 60.5 | 60.6 | 60.9 | 60.9 | 60.9 |

| ms since the stage began | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | 325 | 350 | 375 | 400 | 425 | 450 | 475 | 500 | 525 | 550 | 600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| verify, loop resident MiB | 24.5 | 24.6 | 24.6 | 24.5 | 24.5 | 24.5 | 28.6 | 30.2 | 45.5 | 51.5 | 53.0 | 54.3 | 55.5 | 59.2 | 60.1 | 60.4 | 56.7 | 51.7 | 51.5 | 60.8 | 60.7 | 60.5 | 60.5 | 60.5 |

## How to read it

**Memory.** The loop is a 26 MiB Python runner that, twice per cycle, becomes a 61 MiB tree for
the lifetime of one tesseract: the OCR model is loaded, the resident set climbs to 61 MiB over the
first 175 ms of the read, and the whole 37.6 MiB is gone when tesseract exits. Nothing is held
between turns — the runner's own resident set is 23.9 to 24.9 MiB at every boundary and 25.9 MiB
at its peak — and scrot and xdotool are under 8 MiB each. The peak the gate sees, 61.5 MiB, is 3%
of the 2 GiB budget. The desktop the loop acts on (Xvfb and the Tk window, which are the harness here)
holds another 87 MiB and is counted apart, as `surface_rss_bytes`.

**CPU.** A cycle uses 561 ms of CPU over 843 ms of wall: 67% of one core, and no more than about
one core at a time, because every stage is the runner waiting on one single-threaded program
(the highest stage, OCR, averages 96%). Where it goes:

- the two stages that read the screen are 94% of the loop's CPU: 247 ms in `ocr` and 278 ms in
  `verify`, at 96% and 63% of a core (one OpenMP thread, `OMP_THREAD_LIMIT=1`). `verify` also holds
  the second capture and the settle. With that capture taken out at the cost of the first,
  tesseract itself is about 88%. `verify` is half of the cycle's CPU and more than half of its wall.
- scrot takes 28 ms of CPU for a 30 ms capture: 84% of a core, 5% of the cycle's CPU, and about as
  much again inside `verify`.
- the click is waiting, not work: 109 ms of wall for 7.8 ms of CPU (7%). The two xdotool runs
  cost 6.5 ms together. Starting xdotool and connecting to the display takes 43 ms here
  (`xdotool version`), and `xdotool click 1` takes 146 ms on its own against 44 ms with
  `--delay 0`: the pause the click holds between the press and the release by default is 100 ms
  of the stage, the largest single wait in the loop after the two OCR reads.
- `decide`, the only stage that is the runner's own work, is 0.65 ms of wall and 0.14 ms of CPU.

**Wall and CPU.** The CPU numbers are time the kernel accounted to the runner and its children,
so no waiting is in them; the wall numbers carry all of it. The host had a load average of 5.65
when the run began, and the spread from p50 to max (OCR 235 to 511 ms) is that waiting. CPU time
is not immune to a shared host either — cache contention and clock changes moved the same read
between 222 and 327 ms across the thirty turns — but it moves far less than the walls do.

**The observer.** The profiler reads the process tree every 25 ms and at every boundary; that cost
25 ms of CPU per cycle (4.3% of the cycle's CPU), measured with `time.thread_time()` and taken
back out of every stage's `cpu_ms`. It is reported beside as `profiler_cpu_ms`, and the gate fails
a run in which the profiler used more than a tenth of the loop.

## The gate

`coreglass.action_profile.analyze()` judges every receipt, the committed one included
(`tests/test_action_profile.py` runs it on the baseline). Nothing in the summary is taken on
trust: the stage summary and the curve are made again from the per-turn rows, and every stage
number must be one a stopwatch could have produced. It fails when:

- a turn left a stage out, did not click its label, or did not read the result on screen, by its
  own verdict or by the label, the pointer and the result text it recorded;
- a stage's `cpu_ms` is not its runner's and children's CPU minus the profiler's, exceeds what the
  machine's CPUs can do in its wall, or its resident-set readings do not run from 0 to its wall
  (the surface's CPU is a whole number of 10 ms ticks, and may be 4 of them above that);
- a resident-set reading is zero, or a turn has no reading between its boundaries;
- the turns are not each declared task once in each declared round;
- fewer than 20 turns were recorded, or the receipt is not `measured`;
- the machine is bigger than 4 CPUs or 8 GiB, or the loop's tree reached 2 GiB;
- the census lacks a program of the loop or one of its runs failed;
- given `--baseline`, a stage or a program peaks above the baseline's RAM by more than
  `--ram-headroom` (default 100%), or the baseline lacks one of those peaks. CPU and wall time
  are not compared with the baseline: they belong to the machine they ran on.

## Reproducing it

On a machine with tesseract, scrot, xdotool, Xvfb and `python3-tk`:

```
systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G \
    python3 tools/bench_action_profile.py --baseline receipts/action-loop-footprint/receipt.json \
        -o out/action-profile.json
```

Exit 0 is a profile that passed the gate and stayed within twice the baseline's RAM; exit 1 is a
gate failure, written into the receipt; exit 2 is a run that could not happen, which leaves no
receipt and removes an earlier one at the path. Wrong arguments are exit 2 as well, but they
touch nothing.

The `profile` job of `.github/workflows/action-loop.yml` does the same on every pull request and
push to `main`, in the `tools/ci/action-profile.Dockerfile` container with `--cpus=4 --memory=8g`
and no network, and fails on anything above. Its receipt is uploaded as the
`action-profile-receipt` artifact. `coreglass.action_profile.markdown()` prints any
`coreglass/action-profile/v1` receipt as the tables above.
