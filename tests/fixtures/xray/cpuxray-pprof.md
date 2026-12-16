# pprof: `train.py`

- **Sample type:** `cpu` (us), 2300 samples over 4.6 s
- **Attributed** charges standard-library and runtime leaf time to the nearest project frame; **flat** is time in the function itself; **cumulative** includes callees.
- Sampled data has sampling error and is discovery evidence only: time a change with `cpu-xray iterate` or `abba`.

| # | Function | Attributed % | Flat % | Cumulative % | Hot line |
|---|---|---|---|---|---|
| 1 | `matmul` | 42.0 | 38.5 | 55.0 | `src/mm.c:88` |
| 2 | `tokenize` | 9.1 | 7.2 | 9.2 | `src/tok.c:13` |
| 3 | `io_read` | 3.4 | 3.4 | 3.4 | `src/io.c:9` |
