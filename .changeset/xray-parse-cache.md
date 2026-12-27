"""xray report parse cache: one hash per repeated receipt load after the first (7.2x-7.9x on real-scale traces)

The app's xray diff view re-parses both receipts of a before/after pair on
every open while unrelated rows evolve; each view paid two full ingest
chains. The cache keys a report by the receipt's path, its bytes, and a
blake2b stamp of the loaded parser sources — a receipt edit or a parser
update each lands on a new key — and returns the stored report when the key
matches; the first caller still parses. (The `xray --diff` CLI gate calls
`load_report` without `cache_dir` and is unchanged: a fresh CI machine would
start from an empty cache anyway.)

- `xray.load_report(path, cache_dir=...)`: opt-in; the default path is
  untouched. Saved `xray-report/v2` documents still short-circuit before the
  cache (nothing to cache). Cache writes are atomic (tmp + replace) and the
  directory keeps at most `CACHE_MAX_ENTRIES` (32) newest reports; a
  corrupt, foreign-schema, or stale entry is ignored and the parse reruns.
  A report whose parse produced `skipped` rows is never cached.
- `app.xray_diff` passes `DATA / "xray-cache"`: a sibling directory the
  receipts listing never globs, so no cache file can appear as a receipt.
- `tools/bench_xray_report_cache.py`: matched benchmark on a synthetic but
  structurally real chrome-trace dispatch capture. 20k events (4.2 MiB):
  543.6 ms uncached vs 75.0 ms cached (7.2x); 60k events (12.6 MiB): 2.15 s
  vs 271 ms (7.9x). Cache-hit reports assert equal to direct parses in the
  benchmark and in fourteen unit tests covering staleness (edited receipt),
  a parser-source change, corruption, foreign payloads, skipped-parse
  refusal, the entry cap, the saved-report short-circuit, and atomic write
  cleanliness. Full `tests/test_xray.py` (236 tests) and the diff
  json-parity suite pass unchanged.
"""
