"""compare() groups the eligible baselines once; the per-row answers must not move.

The reference below is the per-row filter-and-sort formulation that compare() replaced, kept so the two are
compared on the same ledger instead of on a hand-written expectation.
"""
import unittest

from coreglass import ledger

CFG = {"models": [{"label": "M"}], "engines": [{"label": "E"}]}


def reference_compare(rows, cfg):
    out = []
    for r in rows:
        earlier = sorted((x for x in rows if (x["chip"], x["stack"]) == (r["chip"], r["stack"])
                          and x["date"] < r["date"] and not x.get("contaminated") and not x.get("noisy")),
                         key=lambda x: x["date"])
        prev = earlier[-1] if earlier else None
        cells, regressions = {}, []
        for name in ledger.metric_names(cfg):
            m = r["metrics"].get(name)
            if not m or m.get("median") is None:
                continue
            v = m["median"]
            past = [x["metrics"][name]["median"] for x in earlier if name in x["metrics"]]
            best = (min if name.endswith(ledger.LOWER_IS_BETTER) else max)(past) if past else None
            p = prev["metrics"].get(name) if prev else None
            d_prev = ledger.pct(v, p["median"], name) if p else None
            cells[name] = (v, d_prev, ledger.pct(v, best, name) if best is not None else None)
            spread = max(m.get("max", v) - m.get("min", v), p.get("max", 0) - p.get("min", 0)) if p else 0
            if (d_prev is not None and d_prev < -ledger.FLAG_PCT
                    and abs(v - p["median"]) > 2 * spread and not r.get("noisy")):
                regressions.append((name, d_prev))
        out.append((r, prev, cells, regressions))
    return out


def ledger_rows():
    """Four targets, twelve days each, two rows per date so ties are exercised, plus a contaminated and a noisy row
    and rows that lack a metric."""
    names = ledger.metric_names(CFG)
    rows = []
    for g in range(4):
        for d in range(12):
            metrics = {}
            for i, name in enumerate(names):
                if (g + d + i) % 7 == 0:
                    continue
                v = 100.0 + g * 10 + d * (1.5 if i % 2 else -1.25) + i
                metrics[name] = {"median": v, "min": v - 0.4, "max": v + 0.4}
            row = {"date": f"2026-11-{d // 2 + 1:02d}", "chip": f"C{g}", "stack": "s" if g % 2 else "t",
                   "wheel": "0+a", "driver": "x", "kernel_id": "k", "os": "linux", "metrics": metrics}
            if (g, d) == (1, 3):
                row["contaminated"] = True
            if (g, d) == (2, 5):
                row["noisy"] = True
            rows.append(row)
    return rows


class LedgerCompareGrouping(unittest.TestCase):
    def test_grouped_compare_matches_the_per_row_formulation(self):
        rows = ledger_rows()
        self.assertEqual(ledger.compare(rows, CFG), reference_compare(rows, CFG))

    def test_previous_day_is_the_latest_earlier_eligible_row(self):
        for r, prev, _, _ in ledger.compare(ledger_rows(), CFG):
            if prev is None:
                continue
            self.assertLess(prev["date"], r["date"])
            self.assertEqual((prev["chip"], prev["stack"]), (r["chip"], r["stack"]))
            self.assertFalse(prev.get("contaminated") or prev.get("noisy"))

    def test_a_row_with_no_eligible_baseline_has_no_previous_day(self):
        rows = [dict(r, noisy=True) for r in ledger_rows()]
        self.assertEqual([prev for _, prev, _, _ in ledger.compare(rows, CFG)], [None] * len(rows))

    def test_a_contaminated_row_without_a_target_still_raises_keyerror(self):
        rows = ledger_rows() + [{"date": "2026-11-01", "metrics": {}, "contaminated": True}]
        with self.assertRaises(KeyError):
            ledger.compare(rows, CFG)
        with self.assertRaises(KeyError):
            reference_compare(rows, CFG)


if __name__ == "__main__":
    unittest.main()
