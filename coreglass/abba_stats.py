"""Winner's Curse statistics for ABBA best-of-N picks (`coreglass abba-stats`).

Clean-room implementation: standard library only.

When N benchmark candidates race and the best one is kept, the winner's
measured advantage is biased upward by selection — the arm that won did so
partly because its noise landed well. Two quantities gate an honest claim:

* Expected inflation of the best-of-N noise draw,
  ``sigma * sqrt(2 ln N)`` — the average amount the winner's measured score
  exceeds its true score *because it was picked*, for N iid arms of equal
  true merit measured with per-arm stddev ``sigma``.

* The Bonferroni significance bar for the best-vs-runner-up difference.
  Picking a winner makes N-1 implicit pairwise comparisons; each must clear
  a split alpha ``alpha / (N-1)``, so the paired difference bar is
  ``z(1 - alpha/(2(N-1))) * sigma * sqrt(2)`` for independent arms.

``--advantage D`` supplies the measured best-vs-runner-up gap in the same
units as ``--sigma``: a gap below the bar is flagged as an apparent win
inside selection noise — the classic Winner's Curse outcome of a benchmark
sweep that "found" a fast config that serving never sees.

Report schema: ``coreglass/abba-stats/v1``. Exit 1 on findings.
"""

from __future__ import annotations

import math

AUDIT_SCHEMA = "coreglass/abba-stats/v1"
DEFAULT_ALPHA = 0.05


def _norm_ppf(p):
    """Inverse standard normal CDF. Winitzki seed + Newton refinement."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    a = 8.0 * (math.pi - 3.0) / (3.0 * math.pi * (4.0 - math.pi))
    y = 2.0 * p - 1.0
    ln = math.log(1.0 - y * y)
    t = 2.0 / (math.pi * a) + ln / 2.0
    z = math.copysign(math.sqrt(max(0.0, math.sqrt(t * t - ln / a) - t)), y)
    for _ in range(8):  # Newton on Phi(z) - p
        cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        z -= (cdf - p) / pdf
    return z


def stats(trials, sigma=None, advantage=None, alpha=DEFAULT_ALPHA):
    """`coreglass/abba-stats/v1` for a best-of-N ABBA pick."""
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 2:
        raise ValueError("--trials must be an integer >= 2")
    if not (isinstance(alpha, (int, float)) and 0 < alpha < 1):
        raise ValueError("--alpha must be in (0, 1)")
    if sigma is not None and not (isinstance(sigma, (int, float)) and sigma > 0):
        raise ValueError("--sigma must be positive")
    if advantage is not None and sigma is None:
        raise ValueError("--advantage needs --sigma (same units)")

    comparisons = trials - 1  # best arm vs every other arm
    bonf_alpha = alpha / comparisons
    z_star = _norm_ppf(1.0 - bonf_alpha / 2.0)
    bar_sigma_units = z_star * math.sqrt(2.0)  # independent arms: diff sd = sigma*sqrt(2)
    inflation_sigma_units = math.sqrt(2.0 * math.log(trials))

    report = {"schema": AUDIT_SCHEMA, "trials": trials, "alpha": alpha,
              "comparisons": comparisons, "bonferroni_alpha": bonf_alpha,
              "z_star": z_star,
              "expected_winner_inflation_sigma": inflation_sigma_units,
              "paired_bar_sigma": bar_sigma_units,
              "sigma": sigma, "advantage": advantage, "findings": []}
    if sigma is not None:
        report["expected_winner_inflation"] = sigma * inflation_sigma_units
        report["paired_bar"] = sigma * bar_sigma_units
    if advantage is not None:
        report["bar"] = sigma * bar_sigma_units
        report["advantage_in_sigma"] = advantage / sigma
        if advantage < report["bar"]:
            report["findings"].append({
                "kind": "advantage-below-winner-curse-bar",
                "advantage": advantage, "bar": report["bar"],
                "detail": "measured best-vs-runner-up gap does not clear the "
                          "selection-noise bar — an apparent win consistent "
                          "with Winner's Curse"})
        report["ok"] = not report["findings"]
    else:
        report["ok"] = True
    return report


def stats_text(report):
    lines = [f"abba stats: best-of-{report['trials']} pick, alpha {report['alpha']}"]
    lines.append(f"  implicit comparisons: {report['comparisons']} "
                 f"(Bonferroni alpha {report['bonferroni_alpha']:.4g}, "
                 f"z* {report['z_star']:.3f})")
    lines.append(f"  expected winner inflation: "
                 f"{report['expected_winner_inflation_sigma']:.3f} sigma"
                 + (f" = {report['expected_winner_inflation']:.6g}"
                    if report.get("expected_winner_inflation") is not None else ""))
    lines.append(f"  best-vs-runner-up bar: {report['paired_bar_sigma']:.3f} sigma"
                 + (f" = {report['paired_bar']:.6g}"
                    if report.get("paired_bar") is not None else ""))
    if report.get("advantage") is not None:
        lines.append(f"  measured advantage: {report['advantage']:.6g} "
                     f"({report['advantage_in_sigma']:.2f} sigma)")
    for f in report["findings"]:
        lines.append(f"  FINDING {f['kind']}: advantage {f['advantage']:.6g} "
                     f"< bar {f['bar']:.6g} — {f['detail']}")
    if not report["findings"]:
        lines.append("  no findings")
    return "\n".join(lines)
