"""Air-gapped mode: one guard in front of Coreglass's outbound HTTP calls.

`COREGLASS_AIR_GAPPED=1` (or true/yes/on, case-insensitive) refuses every HTTP
address that leaves the machine: `airgap.guard(url)` raises `AirGapBlocked`
before the request is made, so a probe, audit or export fetch cannot move a
byte. Loopback addresses (127.0.0.0/8, ::1, and localhost names) are the
machine talking to itself — the dashboard's own /api/state check, a locally
spawned engine — and stay allowed.

The guard sits in the Coreglass process, at the top of each fetch function:
`hf_forensics._get_json`, `range_health.http_fetch_range`, `mtp_audit._Remote.get`
and `export.live_state`. `servestep.py` runs on the target as its own process;
its live endpoint is a hosts.toml choice, not a Coreglass call.
"""

from __future__ import annotations

import ipaddress
import os
import urllib.parse

ENV = "COREGLASS_AIR_GAPPED"


class AirGapBlocked(RuntimeError):
    """Raised instead of performing an outbound HTTP request in air-gapped mode."""


def enabled() -> bool:
    """Air-gapped mode is on when $COREGLASS_AIR_GAPPED says so."""
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


def is_loopback(url: str) -> bool:
    """True when the URL's host is this machine: a loopback IP or a localhost name."""
    host = urllib.parse.urlsplit(url).hostname  # lowercase, without the brackets of [::1]
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def guard(url: str) -> None:
    """Refuse an outbound HTTP request in air-gapped mode; return when allowed."""
    if enabled() and not is_loopback(url):
        raise AirGapBlocked(
            f"outbound HTTP request refused in air-gapped mode ({ENV}=1): {url}")
