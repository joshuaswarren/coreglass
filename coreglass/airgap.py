"""Air-gapped mode: one guard in front of Coreglass's outbound HTTP calls.

`COREGLASS_AIR_GAPPED=1` (or true/yes/on, case-insensitive — any other value
leaves it off) refuses every HTTP address that leaves the machine:
`airgap.guard(url)` raises `AirGapBlocked` before the request is made, so a
probe, audit or export fetch cannot move a byte. Loopback addresses
(127.0.0.0/8, ::1, and localhost names) are the machine talking to itself —
the dashboard's own /api/state check, a locally spawned engine — and stay
allowed.

A redirect is a request for its target, so the guarded fetches go through
`airgap.open`: an opener whose redirects obey the guard too, while mode-off
keeps the plain urlopen path exactly as before.

The guard sits in the Coreglass process, at the top of each fetch function:
`hf_forensics._get_json`, `range_health.http_fetch_range`,
`mtp_audit._Remote.get` and `export.live_state`. `servestep.py` runs on the
target as its own process; its live endpoint is a hosts.toml choice, not a
Coreglass call.
"""

from __future__ import annotations

import ipaddress
import os
import urllib.parse
import urllib.request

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
    host = host.rstrip(".")  # the fully qualified "localhost." is still localhost
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False  # a spelling that is not an IP literal fails closed
    mapped = getattr(address, "ipv4_mapped", None)  # ::ffff:127.0.0.1 is 127.0.0.1 on the wire
    return (mapped or address).is_loopback


def guard(url: str) -> None:
    """Refuse an outbound HTTP request in air-gapped mode; return when allowed."""
    if enabled() and not is_loopback(url):
        raise AirGapBlocked(
            f"outbound HTTP request refused in air-gapped mode ({ENV}=1): {url}")


class _RedirectGuard(urllib.request.HTTPRedirectHandler):
    """A redirect is a request for the new address: it obeys the guard too."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        guard(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_RedirectGuard())


def open(request, timeout=None):
    """One HTTP request whose every redirect obeys the guard.

    Air-gapped mode off keeps the plain urlopen path, so openers the process
    installs and test patches of urllib behave exactly as before."""
    if not enabled():
        return urllib.request.urlopen(request, timeout=timeout)
    return _OPENER.open(request, timeout=timeout)
