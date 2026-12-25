"""Static PTX preflight. These ordering checks are not a proof of race freedom."""

import re

from . import guards, xray

_ENTRY = re.compile(r"\.entry\s+([\w$]+)[^;{}]*\{")
_INSTRUCTION = re.compile(
    r"(?:^|(?<=;))[ \t{}]*(?:([\w$]+):\s*)?(@!?%?[\w$]+\s+)?([a-zA-Z][\w.:]*)\b([^;]*);", re.M)
_REGISTER = re.compile(r"%[\w$]+")


def _entries(text):
    # Operand vectors and nested lexical scopes also use braces.
    pos, line = 0, 1
    for match in _ENTRY.finditer(text):
        if match.start() < pos:
            raise ValueError("nested PTX entries")
        start, depth = match.end(), 1
        line += text.count("\n", pos, start)
        for brace in re.compile(r"[{}]").finditer(text, start):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                pos = brace.end()
                yield match[1], line, text[start:brace.start()]
                line += text.count("\n", start, pos)
                break
        else:
            raise ValueError(f"unclosed PTX entry {match[1]}")


def _scan(body, line, name, path, findings):
    def hit(at, rule, detail):
        findings.append({"file": path, "line": at, "rule": rule, "detail": f"{name}: {detail}"})

    store = proxy_store = None
    fenced = False
    issued, groups = set(), []
    pending = None
    branches = {}
    barriers, pos = 0, None
    for match in _INSTRUCTION.finditer(body):
        line += body.count("\n", pos or 0, match.start())
        pos = match.start()
        label, predicate, op, args = match.groups()
        if label in branches:
            previous, at, conditional = branches.pop(label)
            if previous != barriers:
                rule = "conditional-bar-sync" if conditional else "skipped-bar-sync"
                hit(at, rule, f"branch to {label} bypasses a CTA barrier on the taken path")
        if op.partition(".")[0] == "bra":
            # .uni guarantees warp uniformity, not agreement across the CTA.
            branches.setdefault(args.strip(), (barriers, line, bool(predicate)))
        if op.startswith(("bar.sync", "barrier.sync")):
            barriers += 1
            if predicate:
                hit(line, "conditional-bar-sync", "a predicated CTA barrier can deadlock divergent threads")
            else:
                store = None
        if op.startswith("stmatrix.") or (op.startswith("st.") and ".shared" in op):
            store = proxy_store = line
        if store and (op.startswith("ldmatrix.") or (op.startswith("ld.") and ".shared" in op)):
            hit(line, "smem-missing-barrier", f"shared read after store on line {store} without a CTA barrier")
        if op.startswith(("ld.", "st.")) and ".local" in op:
            hit(line, "ptx-local-mem-risk", f"{op} accesses local memory; this alone does not prove a spill")
        if op.startswith("fence.proxy.async"):
            proxy_store = None
        if predicate and op.startswith("wgmma."):
            hit(line, "conditional-wgmma", f"all warps in the group must execute {op}")
        if op.startswith("wgmma.fence"):
            fenced = True
        elif op.startswith("wgmma.mma_async"):
            if not fenced:
                hit(line, "wgmma-fence-missing", "issue wgmma.fence before the first wgmma.mma_async")
            if proxy_store:
                hit(line, "no-async-proxy-fence", f"shared store on line {proxy_store} needs fence.proxy.async")
            pending = line
            issued.update(_REGISTER.findall(args.partition("}")[0]))
        elif op.startswith("wgmma.commit_group"):
            if pending is not None:
                groups.append((pending, issued))
                pending, issued = None, set()
        elif op.startswith("wgmma.wait_group"):
            count = args.strip()
            if not re.fullmatch("[0-7]", count):
                raise ValueError(f"{name}:{line}: expected a wait_group count from 0 to 7")
            # A wait of N permits the newest N committed groups to remain in flight.
            del groups[:max(0, len(groups) - int(count))]
        elif pending is not None or groups:
            registers = set(_REGISTER.findall(args))
            if issued & registers or any(regs & registers for _, regs in groups):
                hit(line, "wgmma-wait-missing", f"{op} accesses an accumulator before commit and wait")
    if pos is None:
        raise ValueError(f"{name}: no PTX instructions")
    if pending is not None:
        hit(pending, "wgmma-commit-missing", "wgmma.mma_async needs commit_group before wait_group")
    if groups:
        hit(groups[0][0], "wgmma-wait-missing", "committed groups still in flight; drain with wgmma.wait_group 0")


def _audit_log(log, path, entries, findings):
    matched = set()
    for (name, arch), stats in xray.cuda_resources(log).items():
        if name not in entries or not (stats.keys() & {"registers", "spill_stores", "spill_loads", "lmem"}):
            continue
        matched.add(name)
        spills = stats.get("spill_stores", 0) + stats.get("spill_loads", 0)
        if spills:
            rule, detail = "register-spill-evidence", f"ptxas reports {spills} B of spill stores and loads"
        elif stats.get("lmem"):
            rule, detail = "lmem-bytes-evidence", f"{stats['lmem']} B of local memory; not necessarily spills"
        elif stats.get("registers", 0) >= 128:
            rule, detail = "register-occupancy-risk", f"{stats['registers']} registers may limit occupancy"
        else:
            continue
        label = f"{name} [{arch}]" if arch else name
        findings.append({"file": path, "line": stats["line"], "rule": rule, "detail": f"{label}: {detail}"})
    if entries - matched:
        raise ValueError(f"{path}: no ptxas resource data for {', '.join(sorted(entries - matched))}")


def verify(source, path, *, ptxas_log=None, log_path="<ptxas>"):
    """Return the same receipt as guard ptx, with entry-local checks and optional compiler evidence."""
    text = "\n".join(guards._strip_comments(source.splitlines()))
    findings, names = [], set()
    for name, line, body in _entries(text):
        names.add(name)
        for finding in guards.ptx_static_guard(body, path):
            finding["line"] += line - 1
            findings.append(finding)
        _scan(body, line, name, path, findings)
    if not names:
        raise ValueError("expected a PTX .entry with a kernel body")
    if ptxas_log is not None:
        _audit_log(ptxas_log, log_path, names, findings)
    return {"schema": "coreglass/ptx-gate-report/v1", "files": [path], "ok": not findings,
            "findings": findings, "meta": {"entries_scanned": len(names),
                                          "ptxas_log": log_path if ptxas_log is not None else None}}
