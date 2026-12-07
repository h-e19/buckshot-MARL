"""Benchmark how many NFSP jobs this machine can run in parallel, then start the screen.

    python scripts/bench_parallel.py --sweep

For each k in --candidates it starts k identical short NFSP runs (periodic eval and
checkpoints off), waits for them, and records aggregate moves/s and peak working set.
It then picks the smallest k within --tolerance of the best throughput, writes that
number into the sweep file's ``parallel`` key, and (with --sweep) starts ``marl.sweep``.

Only ``runs/_bench/`` and the sweep file's ``parallel = ...`` line are written.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_STORE = os.path.join("runs", "_bench")
# One reservoir row: int8 obs (148) + bool mask (44) + int64 action (8).
RESERVOIR_ROW_BYTES = 200


def stamp():
    return time.strftime("%H:%M:%S")


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    _k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    _QUERY_LIMITED = 0x1000

    def total_ram():
        m = _MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        if not _k32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return int(m.ullTotalPhys)

    def working_set(pid):
        h = _k32.OpenProcess(_QUERY_LIMITED, False, pid)
        if not h:
            return None
        try:
            c = _PROCESS_MEMORY_COUNTERS()
            c.cb = ctypes.sizeof(c)
            if not _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                return None
            return int(c.WorkingSetSize)
        finally:
            _k32.CloseHandle(h)

    _TH32CS_SNAPPROCESS = 0x00000002

    class _PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    _k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.Process32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32)]
    _k32.Process32First.restype = wintypes.BOOL
    _k32.Process32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32)]
    _k32.Process32Next.restype = wintypes.BOOL

    def _parents():
        snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if not snap or snap == ctypes.c_void_p(-1).value:
            return {}
        try:
            entry = _PROCESSENTRY32()
            entry.dwSize = ctypes.sizeof(entry)
            out = {}
            if _k32.Process32First(snap, ctypes.byref(entry)):
                while True:
                    out[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                    if not _k32.Process32Next(snap, ctypes.byref(entry)):
                        break
            return out
        finally:
            _k32.CloseHandle(snap)

    def tree_working_set(root_pids):
        """Working set of each root plus all descendants.

        The venv's python.exe is a shim that re-execs the real interpreter as a child,
        so measuring only the PID returned by Popen would report a few MB.
        """
        parent = _parents()
        children = {}
        for pid, ppid in parent.items():
            children.setdefault(ppid, []).append(pid)
        totals = {}
        for root in root_pids:
            root = int(root)
            seen, stack, total = set(), [root], 0
            while stack:
                pid = stack.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                total += working_set(pid) or 0
                stack.extend(children.get(pid, ()))
            totals[root] = total
        return totals

else:  # the benchmark is meant for the Windows laptops; elsewhere it still times jobs
    def total_ram():
        return None

    def working_set(pid):
        return None

    def tree_working_set(root_pids):
        return {int(pid): 0 for pid in root_pids}


def parse_candidates(text):
    out = []
    for part in text.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return sorted(set(out))


def last_rate(log_path):
    """Return (moves, moves_per_s) from the last training log row, or (None, None)."""
    moves = rate = None
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "moves_per_s" in row:
                    moves = int(row["moves"])
                    rate = float(row["moves_per_s"])
    except OSError:
        pass
    return moves, rate


def launch(config, k, moves, eval_games):
    procs = []
    for i in range(k):
        name = f"bench-k{k}-{i}"
        out = os.path.join(BENCH_STORE, name)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out, exist_ok=True)
        log = open(os.path.join(out, "stdout.log"), "w", encoding="utf-8")
        sets = [
            f"run.name={name}",
            f"run.store={BENCH_STORE}",
            f"run.seed={100 + i}",
            f"run.total_moves={moves}",
            f"run.eval_every={10 ** 12}",       # only the eval at move 0 and the final one
            f"run.eval_games={eval_games}",
            f"run.checkpoint_every={10 ** 12}",
            "run.threads=1",
        ]
        cmd = [sys.executable, "-m", "marl.train", config, "--set", *sets]
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        procs.append((p, log, out))
    return procs


def run_candidate(config, k, moves, eval_games, ram):
    procs = launch(config, k, moves, eval_games)
    t0 = time.time()
    peak = {}
    aborted = False
    while True:
        live = [p for p, _, _ in procs if p.poll() is None]
        if not live:
            break
        totals = tree_working_set([p.pid for p in live])
        for pid, ws in totals.items():
            peak[pid] = max(peak.get(pid, 0), ws)
        if ram and sum(totals.values()) > 0.85 * ram:
            for p in live:
                p.kill()
            aborted = True
            break
        time.sleep(2)
    elapsed = time.time() - t0
    codes = [p.wait() for p, _, _ in procs]
    for _, log, _ in procs:
        log.close()

    rate_sum = 0.0
    for _, _, out in procs:
        _, rate = last_rate(os.path.join(out, "log.jsonl"))
        if rate:
            rate_sum += rate
    peak_ws = max(peak.values(), default=0)
    return {
        "k": k,
        "ok": all(c == 0 for c in codes) and not aborted,
        "aborted": aborted,
        "codes": codes,
        "seconds": round(elapsed, 1),
        "wall_rate": k * moves / max(elapsed, 1e-9),
        "sum_rate": rate_sum,
        "peak_mb": peak_ws / 1e6,
    }


def set_parallel(path, n):
    with open(path, "rb") as f:
        data = f.read()
    new, count = re.subn(rb"(?m)^parallel\s*=\s*\d+", f"parallel = {n}".encode(), data, count=1)
    if count != 1:
        raise SystemExit(f"could not find a `parallel = ...` line in {path}")
    with open(path, "wb") as f:
        f.write(new)


def choose(results, tolerance, max_parallel, reservoir_bytes, ram):
    ok = [r for r in results if r["ok"]]
    if not ok:
        raise SystemExit("no candidate finished cleanly; see runs/_bench/*/stdout.log")
    best = max(r["wall_rate"] for r in ok)
    eligible = [r for r in ok if r["wall_rate"] >= best * (1 - tolerance)]
    chosen = min(r["k"] for r in eligible)
    chosen = min(chosen, max_parallel)

    tested = sorted(r["k"] for r in ok)
    lower = [k for k in tested if k <= chosen]
    chosen = max(lower) if lower else tested[0]
    if ram:
        while chosen > tested[0]:
            peak = next(r for r in ok if r["k"] == chosen)["peak_mb"] * 1e6
            est = chosen * (peak + reservoir_bytes)
            if est <= 0.80 * ram:
                break
            lower = [k for k in tested if k < chosen]
            if not lower:
                break
            chosen = max(lower)
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/selfplay_nfsp.toml")
    ap.add_argument("--sweep-config", default="configs/nfsp_screen.toml")
    ap.add_argument("--candidates", default="1,2,4,6")
    ap.add_argument("--moves", type=int, default=200_000)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="pick the smallest k within this fraction of the best throughput")
    ap.add_argument("--max-parallel", type=int, default=6)
    ap.add_argument("--sweep", action="store_true", help="start marl.sweep after writing parallel")
    ap.add_argument("--no-write", action="store_true",
                    help="do not rewrite the sweep file (useful for smoke tests)")
    args = ap.parse_args(argv)

    os.chdir(ROOT)
    import tomllib
    with open(args.config, "rb") as f:
        base = tomllib.load(f)
    reservoir = int(base.get("nfsp", {}).get("reservoir", 1_000_000))
    reservoir_bytes = reservoir * RESERVOIR_ROW_BYTES
    ram = total_ram()

    shutil.rmtree(BENCH_STORE, ignore_errors=True)
    os.makedirs(BENCH_STORE, exist_ok=True)

    if ram:
        print(f"{stamp()} {ram / 1e9:.1f} GB RAM, reservoir {reservoir:,} rows "
              f"(~{reservoir_bytes / 1e9:.2f} GB/job when full)", flush=True)
    else:
        print(f"{stamp()} memory sampling unavailable; timing only", flush=True)

    results = []
    for k in parse_candidates(args.candidates):
        print(f"\n{stamp()} bench k={k}: {args.moves:,} moves each", flush=True)
        r = run_candidate(args.config, k, args.moves, args.eval_games, ram)
        results.append(r)
        if r["ok"]:
            print(f"{stamp()}   {r['wall_rate']:,.0f} moves/s total, "
                  f"peak {r['peak_mb']:.0f} MB/job", flush=True)
        else:
            why = "memory guard tripped" if r["aborted"] else f"exit codes {r['codes']}"
            print(f"{stamp()}   FAILED: {why}; see runs/_bench/bench-k{k}-*/stdout.log",
                  flush=True)

    chosen = choose(results, args.tolerance, args.max_parallel, reservoir_bytes, ram)
    best = max(r["wall_rate"] for r in results if r["ok"])
    print(f"\n{'k':>2}  {'total moves/s':>14}  {'vs best':>7}  {'peak MB/job':>11}  "
          f"{'est GB/job':>10}")
    for r in results:
        if not r["ok"]:
            print(f"{r['k']:>2}  {'failed':>14}")
            continue
        est = (r["peak_mb"] * 1e6 + reservoir_bytes) / 1e9
        print(f"{r['k']:>2}  {r['wall_rate']:>14,.0f}  {r['wall_rate'] / best:>6.2f}x  "
              f"{r['peak_mb']:>11.0f}  {est:>10.2f}")

    with open(os.path.join(BENCH_STORE, "bench.json"), "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "results": results}, f, indent=2)

    print(f"\nchosen parallel = {chosen} "
          f"(smallest k within {args.tolerance:.0%} of the best throughput)", flush=True)
    if not args.no_write:
        set_parallel(args.sweep_config, chosen)
        print(f"wrote parallel = {chosen} to {args.sweep_config}", flush=True)

    if args.sweep:
        print(f"\n{stamp()} starting sweep: {args.sweep_config}\n", flush=True)
        rc = subprocess.call([sys.executable, "-m", "marl.sweep", args.sweep_config], cwd=ROOT)
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
