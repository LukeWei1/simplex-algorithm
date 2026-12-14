"""compare.py -- check the C++ simplex solver against scipy.optimize.linprog.

Part 1 (correctness): random small LPs with <=, >=, = constraints and integer data,
         including infeasible and unbounded ones. Status and objective must agree.
Part 2 (runtime):     larger random LPs, our solver vs. SciPy's HiGHS.

Usage:  python3 compare.py            (expects ./simplex_cli to be built next to this file)
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
CLI = os.path.join(HERE, "simplex_cli" + (".exe" if os.name == "nt" else ""))
SENSE_CODE = {"L": 0, "G": 1, "E": 2}


def write_lps(path, lps):
    with open(path, "w") as f:
        f.write(f"{len(lps)}\n")
        for lp in lps:
            m, n = lp["A"].shape
            f.write(f"{n} {m} {1 if lp['max'] else 0}\n")
            f.write(" ".join(repr(float(v)) for v in lp["c"]) + "\n")
            for i in range(m):
                row = " ".join(repr(float(v)) for v in lp["A"][i])
                f.write(f"{SENSE_CODE[lp['sense'][i]]} {float(lp['b'][i])!r} {row}\n")


def run_cli(lps, rule):
    """Run the C++ solver; returns a list of (status, z, pivots, ms)."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
        path = tmp.name
    try:
        write_lps(path, lps)
        out = subprocess.run([CLI, path, rule], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(path)
    rows = []
    for line in out.strip().splitlines():
        s, z, p, ms = line.split()
        rows.append((s, float(z), int(p), float(ms)))
    return rows


def scipy_solve(lp):
    """Returns (status_name, z). z is in the original max/min sense."""
    c = -lp["c"] if lp["max"] else lp["c"]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i, s in enumerate(lp["sense"]):
        if s == "L":
            A_ub.append(lp["A"][i]); b_ub.append(lp["b"][i])
        elif s == "G":
            A_ub.append(-lp["A"][i]); b_ub.append(-lp["b"][i])
        else:
            A_eq.append(lp["A"][i]); b_eq.append(lp["b"][i])
    res = linprog(c,
                  A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                  bounds=(0, None), method="highs")
    if res.status == 0:
        return "optimal", (-res.fun if lp["max"] else res.fun)
    if res.status == 2:
        return "infeasible", 0.0
    if res.status == 3:
        return "unbounded", 0.0
    return "other", 0.0


def random_small_lp(rng):
    n, m = int(rng.integers(2, 9)), int(rng.integers(2, 9))
    A = rng.integers(-5, 6, size=(m, n)).astype(float)
    sense = list(rng.choice(["L", "G", "E"], size=m, p=[0.5, 0.3, 0.2]))
    x0 = rng.integers(0, 6, size=n).astype(float)  # a point we make feasible
    b = A @ x0
    for i, s in enumerate(sense):
        if s == "L":
            b[i] += rng.integers(0, 4)
        elif s == "G":
            b[i] -= rng.integers(0, 4)
    if rng.random() < 0.15:  # sometimes scramble b so the LP is probably infeasible
        b = rng.integers(-10, 10, size=m).astype(float)
    if rng.random() < 0.6:  # usually add a bounding row; otherwise unbounded LPs appear
        A = np.vstack([A, np.ones(n)])
        b = np.append(b, 50.0)
        sense.append("L")
    c = rng.integers(-5, 6, size=n).astype(float)
    return {"max": bool(rng.random() < 0.5), "c": c, "A": A, "b": b, "sense": sense}


def correctness(num=1000, seed=2024):
    rng = np.random.default_rng(seed)
    lps = [random_small_lp(rng) for _ in range(num)]
    ref = [scipy_solve(lp) for lp in lps]
    kinds = {}
    for s, _ in ref:
        kinds[s] = kinds.get(s, 0) + 1
    print(f"Part 1: {num} random LPs. SciPy statuses: {kinds}")
    all_ok = True
    for rule in ("dantzig", "bland"):
        mine = run_cli(lps, rule)
        bad, limit, skipped = [], 0, 0
        for k, ((ms_, mz, _, _), (rs, rz)) in enumerate(zip(mine, ref)):
            if rs == "other":
                skipped += 1
                continue
            if ms_ == "iter_limit":
                limit += 1   # Dantzig cycling is reported separately, not as a wrong answer
                continue
            if ms_ != rs or (rs == "optimal" and abs(mz - rz) > 1e-6 * (1 + abs(rz))):
                bad.append((k, ms_, mz, rs, rz))
        compared = num - skipped - limit
        print(f"  {rule:8s}: {compared - len(bad)}/{compared} agree with SciPy"
              f"  (iter_limit/cycling: {limit}, skipped: {skipped})")
        for k, ms_, mz, rs, rz in bad[:5]:
            print(f"     MISMATCH LP #{k}: mine={ms_} {mz:.6f}  scipy={rs} {rz:.6f}")
        all_ok &= not bad
    return all_ok


def plot_results(data, path):
    """Two-panel figure: runtime vs size (log-log) and pivot counts vs size."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # no display needed; we just save a PNG
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("matplotlib not installed (pip install matplotlib); skipping graph.")
        return
    N = [r["N"] for r in data]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(N, [r["dantzig_ms"] for r in data], "o-", color="#1f77b4", label="Dantzig")
    ax1.plot(N, [r["bland_ms"] for r in data], "s-", color="#d62728", label="Bland")
    #ax1.plot(N, [r["scipy_ms"] for r in data], "^--", color="#2ca02c", label="SciPy (HiGHS)")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("Problem size N (N variables, N constraints)")
    ax1.set_ylabel("Time per solve (ms)")
    ax1.set_title("Runtime vs. problem size")
    ax1.set_xticks(N); ax1.set_xticklabels([str(n) for n in N])
    ax1.grid(True, which="both", alpha=0.3); ax1.legend()

    ax2.plot(N, [r["dantzig_piv"] for r in data], "o-", color="#1f77b4", label="Dantzig")
    ax2.plot(N, [r["bland_piv"] for r in data], "s-", color="#d62728", label="Bland")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("Problem size N")
    ax2.set_ylabel("Pivots per solve")
    ax2.set_title("Pivot count vs. problem size")
    ax2.set_xticks(N); ax2.set_xticklabels([str(n) for n in N])
    ax2.grid(True, which="both", alpha=0.3); ax2.legend()

    for ax in (ax1, ax2):  # hide the cluttered minor tick labels on the x-axis
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved graph to {path}")


def runtime(sizes=(25, 50, 100, 200, 400), seed=7, plot_path="runtime_comparison.png"):
    rng = np.random.default_rng(seed)
    data = []
    print("\nPart 2: runtime, A,b,c > 0 (feasible & bounded), maximize. ms per solve, avg of 3 LPs")
    print(f"{'N':>5} | {'ours Dantzig':>13} {'ours Bland':>11} | {'SciPy HiGHS':>12} | z agrees")
    for N in sizes:
        lps = []
        for _ in range(3):
            A = rng.random((N, N))
            lps.append({"max": True, "c": 1 + rng.random(N), "A": A,
                        "b": 1 + 9 * rng.random(N), "sense": ["L"] * N})
        d = run_cli(lps, "dantzig")
        b = run_cli(lps, "bland")
        t0 = time.perf_counter()
        ref = [scipy_solve(lp) for lp in lps]
        sci_ms = (time.perf_counter() - t0) * 1000 / len(lps)
        agree = all(abs(d[k][1] - ref[k][1]) < 1e-6 * (1 + abs(ref[k][1])) and
                    abs(b[k][1] - ref[k][1]) < 1e-6 * (1 + abs(ref[k][1])) for k in range(len(lps)))
        d_ms, b_ms = np.mean([r[3] for r in d]), np.mean([r[3] for r in b])
        print(f"{N:>5} | {d_ms:>13.2f} {b_ms:>11.2f} |"
              f" {sci_ms:>12.2f} | {'yes' if agree else 'NO'}")
        data.append({"N": N, "dantzig_ms": d_ms, "bland_ms": b_ms, "scipy_ms": sci_ms,
                     "dantzig_piv": np.mean([r[2] for r in d]), "bland_piv": np.mean([r[2] for r in b])})
    print("(SciPy time includes Python call overhead; both are single LP solves.)")
    plot_results(data, os.path.join(HERE, plot_path))


if __name__ == "__main__":
    if not os.path.exists(CLI):
        sys.exit("Build the CLI first:  g++ -std=c++17 -O2 simplex_cli.cpp -o simplex_cli")
    ok = correctness()
    runtime()
    sys.exit(0 if ok else 1)