# The Simplex Method, from Scratch in C++

**Author:** Luke Wei &nbsp;|&nbsp; **DSA: Final Project**

## Summary

I implemented the **simplex method** for linear programming (LP) from scratch in C++ and then tested, applied, and benchmarked it.
An LP asks you to maximize or minimize a linear objective subject to linear constraints, for example *maximize 3x + 2y subject to x + y ≤ 4 and 2x + y ≤ 6*.

What I built:

- **A solver** (`simplex.hpp`, about 180 lines) using the tableau method. It handles `≤`, `≥` and `=` constraints, minimization, and negative right-hand sides through **two-phase simplex**. It reports one of four outcomes: optimal, infeasible, unbounded, or iteration limit. It supports two pivot rules: **Dantzig** (steepest entering variable, fast) and **Bland** (lowest index, provably never cycles).
- **Tests** (`tests.cpp`) covering hand-solved examples, edge cases, and Beale's classic example on which Dantzig's rule cycles forever.
- **Two applications**: max flow and shortest path written as LPs, checked against Edmonds-Karp and Dijkstra on random graphs.
- **Benchmarks** (`bench.cpp`) comparing the two pivot rules, a zero-skipping optimization, and the Klee-Minty cube, the worst case for Dantzig's rule.
- **A comparison against SciPy** (`compare.py`) on random LPs for correctness and speed, which also produces a graph.

## Where everything lives

| File | What it is |
|---|---|
| `simplex.hpp` | The solver. Everything else includes this. |
| `example.cpp` | **Start here.** A tiny program that solves four LPs and prints the results. |
| `tests.cpp` | Correctness tests plus the max flow and shortest path applications. |
| `bench.cpp` | Benchmarks: pivot rules, the skip-zero optimization, Klee-Minty. |
| `simplex_cli.cpp` | Small command-line wrapper used by `compare.py`. |
| `compare.py` | Checks the solver against `scipy.optimize.linprog`, times it, and saves `runtime_comparison.png`. |
| `runtime_comparison.png` | The graph `compare.py` produces (runtime and pivot count vs. problem size). |

## How to run it

You need a C++17 compiler (`g++`). Only `compare.py` needs Python with `numpy`, `scipy`, and `matplotlib`.

```bash
g++ -std=c++17 -O2 example.cpp -o example && ./example        # try the solver
g++ -std=c++17 -O2 tests.cpp -o tests && ./tests              # all tests; last line should say ALL PASS
g++ -std=c++17 -O2 bench.cpp -o bench && ./bench 25 50 100 200 400   # benchmarks (about half a minute)
g++ -std=c++17 -O2 simplex_cli.cpp -o simplex_cli && python3 compare.py   # vs. SciPy, plus the graph
```

## Simplex algorithm explanation

**The idea.** The set of points satisfying the constraints is a convex shape. If an optimum exists, it is at a corner of that shape, and a corner with no better neighboring corner is the global best. Simplex starts at a corner and keeps walking to a better neighbor, so it never has to check every corner.

**The algebra.** Add a *slack* variable to each `≤` constraint to make it an equation (`x + y + s1 = 4`). A corner then corresponds to choosing one *basic* variable per row (allowed to be nonzero) and setting the rest to 0. Moving to a neighboring corner swaps one variable into the basis and one out. That swap is a **pivot**.

**Worked example.** Maximize `3x + 2y` subject to `x + y ≤ 4` and `2x + y ≤ 6`. The bottom row holds `−c`, and the last column is the right-hand side (RHS):

```
        x    y    s1   s2  | RHS
s1      1    1    1    0   |  4
s2      2    1    0    1   |  6
z      -3   -2    0    0   |  0
```

1. **Pick the entering variable:** a negative entry in the bottom row. `x` has −3, the most negative.
2. **Ratio test:** divide each RHS by its entry in that column, over positive entries only: 4/1 = 4 and 6/2 = **3**. The smallest wins, so row `s2` leaves. (You hit that constraint first as `x` grows. If no entry is positive, the problem is unbounded.)
3. **Pivot:** divide the pivot row by the pivot element (2), then subtract multiples of it from the other rows so column `x` becomes `[0, 1, 0]`.

```
        x    y    s1   s2  | RHS
s1      0   .5    1  -.5   |  1
x       1   .5    0   .5   |  3
z       0  -.5    0  1.5   |  9
```

This is the corner (3, 0) with z = 9. The bottom row still has a negative, `−0.5` under `y`. The ratio test gives 1/0.5 = **2** versus 3/0.5 = 6, so `s1` leaves:

```
        x    y    s1   s2  | RHS
y       0    1    2   -1   |  2
x       1    0   -1    1   |  2
z       0    0    1    1   | 10
```

No negatives remain, so this is optimal. Basic variables equal their RHS and the rest are 0, so **x = 2, y = 2, z = 10**. The path was (0,0) → (3,0) → (2,2).

**When the origin isn't a valid start** (`≥` or `=` constraints, or negative limits), the solver uses **two-phase simplex**. Each such row gets an *artificial* variable so there is a starting basis. Phase 1 minimizes the sum of the artificials. If it can reach 0, the final basis is a real corner to start from. If not, the constraints contradict each other and the problem is **infeasible**. Phase 2 then optimizes the real objective.

## Things to try

1. Run `./example`, then edit the numbers in `main` and predict the answer first by drawing the region.
2. In `tests.cpp`, find Beale's example. Run `./tests` and see Dantzig hit the 1,000-pivot cap while Bland finishes in 6 pivots. Why does a fixed index ordering prevent cycling?
3. Run `./bench` and look at the Klee-Minty table: Dantzig's pivot count doubles (plus one) every time `n` goes up by 1.
4. Turn a different graph problem into an LP, using `maxFlowLP` in `tests.cpp` as a template.

## Results

Numbers marked ✱ are deterministic; I got the same results every run. Timings depend on your machine, so run `bench` and `compare.py` to see yours.

- **Correctness ✱:** 1,271 checks pass in `tests.cpp` (both pivot rules). On 1,000 random small LPs with mixed constraint types (785 optimal, 86 infeasible, 129 unbounded according to SciPy), the solver matches `scipy.optimize.linprog` on both status and objective value.
- **Applications ✱:** the LP formulations match Edmonds-Karp on 300 of 300 random max flow instances and Dijkstra on 300 of 300 shortest path instances. For graphs where the target is unreachable, the LP is correctly infeasible. Every optimal max flow solution came out as whole numbers, even though simplex does not enforce that.
- **Cycling ✱:** on Beale's LP, Dantzig's rule never finishes (stopped at the pivot cap) and Bland's rule solves it in 6 pivots (z = 0.05).
- **Worst case ✱:** on the Klee-Minty cube, Dantzig takes exactly 2ⁿ − 1 pivots (7, 15, 31, 63, 127, 255 for n = 3 to 8), which is exponential growth.
- **Typical case:** on random dense LPs (N = 400), Dantzig needs roughly 75 to 85 pivots versus roughly 900 for Bland ✱, so Dantzig is much faster in practice.
- **Optimizations:** the skip-zero optimization (skip eliminating rows with a 0 in the pivot column) helps on small sparse problems and does almost nothing on dense ones, because pivoting fills in the zeros. Compiling with `-O2` instead of `-O0` made a bigger difference than any code change. *(Fill in your own speedup numbers from `./bench` and from building it with `-O0`.)*
- **Versus SciPy:** see `runtime_comparison.png`. SciPy uses HiGHS, a sparse, presolving, revised dual simplex implementation, so it pulls ahead as problems grow. My dense tableau can win on small easy problems, partly because SciPy's time includes Python call overhead.

## Limitations

- The benchmark problems are random dense and sparse LPs, which are an easy family. The results don't say how the solver behaves on every kind of LP.
- The tableau is stored densely, including all the zeros, so it will not scale like a sparse solver.
- Timings are single measurements and are noisy at small sizes.
- There is no input validation (for example, mismatched array sizes).
