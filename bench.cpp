// bench.cpp -- benchmarks for the simplex solver.
// Build:  g++ -std=c++17 -O2 bench.cpp -o bench      (and -O0 for the compiler-flag comparison)
// Run:    ./bench 25 50 100 200 400     (problem sizes N: an N x N LP)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "simplex.hpp"
using namespace lp;
typedef std::chrono::steady_clock Clock;

// Dense random LP:  max c.x, A x <= b, x >= 0, with A, b, c > 0 (always feasible and bounded).
static LP denseLP(int N, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    LP lp;
    lp.c.resize(N);
    for (int j = 0; j < N; j++) lp.c[j] = 1.0 + U(rng);
    for (int i = 0; i < N; i++) {
        std::vector<double> row(N);
        for (int j = 0; j < N; j++) row[j] = U(rng);
        lp.A.push_back(row);
        lp.b.push_back(1.0 + 9.0 * U(rng));
        lp.sense.push_back(LE);
    }
    return lp;
}

// Sparse random LP (about 5% nonzeros): same idea, but most tableau entries are exactly 0.
// Every column gets at least one nonzero so the LP stays bounded.
static LP sparseLP(int N, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    LP lp;
    lp.c.resize(N);
    for (int j = 0; j < N; j++) lp.c[j] = 1.0 + U(rng);
    lp.A.assign(N, std::vector<double>(N, 0.0));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (U(rng) < 0.05) lp.A[i][j] = 0.5 + U(rng);
    for (int j = 0; j < N; j++) lp.A[rng() % N][j] = 0.5 + U(rng);
    for (int i = 0; i < N; i++) { lp.b.push_back(1.0 + 9.0 * U(rng)); lp.sense.push_back(LE); }
    return lp;
}

// Klee-Minty cube (Chvatal's form): forces Dantzig's rule through 2^n - 1 pivots.
//   max sum 10^(n-j) x_j   s.t.  2 sum_{j<i} 10^(i-j) x_j + x_i <= 100^(i-1)
static LP kleeMinty(int n) {
    LP lp;
    lp.c.resize(n);
    for (int j = 0; j < n; j++) lp.c[j] = std::pow(10.0, n - 1 - j);
    for (int i = 0; i < n; i++) {
        std::vector<double> row(n, 0.0);
        for (int j = 0; j < i; j++) row[j] = 2.0 * std::pow(10.0, i - j);
        row[i] = 1.0;
        lp.A.push_back(row);
        lp.b.push_back(std::pow(100.0, i));
        lp.sense.push_back(LE);
    }
    return lp;
}

struct Stat { double ms = 0, pivots = 0; double zsum = 0; };

// Average over instances of (best time of `reps` runs, pivot count).
static Stat run(const std::vector<LP>& insts, const Options& opt, int reps) {
    Stat s;
    solve(insts[0], opt);  // untimed warm-up (page faults, cold caches) so timings are stable
    for (const LP& lp : insts) {
        double best = 1e18;
        Result r;
        for (int k = 0; k < reps; k++) {
            auto t0 = Clock::now();
            r = solve(lp, opt);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            best = std::min(best, ms);
        }
        if (r.status != OPTIMAL) std::printf("  warning: status %s\n", statusName(r.status));
        s.ms += best;
        s.pivots += (double)r.pivots;
        s.zsum += r.z;
    }
    s.ms /= insts.size();
    s.pivots /= insts.size();
    return s;
}

static Options opts(Rule r, bool skip) {
    Options o; o.rule = r; o.skipZero = skip;
    return o;
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; i++) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {25, 50, 100, 200, 400};
    const int NINST = 3;

    // ---- Experiment 1: pivot rule (Dantzig vs Bland) ----
    std::printf("### Experiment 1: pivot rule (skip-zero on); avg over %d random LPs\n", NINST);
    std::printf("%-8s %-7s | %12s %12s | %12s %12s | %s\n", "family", "N", "Dantzig piv", "Dantzig ms",
                "Bland piv", "Bland ms", "z agrees?");
    for (int fam = 0; fam < 2; fam++)
        for (int N : sizes) {
            std::vector<LP> insts;
            for (int k = 0; k < NINST; k++) insts.push_back(fam == 0 ? denseLP(N, 100 + k) : sparseLP(N, 100 + k));
            int reps = N <= 100 ? 20 : 3;  // small solves are tiny, so repeat them more
            Stat d = run(insts, opts(DANTZIG, true), reps);
            Stat b = run(insts, opts(BLAND, true), reps);
            std::printf("%-8s %-7d | %12.1f %12.2f | %12.1f %12.2f | %s\n", fam == 0 ? "dense" : "sparse", N,
                        d.pivots, d.ms, b.pivots, b.ms,
                        std::fabs(d.zsum - b.zsum) < 1e-6 * (1 + std::fabs(d.zsum)) ? "yes" : "NO");
        }

    // ---- Experiment 2: the zero-skipping optimization (Dantzig rule throughout) ----
    std::printf("\n### Experiment 2: skip-zero optimization (Dantzig rule); ms per solve\n");
    std::printf("%-8s %-7s | %12s | %12s | %s\n", "family", "N", "no-skip", "skip-zero", "speedup");
    for (int fam = 0; fam < 2; fam++)
        for (int N : sizes) {
            std::vector<LP> insts;
            for (int k = 0; k < NINST; k++) insts.push_back(fam == 0 ? denseLP(N, 100 + k) : sparseLP(N, 100 + k));
            int reps = N <= 100 ? 20 : 3;  // small solves are tiny, so repeat them more
            Stat a = run(insts, opts(DANTZIG, false), reps);
            Stat b = run(insts, opts(DANTZIG, true), reps);
            std::printf("%-8s %-7d | %12.2f | %12.2f | %5.2fx\n",
                        fam == 0 ? "dense" : "sparse", N, a.ms, b.ms, a.ms / b.ms);
        }

    // ---- Experiment 3: worst case (Klee-Minty cube) ----
    std::printf("\n### Experiment 3: Klee-Minty cube (worst case for Dantzig)\n");
    std::printf("%-3s | %10s %12s | %10s %12s | %s\n", "n", "2^n - 1", "Dantzig piv", "Bland piv", "z correct?", "");
    for (int n = 3; n <= 8; n++) {
        std::vector<LP> one = {kleeMinty(n)};
        Result d = solve(one[0], opts(DANTZIG, true));
        Result b = solve(one[0], opts(BLAND, true));
        double expect = std::pow(100.0, n - 1);
        bool ok = d.status == OPTIMAL && b.status == OPTIMAL &&
                  std::fabs(d.z - expect) < 1e-6 * expect && std::fabs(b.z - expect) < 1e-6 * expect;
        std::printf("%-3d | %10ld %12ld | %10ld %12s |\n", n, (1L << n) - 1, d.pivots, b.pivots, ok ? "yes" : "NO");
    }
    return 0;
}