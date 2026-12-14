// simplex.hpp -- tableau simplex solver.
//
// Solves   maximize (or minimize)  c.x
//          subject to  A x  (<=, >=, or =)  b,   x >= 0
//
// Two-phase method (so >=, = and negative b work) with a choice of pivot rule:
// Dantzig (most negative entry) or Bland (lowest index, never cycles).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace lp {

typedef std::vector<std::vector<double>> Matrix;

enum Sense { LE, GE, EQ };
enum Rule { DANTZIG, BLAND };
enum Status { OPTIMAL, INFEASIBLE, UNBOUNDED, ITER_LIMIT };

struct LP {
    bool maximize = true;
    std::vector<double> c;     // objective coefficients, length n
    Matrix A;                  // m rows, n columns
    std::vector<double> b;     // length m
    std::vector<Sense> sense;  // length m: LE, GE or EQ
};

struct Options {
    Rule rule = DANTZIG;
    bool skipZero = true;      // skip rows with a 0 in the pivot column (the one optimization)
    long maxPivots = 1000000;  // safety net: reports ITER_LIMIT if Dantzig cycles
};

struct Result {
    Status status = OPTIMAL;
    std::vector<double> x;     // solution (only meaningful when status == OPTIMAL)
    double z = 0;              // objective value c.x
    long pivots = 0;           // total pivots over both phases
};

inline const char* statusName(Status s) {
    switch (s) {
        case OPTIMAL: return "optimal";
        case INFEASIBLE: return "infeasible";
        case UNBOUNDED: return "unbounded";
        default: return "iter_limit";
    }
}

const double EPS = 1e-9;  // tolerance for "negative / positive / zero" with floating point

// Pivot on (r, c): scale row r so T[r][c] = 1, then zero out column c in every other row.
inline void pivot(Matrix& T, std::vector<int>& basis, int r, int c, bool skipZero) {
    const int R = (int)T.size(), C = (int)T[0].size();
    const double p = T[r][c];
    for (int j = 0; j < C; j++) T[r][j] /= p;
    for (int i = 0; i < R; i++) {
        if (i == r) continue;
        const double f = T[i][c];
        if (skipZero && f == 0.0) continue;  // nothing to eliminate in this row
        for (int j = 0; j < C; j++) T[i][j] -= f * T[r][j];
    }
    basis[r] = c;
}

// The simplex loop. The last row of T is the objective row, the last column is the RHS.
// Only columns [0, nCols) may enter the basis.
inline Status runSimplex(Matrix& T, std::vector<int>& basis, int nCols,
                         const Options& opt, long& pivots) {
    const int m = (int)T.size() - 1, rhs = (int)T[0].size() - 1;
    while (pivots < opt.maxPivots) {
        // 1. Entering column.
        int col = -1;
        if (opt.rule == BLAND) {
            for (int j = 0; j < nCols; j++)
                if (T[m][j] < -EPS) { col = j; break; }            // lowest index wins
        } else {
            double most = -EPS;
            for (int j = 0; j < nCols; j++)
                if (T[m][j] < most) { most = T[m][j]; col = j; }   // most negative wins
        }
        if (col == -1) return OPTIMAL;  // no negatives: done

        // 2. Ratio test (Bland breaks ties by lowest basic-variable index).
        int row = -1;
        double best = 0;
        for (int i = 0; i < m; i++) {
            if (T[i][col] <= EPS) continue;
            const double ratio = T[i][rhs] / T[i][col];
            if (row == -1 || ratio < best - EPS ||
                (opt.rule == BLAND && ratio <= best + EPS && basis[i] < basis[row])) {
                best = (row == -1) ? ratio : std::min(best, ratio);
                row = i;
            }
        }
        if (row == -1) return UNBOUNDED;  // nothing stops the variable from growing

        // 3. Pivot.
        pivot(T, basis, row, col, opt.skipZero);
        pivots++;
    }
    return ITER_LIMIT;
}

inline Result solve(const LP& lp, const Options& opt = Options()) {
    Result res;
    const int n = (int)lp.c.size(), m = (int)lp.A.size();

    // Make every RHS >= 0 (multiply a row by -1 and flip its sense if b < 0), then count
    // extra columns: LE -> slack, GE -> surplus + artificial, EQ -> artificial.
    std::vector<Sense> sense = lp.sense;
    std::vector<double> sgn(m, 1.0);
    int nSlack = 0, nArt = 0;
    for (int i = 0; i < m; i++) {
        if (lp.b[i] < 0) {
            sgn[i] = -1.0;
            if (sense[i] == LE) sense[i] = GE;
            else if (sense[i] == GE) sense[i] = LE;
        }
        if (sense[i] == LE) nSlack++;
        else if (sense[i] == GE) { nSlack++; nArt++; }
        else nArt++;
    }
    const int nReal = n + nSlack;  // original + slack/surplus columns
    const int N = nReal + nArt;    // plus artificial columns; the RHS is column N

    // Build the tableau and the starting basis.
    Matrix T(m + 1, std::vector<double>(N + 1, 0.0));
    std::vector<int> basis(m);
    int sc = n, ac = nReal;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) T[i][j] = sgn[i] * lp.A[i][j];
        T[i][N] = sgn[i] * lp.b[i];
        if (sense[i] == LE) { T[i][sc] = 1; basis[i] = sc++; }
        else if (sense[i] == GE) { T[i][sc++] = -1; T[i][ac] = 1; basis[i] = ac++; }
        else { T[i][ac] = 1; basis[i] = ac++; }
    }

    // ---- Phase 1: minimize the sum of the artificials to find a feasible start ----
    if (nArt > 0) {
        for (int j = nReal; j < N; j++) T[m][j] = 1.0;
        for (int i = 0; i < m; i++)
            if (basis[i] >= nReal)  // clear basic artificial columns from the objective row
                for (int j = 0; j <= N; j++) T[m][j] -= T[i][j];
        Status s = runSimplex(T, basis, N, opt, res.pivots);
        if (s == ITER_LIMIT) { res.status = s; return res; }
        if (T[m][N] < -1e-7) { res.status = INFEASIBLE; return res; }  // artificials can't reach 0

        // Move any leftover zero-valued artificial out of the basis. If its row has no
        // usable real column, the row is redundant and the artificial just stays at 0.
        for (int i = 0; i < m; i++) {
            if (basis[i] < nReal) continue;
            int bj = -1;
            double bv = 1e-7;
            for (int j = 0; j < nReal; j++)
                if (std::fabs(T[i][j]) > bv) { bv = std::fabs(T[i][j]); bj = j; }
            if (bj != -1) pivot(T, basis, i, bj, opt.skipZero);
        }
    }

    // ---- Phase 2: the real objective (always solved as a maximization) ----
    for (int j = 0; j <= N; j++) T[m][j] = 0.0;
    for (int j = 0; j < n; j++) T[m][j] = lp.maximize ? -lp.c[j] : lp.c[j];
    for (int i = 0; i < m; i++) {  // clear basic columns from the objective row
        const double f = T[m][basis[i]];
        if (f == 0.0) continue;
        for (int j = 0; j <= N; j++) T[m][j] -= f * T[i][j];
    }
    res.status = runSimplex(T, basis, nReal, opt, res.pivots);  // artificials never re-enter
    if (res.status != OPTIMAL) return res;

    // Read the answer: basic variables = RHS, nonbasic = 0.
    res.x.assign(n, 0.0);
    for (int i = 0; i < m; i++)
        if (basis[i] < n) res.x[basis[i]] = T[i][N];
    for (int j = 0; j < n; j++) res.z += lp.c[j] * res.x[j];
    return res;
}

}  // namespace lp