// simplex_cli.cpp -- reads a file of LPs, solves each, prints one result line per LP.
// Used by compare.py to check this solver against scipy.optimize.linprog.
// Build:  g++ -std=c++17 -O2 simplex_cli.cpp -o simplex_cli
// Run:    ./simplex_cli lps.txt [dantzig|bland]
//
// Input format:   T                      (number of LPs)
//   then per LP:  n m maximize           (maximize = 1 or 0)
//                 c_1 ... c_n
//                 m lines:  sense b a_1 ... a_n      (sense: 0 = <=, 1 = >=, 2 = =)
// Output line per LP:  status z pivots milliseconds
#include <chrono>
#include <cstdio>
#include <string>

#include "simplex.hpp"
using namespace lp;

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: simplex_cli <file> [dantzig|bland]\n"); return 1; }
    Options opt;
    if (argc >= 3 && std::string(argv[2]) == "bland") opt.rule = BLAND;
    FILE* f = std::fopen(argv[1], "r");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    int T;
    if (std::fscanf(f, "%d", &T) != 1) return 2;
    for (int t = 0; t < T; t++) {
        int n, m, mx;
        if (std::fscanf(f, "%d %d %d", &n, &m, &mx) != 3) return 2;
        LP lp;
        lp.maximize = mx != 0;
        lp.c.resize(n);
        for (int j = 0; j < n; j++)
            if (std::fscanf(f, "%lf", &lp.c[j]) != 1) return 2;
        for (int i = 0; i < m; i++) {
            int s;
            double b;
            if (std::fscanf(f, "%d %lf", &s, &b) != 2) return 2;
            std::vector<double> row(n);
            for (int j = 0; j < n; j++)
                if (std::fscanf(f, "%lf", &row[j]) != 1) return 2;
            lp.A.push_back(row);
            lp.b.push_back(b);
            lp.sense.push_back(s == 0 ? LE : (s == 1 ? GE : EQ));
        }
        auto t0 = std::chrono::steady_clock::now();
        Result r = solve(lp, opt);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s %.12g %ld %.4f\n", statusName(r.status), r.status == OPTIMAL ? r.z : 0.0, r.pivots, ms);
    }
    std::fclose(f);
    return 0;
}
