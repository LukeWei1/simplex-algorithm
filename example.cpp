// example.cpp -- the smallest possible use of simplex.hpp. Edit the numbers and rerun!
// Build:  g++ -std=c++17 -O2 example.cpp -o example
// Run:    ./example
#include <cstdio>

#include "simplex.hpp"
using namespace lp;

static void show(const char* name, const LP& p) {
    for (Rule rule : {DANTZIG, BLAND}) {
        Options opt;
        opt.rule = rule;
        Result r = solve(p, opt);
        std::printf("%-26s %-7s -> %s", name, rule == DANTZIG ? "Dantzig" : "Bland", statusName(r.status));
        if (r.status == OPTIMAL) std::printf("  x=%.2f y=%.2f  z=%.2f", r.x[0], r.x[1], r.z);
        std::printf("  (%ld pivots)\n", r.pivots);
    }
}

int main() {
    // LP fields, in order: maximize?, c (objective), A (constraint rows), b (limits), sense per row.

    // The worked example from the guide:  max 3x + 2y,  x + y <= 4,  2x + y <= 6   ->  (2, 2), z = 10
    show("max 3x+2y, <= constraints", {true, {3, 2}, {{1, 1}, {2, 1}}, {4, 6}, {LE, LE}});

    // A minimization with >= constraints (needs Phase 1):  min 2x + 3y,  x + y >= 4,  x + 3y >= 6
    show("min 2x+3y, >= constraints", {false, {2, 3}, {{1, 1}, {1, 3}}, {4, 6}, {GE, GE}});

    // Contradictory constraints:  x + y <= 1  and  x + y >= 3
    show("infeasible", {true, {1, 0}, {{1, 1}, {1, 1}}, {1, 3}, {LE, GE}});

    // Nothing stops x from growing:  max x + y,  x - y <= 1
    show("unbounded", {true, {1, 1}, {{1, -1}}, {1}, {LE}});
    return 0;
}
