// tests.cpp -- unit tests + LP applications (max flow, shortest path).
// Build:  g++ -std=c++17 -O2 -Wall -Wextra tests.cpp -o tests
#include <cstdio>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "simplex.hpp"
using namespace lp;

static int total = 0, failed = 0;
static void check(bool ok, const std::string& what) {
    total++;
    if (!ok) { failed++; std::printf("    FAIL: %s\n", what.c_str()); }
}
static bool close_to(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol * (1 + std::fabs(b));
}

// Both pivot rules get the same tests.
struct Combo { std::string name; Options opt; };
static std::vector<Combo> combos() {
    std::vector<Combo> v;
    for (Rule r : {DANTZIG, BLAND}) {
        Options o; o.rule = r;
        v.push_back({r == DANTZIG ? "dantzig" : "bland", o});
    }
    return v;
}

// ---------------------------------------------------------------- Part 1
struct Case {
    std::string name;
    LP lp;
    Status status;
    std::vector<double> x;  // expected solution (empty = not unique / not checked)
    double z;
};

static void unitTests() {
    std::printf("== Part 1: unit tests (each run under both pivot rules) ==\n");
    std::vector<Case> cases = {
        {"Example 1 (3x+2y)", {true, {3, 2}, {{1, 1}, {2, 1}}, {4, 6}, {LE, LE}}, OPTIMAL, {2, 2}, 10},
        {"Example 2 (2x+y)", {true, {2, 1}, {{1, 1}, {1, 3}}, {4, 6}, {LE, LE}}, OPTIMAL, {4, 0}, 8},
        {"Example 3 (x+2y)", {true, {1, 2}, {{1, 1}, {1, 3}}, {4, 6}, {LE, LE}}, OPTIMAL, {3, 1}, 5},
        {"Practice (3x+4y)", {true, {3, 4}, {{1, 2}, {3, 2}}, {8, 12}, {LE, LE}}, OPTIMAL, {2, 3}, 18},
        {"Unbounded: max x+y, x-y<=1", {true, {1, 1}, {{1, -1}}, {1}, {LE}}, UNBOUNDED, {}, 0},
        {"Infeasible: x+y<=1 and x+y>=3", {true, {1, 0}, {{1, 1}, {1, 1}}, {1, 3}, {LE, GE}}, INFEASIBLE, {}, 0},
        {"Minimize with >=", {false, {2, 3}, {{1, 1}, {1, 3}}, {4, 6}, {GE, GE}}, OPTIMAL, {3, 1}, 9},
        {"Equality + >=", {true, {1, 2}, {{1, 1}, {1, 0}}, {4, 1}, {EQ, GE}}, OPTIMAL, {1, 3}, 7},
        {"Negative b (min x+y, -x-y<=-2)", {false, {1, 1}, {{-1, -1}}, {-2}, {LE}}, OPTIMAL, {}, 2},
        {"Degenerate tie (x<=1,y<=1,x+y<=2)", {true, {1, 1}, {{1, 0}, {0, 1}, {1, 1}}, {1, 1, 2}, {LE, LE, LE}}, OPTIMAL, {1, 1}, 2},
        {"Redundant equalities", {true, {1, 1}, {{1, 1}, {2, 2}, {1, 0}}, {2, 4, 1.5}, {EQ, EQ, LE}}, OPTIMAL, {}, 2},
    };
    for (const Case& cs : cases) {
        int before = failed;
        for (const Combo& cb : combos()) {
            Result r = solve(cs.lp, cb.opt);
            std::string tag = cs.name + " [" + cb.name + "]";
            check(r.status == cs.status, tag + ": status is " + statusName(r.status));
            if (r.status == OPTIMAL && cs.status == OPTIMAL) {
                check(close_to(r.z, cs.z), tag + ": z=" + std::to_string(r.z));
                for (size_t i = 0; i < cs.x.size(); i++)
                    check(close_to(r.x[i], cs.x[i]), tag + ": x[" + std::to_string(i) + "]");
            }
        }
        std::printf("  %-38s %s\n", cs.name.c_str(), failed == before ? "PASS" : "FAIL");
    }

    // Beale's classic example: a degenerate LP on which Dantzig's rule (with
    // lowest-row tie-breaking) loops forever. Bland's rule must finish.
    LP beale = {true, {0.75, -150, 0.02, -6},
                {{0.25, -60, -0.04, 9}, {0.5, -90, -0.02, 3}, {0, 0, 1, 0}},
                {0, 0, 1}, {LE, LE, LE}};
    std::printf("  Beale's cycling example:\n");
    for (Rule rule : {DANTZIG, BLAND}) {
        Options o; o.rule = rule; o.maxPivots = 1000;
        Result r = solve(beale, o);
        std::printf("    %-8s -> %s after %ld pivots", rule == DANTZIG ? "Dantzig" : "Bland",
                    statusName(r.status), r.pivots);
        if (r.status == OPTIMAL) std::printf(", z=%.4f", r.z);
        std::printf("\n");
        if (rule == BLAND) {
            check(r.status == OPTIMAL && close_to(r.z, 0.05), "Bland solves Beale's LP (z=0.05)");
        }
    }
}

// ---------------------------------------------------------------- Part 2
struct Edge { int u, v; double w; };

// Reference algorithm 1: Edmonds-Karp max flow (BFS augmenting paths).
static double edmondsKarp(int V, const std::vector<Edge>& E, int s, int t) {
    std::vector<std::vector<double>> cap(V, std::vector<double>(V, 0));
    for (const Edge& e : E) cap[e.u][e.v] += e.w;
    double flow = 0;
    while (true) {
        std::vector<int> par(V, -1);
        par[s] = s;
        std::queue<int> q;
        q.push(s);
        while (!q.empty() && par[t] == -1) {
            int u = q.front(); q.pop();
            for (int v = 0; v < V; v++)
                if (par[v] == -1 && cap[u][v] > 1e-12) { par[v] = u; q.push(v); }
        }
        if (par[t] == -1) break;
        double aug = 1e18;
        for (int v = t; v != s; v = par[v]) aug = std::min(aug, cap[par[v]][v]);
        for (int v = t; v != s; v = par[v]) { cap[par[v]][v] -= aug; cap[v][par[v]] += aug; }
        flow += aug;
    }
    return flow;
}

// Reference algorithm 2: Dijkstra (returns 1e18 if t is unreachable).
static double dijkstra(int V, const std::vector<Edge>& E, int s, int t) {
    std::vector<std::vector<std::pair<int, double>>> adj(V);
    for (const Edge& e : E) adj[e.u].push_back({e.v, e.w});
    std::vector<double> dist(V, 1e18);
    typedef std::pair<double, int> P;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    dist[s] = 0;
    pq.push({0, s});
    while (!pq.empty()) {
        P top = pq.top(); pq.pop();
        if (top.first > dist[top.second]) continue;
        for (auto& pr : adj[top.second])
            if (dist[top.second] + pr.second < dist[pr.first]) {
                dist[pr.first] = dist[top.second] + pr.second;
                pq.push({dist[pr.first], pr.first});
            }
    }
    return dist[t];
}

// Max flow as an LP: one variable per edge (its flow).
//   maximize  (flow out of s) - (flow into s)
//   s.t.      f_e <= capacity_e                      for every edge
//             flow in = flow out                     for every node except s and t
static LP maxFlowLP(int V, const std::vector<Edge>& E, int s, int t) {
    const int m = (int)E.size();
    LP lp;
    lp.maximize = true;
    lp.c.assign(m, 0);
    for (int e = 0; e < m; e++) {
        if (E[e].u == s) lp.c[e] += 1;
        if (E[e].v == s) lp.c[e] -= 1;
    }
    for (int e = 0; e < m; e++) {
        std::vector<double> row(m, 0);
        row[e] = 1;
        lp.A.push_back(row); lp.b.push_back(E[e].w); lp.sense.push_back(LE);
    }
    for (int v = 0; v < V; v++) {
        if (v == s || v == t) continue;
        std::vector<double> row(m, 0);
        for (int e = 0; e < m; e++) {
            if (E[e].v == v) row[e] += 1;
            if (E[e].u == v) row[e] -= 1;
        }
        lp.A.push_back(row); lp.b.push_back(0); lp.sense.push_back(EQ);
    }
    return lp;
}

// Shortest path as an LP: send one unit of flow from s to t as cheaply as possible.
//   minimize  sum w_e f_e
//   s.t.      (flow out of v) - (flow into v) = 1 at s, -1 at t, 0 elsewhere
static LP shortestPathLP(int V, const std::vector<Edge>& E, int s, int t) {
    const int m = (int)E.size();
    LP lp;
    lp.maximize = false;
    lp.c.resize(m);
    for (int e = 0; e < m; e++) lp.c[e] = E[e].w;
    for (int v = 0; v < V; v++) {
        std::vector<double> row(m, 0);
        for (int e = 0; e < m; e++) {
            if (E[e].u == v) row[e] += 1;
            if (E[e].v == v) row[e] -= 1;
        }
        lp.A.push_back(row);
        lp.b.push_back(v == s ? 1 : (v == t ? -1 : 0));
        lp.sense.push_back(EQ);
    }
    return lp;
}

static bool allIntegral(const std::vector<double>& x) {
    for (double v : x)
        if (std::fabs(v - std::round(v)) > 1e-6) return false;
    return true;
}

static std::vector<Edge> randomGraph(std::mt19937& rng, int V, double p, int maxW) {
    std::vector<Edge> E;
    std::uniform_real_distribution<double> U(0, 1);
    std::uniform_int_distribution<int> W(1, maxW);
    for (int u = 0; u < V; u++)
        for (int v = 0; v < V; v++)
            if (u != v && U(rng) < p) E.push_back({u, v, (double)W(rng)});
    return E;
}

static void applications() {
    std::printf("\n== Part 2: LP applications vs. classic algorithms ==\n");

    // Textbook max-flow network (CLRS Fig. 26.1): nodes s=0, v1..v4=1..4, t=5. Max flow = 23.
    std::vector<Edge> clrs = {{0, 1, 16}, {0, 2, 13}, {1, 3, 12}, {2, 1, 4}, {2, 4, 14},
                              {3, 2, 9},  {3, 5, 20}, {4, 3, 7},  {4, 5, 4}};
    for (Rule rule : {DANTZIG, BLAND}) {
        Options o; o.rule = rule;
        Result r = solve(maxFlowLP(6, clrs, 0, 5), o);
        std::printf("  CLRS network, %-7s: LP max flow = %.4f, Edmonds-Karp = %.4f\n",
                    rule == DANTZIG ? "Dantzig" : "Bland", r.z, edmondsKarp(6, clrs, 0, 5));
        check(r.status == OPTIMAL && close_to(r.z, 23), "CLRS max flow is 23");
    }

    const int TRIALS = 300;
    for (Rule rule : {DANTZIG, BLAND}) {
        Options o; o.rule = rule;
        const char* rn = rule == DANTZIG ? "Dantzig" : "Bland";

        // Max flow on random graphs.
        std::mt19937 rng(12345);
        int ok = 0, integral = 0, used = 0;
        long pivots = 0;
        for (int it = 0; it < TRIALS; it++) {
            int V = 4 + (int)(rng() % 7);  // 4..10 nodes
            std::vector<Edge> E = randomGraph(rng, V, 0.35, 10);
            if (E.empty()) continue;
            used++;
            Result r = solve(maxFlowLP(V, E, 0, V - 1), o);
            double ref = edmondsKarp(V, E, 0, V - 1);
            bool good = r.status == OPTIMAL && close_to(r.z, ref);
            if (good) { ok++; if (allIntegral(r.x)) integral++; }
            pivots += r.pivots;
            check(good, "max flow graph #" + std::to_string(it) + " [" + rn + "]");
        }
        std::printf("  Max flow      [%-7s]: %d/%d random graphs match Edmonds-Karp; "
                    "%d/%d LP solutions integral; avg %.1f pivots\n",
                    rn, ok, used, integral, ok, used ? (double)pivots / used : 0.0);

        // Shortest path on random graphs.
        rng.seed(777);
        ok = 0; integral = 0; used = 0; pivots = 0;
        int unreachable = 0;
        for (int it = 0; it < TRIALS; it++) {
            int V = 5 + (int)(rng() % 8);  // 5..12 nodes
            std::vector<Edge> E = randomGraph(rng, V, 0.3, 20);
            if (E.empty()) continue;
            used++;
            Result r = solve(shortestPathLP(V, E, 0, V - 1), o);
            double ref = dijkstra(V, E, 0, V - 1);
            bool good;
            if (ref >= 1e17) { good = r.status == INFEASIBLE; unreachable += good; }  // t unreachable
            else good = r.status == OPTIMAL && close_to(r.z, ref);
            if (good) { ok++; if (r.status == OPTIMAL && allIntegral(r.x)) integral++; }
            pivots += r.pivots;
            check(good, "shortest path graph #" + std::to_string(it) + " [" + rn + "]");
        }
        std::printf("  Shortest path [%-7s]: %d/%d random graphs match Dijkstra "
                    "(%d unreachable -> LP infeasible); %d integral; avg %.1f pivots\n",
                    rn, ok, used, unreachable, integral, used ? (double)pivots / used : 0.0);
    }
}

int main() {
    unitTests();
    applications();
    std::printf("\n%d checks run, %d failed -> %s\n", total, failed, failed ? "FAILURES" : "ALL PASS");
    return failed ? 1 : 0;
}