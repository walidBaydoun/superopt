// Fewer CNOTs by looking at parities: phase folding (Amy, Maslov, Mosca, arXiv 1303.2042; Nam et al., arXiv 1710.07345)
// and resynthesis of CNOT-and-rotation regions. Called from parity.py, which proves every step again from the lists it gets.
// The idea to rebuild such regions with a shortest-path search, reading each CZ in the direction that makes the regions
// longest, is quspect's (arXiv 2611.22315). This is our own code for it.
//
// A circuit is a list of ops over H, RZ, X, CZ, CX and OTHER, everything up to a global phase. Between two CZs a wire
// holds a Run of one-qubit gates in a normal form. A CZ is read as a CX onto one of its wires (then H's join the runs on that
// wire) or as itself. A run is monomial in this reading if no H is left in it: then a wire holds a parity of path
// variables right through it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef int64_t i64;
typedef uint64_t u64;
using std::vector;

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {

const double PI = 3.14159265358979323846, TURN = 2 * PI;
enum Kind { H, RZ, X, CZ, CX, OTHER };                   // CX: a is the control. OTHER: number b of the caller's list

struct Op { int kind, a, b; double angle; };
typedef vector<Op> Ops;

double wrap(double t) {                                  // into [0, 2 pi), on the nearest multiple of pi/4 if it is one
    t = std::fmod(t, TURN);
    if (t < 0) t += TURN;
    double k = std::round(t / (PI / 4));
    if (std::fabs(t - k * (PI / 4)) < 1e-11) t = (int(k) % 8) * (PI / 4);
    return t;
}

int quarter(double t) {                                  // k if t is k quarter turns (pi/2), else -1
    double k = std::round(t / (PI / 2));
    return std::fabs(t - k * (PI / 2)) < 1e-11 ? int(k) % 4 : -1;
}

struct Run {                                             // X (if x), then rz(a[0]), H, rz(a[1]), H, ..., rz(a.back())
    bool x = false;
    vector<double> a{0.0};
    bool monomial() const { return a.size() == 1; }
    bool none() const { return !x && a.size() == 1 && a[0] == 0; }

    void rz(double t) { a.back() = wrap(a.back() + t); }

    void flip(size_t i) {                                // an X right after a[i]: moved to the front, or into a Z before the H there
        a[i] = wrap(-a[i]);
        if (i == 0) x = !x;
        else a[i - 1] = wrap(a[i - 1] + PI);
    }

    void h() {
        a.push_back(0.0);
        while (a.size() > 2) {                           // no angle between two H's stays a multiple of pi/2
            size_t i = a.size() - 1;
            bool done = true;
            for (size_t j = i - 1; j >= 1; j--) {
                int k = quarter(a[j]);
                if (k < 0) continue;
                double next = a[j + 1];
                if (k == 0 || k == 2) {
                    if (k == 2) flip(j - 1);
                    a[j - 1] = wrap(a[j - 1] + next);
                    a.erase(a.begin() + j, a.begin() + j + 2);
                } else {                                 // H S H = S+ H S+
                    double t = k == 1 ? -PI / 2 : PI / 2;
                    a[j - 1] = wrap(a[j - 1] + t);
                    a[j + 1] = wrap(next + t);
                    a.erase(a.begin() + j);
                }
                done = false;
                break;
            }
            if (done) break;
        }
    }

    void add(const Run& r) {
        if (r.x) flip(a.size() - 1);
        for (size_t i = 0; i < r.a.size(); i++) {
            if (i) h();
            rz(r.a[i]);
        }
        settle();
    }

    void settle() {                                      // an angle may have become a multiple of pi/2 through an X or a Z
        bool again = true;
        while (again) {
            again = false;
            for (size_t j = 1; j + 1 < a.size(); j++)
                if (quarter(a[j]) >= 0) again = true;
            if (!again) return;
            Run r;
            r.x = x;
            r.a[0] = a[0];
            for (size_t i = 1; i < a.size(); i++) {
                r.h();
                r.rz(a[i]);
            }
            *this = r;
        }
    }

    Run framed(bool before, bool after) const {
        Run r;
        if (before) r.h();
        r.add(*this);
        if (after) { r.h(); r.settle(); }
        return r;
    }

    void write(Ops& out, int wire) const {
        if (x) out.push_back({X, wire, 0, 0});
        for (size_t i = 0; i < a.size(); i++) {
            if (i) out.push_back({H, wire, 0, 0});
            if (a[i] != 0) out.push_back({RZ, wire, 0, a[i]});
        }
    }
};

struct Item {
    int other;                                           // -1: a CZ, else the caller's number
    vector<int> wires;
    vector<Run> runs;                                    // before it, per wire
    vector<int> last;                                    // per wire: the item before it there, or -1
    int target = -1;                                     // its reading: the place in `wires` of the CX's target, -1: a CZ
};

struct Circuit {
    int n;
    const vector<vector<int>>* others;
    const vector<char>* keeps;                           // others that leave the wire's value as it is (a measurement)
    vector<Item> items;
    vector<Run> tail;
    vector<int> last;

    void read(const Ops& ops) {
        items.clear();
        tail.assign(n, Run());
        last.assign(n, -1);
        for (const Op& o : ops) {
            if (o.kind == H) { tail[o.a].h(); tail[o.a].settle(); }
            else if (o.kind == RZ) tail[o.a].rz(o.angle);
            else if (o.kind == X) { tail[o.a].flip(tail[o.a].a.size() - 1); tail[o.a].settle(); }
            else {
                Item it;
                it.other = o.kind == OTHER ? o.b : -1;
                it.wires = o.kind == OTHER ? (*others)[o.b] : vector<int>{o.a, o.b};
                if (o.kind == CX) { tail[o.b].h(); tail[o.b].settle(); }
                for (int w : it.wires) {
                    it.runs.push_back(tail[w]);
                    tail[w] = Run();
                    it.last.push_back(last[w]);
                    last[w] = int(items.size());
                }
                if (o.kind == CX) tail[o.b].h();
                items.push_back(it);
            }
        }
    }

    bool onto(int i, int wire) const {                   // is item i read as a CX onto `wire`?
        return i >= 0 && items[i].target >= 0 && items[i].wires[items[i].target] == wire;
    }
    Run framed(int i, size_t s) const {                  // the run before item i on its wire s, in the readings
        const Item& it = items[i];
        return it.runs[s].framed(onto(it.last[s], it.wires[s]), onto(i, it.wires[s]));
    }
    Run framed_tail(int w) const { return tail[w].framed(onto(last[w], w), false); }

    void gate(Ops& out, int i) const {
        const Item& it = items[i];
        if (it.other >= 0) out.push_back({OTHER, it.wires.empty() ? 0 : it.wires[0], it.other, 0});
        else if (it.target < 0) out.push_back({CZ, it.wires[0], it.wires[1], 0});
        else out.push_back({CX, it.wires[1 - it.target], it.wires[it.target], 0});
    }
    Ops write() const {                                  // the circuit in its readings
        Ops out;
        for (int i = 0; i < int(items.size()); i++) {
            for (size_t s = 0; s < items[i].wires.size(); s++) framed(i, s).write(out, items[i].wires[s]);
            gate(out, i);
        }
        for (int w = 0; w < n; w++) framed_tail(w).write(out, w);
        return out;
    }

    // The readings that make most runs monomial: single changes, from a few starts.
    void orient(u64 seed, int starts) {
        struct Link { int i, j; bool good[2][2]; };      // items i and j are neighbours on a wire; good[onto i][onto j]
        struct End { int link; bool second; int place; };
        vector<Link> links;
        vector<vector<End>> at(items.size());
        for (int j = 0; j < int(items.size()); j++)
            for (size_t s = 0; s < items[j].wires.size(); s++) {
                int i = items[j].last[s];
                if (i < 0 || items[i].other >= 0 || items[j].other >= 0) continue;
                Link l{i, j, {}};
                for (int p = 0; p < 2; p++)
                    for (int q = 0; q < 2; q++) l.good[p][q] = items[j].runs[s].framed(p, q).monomial();
                int si = items[i].wires[0] == items[j].wires[s] ? 0 : 1;
                at[i].push_back({int(links.size()), false, si});
                at[j].push_back({int(links.size()), true, int(s)});
                links.push_back(l);
            }
        auto hit = [&](const vector<int>& t, int i, int reading) {
            int sum = 0;
            for (const End& e : at[i]) {
                const Link& l = links[e.link];
                bool me = reading == e.place;
                int o = e.second ? l.i : l.j, wire = items[i].wires[e.place];
                bool you = t[o] >= 0 && items[o].wires[t[o]] == wire;
                sum += e.second ? l.good[you][me] : l.good[me][you];
            }
            return sum;
        };
        vector<int> best;
        int most = -1;
        u64 r = seed * 2 + 1;
        auto next = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r >> 16; };
        for (int start = 0; start < starts; start++) {
            vector<int> t(items.size(), -1);
            if (start)
                for (size_t i = 0; i < t.size(); i++)
                    if (items[i].other < 0) t[i] = best.size() && start > 1 && next() % 4 ? best[i] : int(next() % 3) - 1;
            for (int sweep = 0; sweep < 30; sweep++) {
                bool better = false;
                for (size_t k = 0; k < t.size(); k++) {
                    int i = int(sweep % 2 ? t.size() - 1 - k : k);
                    if (items[i].other >= 0) continue;
                    int now = hit(t, i, t[i]), pick = t[i];
                    for (int c = -1; c < 2; c++) {
                        int v = hit(t, i, c);
                        if (v > now || (v == now && c != t[i] && c != pick && next() % 3 == 0)) {
                            better |= v > now;
                            now = v;
                            pick = c;
                        }
                    }
                    t[i] = pick;
                }
                if (!better && sweep > 3) break;
            }
            int sum = 0;
            for (size_t i = 0; i < t.size(); i++) sum += hit(t, int(i), t[i]);
            if (sum > most) { most = sum; best = t; }
        }
        for (size_t i = 0; i < items.size(); i++) items[i].target = items[i].other >= 0 ? -1 : best[i];
    }
};

struct Step { bool fold; Ops a, b; vector<int> cuts_a, cuts_b; };        // cuts: begin and end of each region in a and b

u64 mix(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Rotations on the same parity become one, at the first (or last) place where a wire holds it.
bool fold(const Circuit& c, bool late, Step& out) {
    typedef std::pair<u64, u64> Key;                     // a parity: the XOR of random numbers, one per path variable
    struct Place { int item, slot, k; bool odd; double t; };
    std::map<Key, vector<Place>> terms;
    u64 fresh = 0;
    auto variable = [&] { fresh++; return Key(mix(fresh), mix(~fresh)); };
    vector<Key> value(c.n);
    vector<char> odd(c.n, 0);
    for (Key& v : value) v = variable();
    vector<vector<Run>> runs(c.items.size() + 1);
    auto pass = [&](int i, int s, int w, const Run& r) {
        odd[w] ^= r.x;
        for (size_t k = 0; k < r.a.size(); k++) {
            if (k) { value[w] = variable(); odd[w] = 0; }
            if (r.a[k] != 0 || r.a.size() == 1) terms[value[w]].push_back({i, s, int(k), bool(odd[w]), r.a[k]});
        }
        runs[i].push_back(r);
    };
    for (int i = 0; i < int(c.items.size()); i++) {
        const Item& it = c.items[i];
        for (size_t s = 0; s < it.wires.size(); s++) pass(i, int(s), it.wires[s], c.framed(i, s));
        if (it.other >= 0) {
            if (!(*c.keeps)[it.other])
                for (int w : it.wires) { value[w] = variable(); odd[w] = 0; }
        } else if (it.target >= 0) {
            int t = it.wires[it.target], q = it.wires[1 - it.target];
            value[t].first ^= value[q].first;
            value[t].second ^= value[q].second;
            odd[t] ^= odd[q];
        }
    }
    for (int w = 0; w < c.n; w++) pass(int(c.items.size()), w, w, c.framed_tail(w));
    auto before = runs;
    bool changed = false;
    for (auto& [key, places] : terms) {
        int real = 0;
        double sum = 0;
        for (const Place& p : places) {
            real += p.t != 0;
            sum += p.odd ? -p.t : p.t;
        }
        if (real < 2) continue;
        changed = true;
        const Place* keep = nullptr;                     // a place that has a rotation now, so that no run gets longer
        for (const Place& p : places) {
            if (p.t != 0 && (late || !keep)) keep = &p;
            runs[p.item][p.slot].a[p.k] = 0;
        }
        runs[keep->item][keep->slot].a[keep->k] = wrap(keep->odd ? -sum : sum);
    }
    if (!changed) return false;
    out = Step{true, {}, {}, {}, {}};
    for (int side = 0; side < 2; side++) {
        auto& r = side ? runs : before;
        Ops& o = side ? out.b : out.a;
        for (int i = 0; i < int(c.items.size()); i++) {
            for (size_t s = 0; s < r[i].size(); s++) r[i][s].write(o, c.items[i].wires[s]);
            c.gate(o, i);
        }
        for (int w = 0; w < c.n; w++) r.back()[w].write(o, w);
    }
    return true;
}

// ---------- one region ----------

struct Network {                                         // what a region does: x -> rows x + flips, and a phase for each parity
    int k = 0;
    vector<int> rows;
    vector<char> flips;
    std::map<int, double> phases;

    explicit Network(int k_) : k(k_), rows(k_), flips(k_, 0) { for (int i = 0; i < k; i++) rows[i] = 1 << i; }
    void phase(int parity, bool odd, double t) { phases[parity] += odd ? -t : t; }
    void rz(int w, double t) { phase(rows[w], flips[w], t); }
    void cx(int c, int t) { rows[t] ^= rows[c]; flips[t] ^= flips[c]; }
    void cz(int a, int b) {
        rz(a, PI / 2);
        rz(b, PI / 2);
        phase(rows[a] ^ rows[b], flips[a] ^ flips[b], -PI / 2);
    }
};

struct Move { int8_t kind, c, t; };                      // CX or CZ

struct Goal {
    int k;
    vector<int> rows, need;                              // the final rows, and the parities that must turn up on a wire
    vector<double> angle;
    vector<char> half;                                   // its angle is +-pi/2: a CZ can give it as well
    vector<std::pair<int, int>> edges;
    vector<i64> key(int limit) const {
        vector<i64> out{k, limit};
        for (int r : rows) out.push_back(r);
        for (size_t i = 0; i < need.size(); i++) out.push_back(need[i] * 2 + half[i]);
        out.push_back(-1);
        for (auto [a, b] : edges) out.push_back(a * 64 + b);
        return out;
    }
};

// Fewest CX and CZ, at most `limit`, by A*. The bound: each gate changes one row, so it settles one missing parity or one row.
int exact(const Goal& g, int limit, int budget, i64& work, vector<Move>& out) {
    int k = g.k, m = int(g.need.size());
    if (k * k + m > 62) return -1;
    vector<int> of(1 << k, -1);
    for (int i = 0; i < m; i++) of[g.need[i]] = i;
    struct Node { u64 state; int parent, cost; Move move; };
    vector<Node> nodes;
    std::unordered_map<u64, int> seen;
    int mask = (1 << k) - 1;
    auto bound = [&](u64 s) {
        u64 covered = s >> (k * k);
        int h = m - __builtin_popcountll(covered);
        for (int i = 0; i < k; i++) {
            int want = g.rows[i];
            if (int(s >> (i * k) & mask) != want && !(of[want] >= 0 && !(covered >> of[want] & 1))) h++;
        }
        return h;
    };
    vector<vector<vector<int>>> open(limit + 1, vector<vector<int>>(limit + 1));        // [f][cost]
    u64 first = 0;
    for (int i = 0; i < k; i++) {
        first |= u64(1 << i) << (i * k);
        if (of[1 << i] >= 0) first |= 1ull << (k * k + of[1 << i]);
    }
    int h0 = bound(first);
    if (h0 > limit) return -1;
    nodes.push_back({first, -1, 0, {}});
    seen[first] = 0;
    open[h0][0].push_back(0);
    int spent = 0;
    for (int f = h0; f <= limit; f++)
        for (int c = limit; c >= 0; c--) {
            if (open[f][c].empty()) continue;
            int at = open[f][c].back();
            open[f][c].pop_back();
            Node node = nodes[at];
            c = limit + 1;                               // the deepest open node of this f comes next
            if (node.cost > seen[node.state]) continue;
            int h = bound(node.state);
            if (h == 0) {
                out.clear();
                for (int i = at; nodes[i].parent >= 0; i = nodes[i].parent) out.push_back(nodes[i].move);
                std::reverse(out.begin(), out.end());
                return node.cost;
            }
            work++;
            if (++spent > budget) return -2;
            auto push = [&](u64 s, Move mv) {
                int cost = node.cost + 1;
                auto it = seen.find(s);
                if (it != seen.end() && it->second <= cost) return;
                int e = cost + bound(s);
                if (e > limit) return;
                seen[s] = cost;
                nodes.push_back({s, at, cost, mv});
                open[std::max(e, f)][cost].push_back(int(nodes.size()) - 1);
            };
            for (auto [a, b] : g.edges)
                for (int side = 0; side < 2; side++) {
                    int q = side ? b : a, t = side ? a : b;
                    int rq = int(node.state >> (q * k) & mask), rt = int(node.state >> (t * k) & mask), sum = rq ^ rt;
                    u64 s = node.state ^ (u64(rq) << (t * k));
                    if (of[sum] >= 0) {
                        if (!side && g.half[of[sum]] && !(node.state >> (k * k + of[sum]) & 1))
                            push(node.state | 1ull << (k * k + of[sum]), {int8_t(CZ), int8_t(q), int8_t(t)});
                        s |= 1ull << (k * k + of[sum]);
                    }
                    push(s, {int8_t(CX), int8_t(q), int8_t(t)});
                }
        }
    return -1;
}

// For wide regions: a beam over the same moves.
int beam(const Goal& g, int limit, int width, i64& work, vector<Move>& out) {
    int k = g.k, m = int(g.need.size());
    if (m > 64) return -1;
    std::unordered_map<int, int> of;
    for (int i = 0; i < m; i++) of[g.need[i]] = i;
    struct Node { vector<uint16_t> rows; u64 covered; int parent; Move move; double score; };
    // rows in the coordinates of the goal, where a wire that is done holds one bit only
    vector<int> inverse(k);
    {
        vector<std::pair<int, int>> a(k);
        for (int i = 0; i < k; i++) a[i] = {g.rows[i], 1 << i};
        for (int c = 0; c < k; c++) {
            int p = c;
            while (p < k && !(a[p].first >> c & 1)) p++;
            if (p == k) return -1;
            std::swap(a[p], a[c]);
            for (int i = 0; i < k; i++)
                if (i != c && a[i].first >> c & 1) { a[i].first ^= a[c].first; a[i].second ^= a[c].second; }
        }
        for (int c = 0; c < k; c++) inverse[c] = a[c].second;               // x_c as a sum of goal rows
    }
    auto score = [&](const vector<uint16_t>& rows, u64 covered) {
        double s = 0;
        for (int i = 0; i < m; i++) {
            if (covered >> i & 1) continue;
            int near = 99;
            for (int r : rows) near = std::min(near, __builtin_popcount(r ^ g.need[i]));
            s += 1 + 0.3 * near;
        }
        for (int i = 0; i < k; i++) {
            int in = 0;
            for (int c = 0; c < k; c++)
                if (rows[i] >> c & 1) in ^= inverse[c];
            int d = __builtin_popcount(in ^ (1 << i));
            s += d ? 0.6 + 0.4 * d : 0;
        }
        return s;
    };
    vector<Node> all;
    Node start{vector<uint16_t>(k), 0, -1, {}, 0};
    for (int i = 0; i < k; i++) {
        start.rows[i] = uint16_t(1 << i);
        auto it = of.find(1 << i);
        if (it != of.end()) start.covered |= 1ull << it->second;
    }
    all.push_back(start);
    vector<int> now{0};
    std::unordered_set<u64> seen;
    u64 full = m == 64 ? ~0ull : (1ull << m) - 1;
    auto done = [&](const Node& s) {
        if (s.covered != full) return false;
        for (int i = 0; i < k; i++)
            if (s.rows[i] != g.rows[i]) return false;
        return true;
    };
    for (int depth = 0; depth <= limit; depth++) {
        for (int i : now)
            if (done(all[i])) {
                out.clear();
                for (; all[i].parent >= 0; i = all[i].parent) out.push_back(all[i].move);
                std::reverse(out.begin(), out.end());
                return depth;
            }
        if (depth == limit) break;
        vector<Node> next;
        for (int i : now)
            for (auto [a, b] : g.edges)
                for (int kind = 0; kind < 3; kind++) {
                    int q = kind == 1 ? b : a, t = kind == 1 ? a : b;
                    Node s = all[i];
                    auto it = of.find(s.rows[q] ^ s.rows[t]);
                    if (kind == 2 && (it == of.end() || !g.half[it->second] || s.covered >> it->second & 1)) continue;
                    if (it != of.end()) s.covered |= 1ull << it->second;
                    if (kind < 2) s.rows[t] ^= s.rows[q];
                    u64 hash = mix(s.covered);
                    for (int r : s.rows) hash = mix(hash ^ u64(r));
                    if (!seen.insert(hash).second) continue;
                    s.parent = i;
                    s.move = {int8_t(kind == 2 ? CZ : CX), int8_t(q), int8_t(t)};
                    s.score = score(s.rows, s.covered);
                    work++;
                    next.push_back(std::move(s));
                }
        std::stable_sort(next.begin(), next.end(), [](const Node& x, const Node& y) { return x.score < y.score; });
        if (int(next.size()) > width) next.resize(width);
        now.clear();
        for (Node& s : next) {
            now.push_back(int(all.size()));
            all.push_back(std::move(s));
        }
    }
    return -1;
}

std::pair<int, int> pair(int a, int b) { return {std::min(a, b), std::max(a, b)}; }

struct Rebuilder {
    std::map<vector<i64>, std::pair<int, vector<Move>>> known;           // searches done before
    vector<std::pair<int, int>> pairs;                   // where a two-qubit gate may be
    int budget, width;
    i64 work = 0, most = 0;                              // steps of the searches so far, and how many there may be
    bool sideways = false;                               // take another network with as many gates too, in half of the cases
    u64 random = 88172645463325252ull;
    u64 next() { random ^= random << 13; random ^= random >> 7; random ^= random << 17; return random >> 16; }

    // A cheaper network for the region, as ops on its local wires, or false.
    bool rebuild(const Network& net, const vector<int>& wires, int old, Ops& out) {
        if (work > most || (sideways && next() % 2)) return false;
        Goal g{net.k, net.rows, {}, {}, {}, {}};
        vector<double> single(net.k, 0.0);               // turns on the inputs
        for (auto [parity, t0] : net.phases) {
            double t = wrap(t0);
            if (t == 0) continue;
            if (quarter(t) == 2) {                       // half a turn on a parity is half a turn on each of its inputs
                for (int i = 0; i < net.k; i++)
                    if (parity >> i & 1) single[i] += PI;
                continue;
            }
            if (!(parity & (parity - 1))) { single[__builtin_ctz(parity)] += t; continue; }
            g.need.push_back(parity);
            g.angle.push_back(t);
            g.half.push_back(quarter(t) >= 0);
        }
        for (int a = 0; a < net.k; a++)
            for (int b = a + 1; b < net.k; b++)
                if (std::binary_search(pairs.begin(), pairs.end(), pair(wires[a], wires[b]))) g.edges.push_back({a, b});
        if (sideways)
            for (size_t i = g.edges.size(); i > 1; i--) std::swap(g.edges[i - 1], g.edges[next() % i]);
        int limit = sideways ? old : old - 1;
        auto key = g.key(limit);
        auto it = known.find(key);
        if (it == known.end()) {
            vector<Move> moves;
            int found = net.k <= 6 ? exact(g, limit, budget, work, moves) : -2;
            if (found == -2 && net.k >= 4) found = beam(g, limit, width, work, moves);
            it = known.emplace(key, std::make_pair(found, moves)).first;
        }
        if (it->second.first < 0) return false;
        Network at(net.k);                               // write it down, each rotation at the first place that holds its parity
        std::map<int, double> left;
        for (size_t i = 0; i < g.need.size(); i++) left[g.need[i]] = g.angle[i];
        for (int i = 0; i < net.k; i++)
            if (wrap(single[i]) != 0) out.push_back({RZ, i, 0, wrap(single[i])});
        for (const Move& mv : it->second.second) {
            out.push_back({mv.kind, mv.c, mv.t, 0});
            if (mv.kind == CX) {
                at.cx(mv.c, mv.t);
                auto f = left.find(at.rows[mv.t]);
                if (f != left.end()) { out.push_back({RZ, mv.t, 0, f->second}); left.erase(f); }
            } else {                                     // -pi/2 on the sum, pi/2 on both; the rest is half turns
                auto f = left.find(at.rows[mv.c] ^ at.rows[mv.t]);
                double t = quarter(f->second) == 3 ? -PI / 2 : PI / 2;
                left.erase(f);
                out.push_back({RZ, mv.c, 0, wrap(t)});
                out.push_back({RZ, mv.t, 0, wrap(t)});
            }
        }
        for (int i = 0; i < net.k; i++)
            if (net.flips[i]) out.push_back({X, i, 0, 0});
        return left.empty() && at.rows == net.rows;
    }
};

// One pass over the circuit: regions of at most `most` wires, grown greedily, each replaced if fewer gates do.
int regions(const Circuit& c, Rebuilder& r, int most, Step& out) {
    int n = int(c.items.size()), saved = 0, made_any = 0;
    struct Block { vector<int> items; vector<int> wires; Ops fresh; bool done; };       // done: never part of another region
    vector<Block> list(n);
    for (int i = 0; i < n; i++) list[i] = {{i}, c.items[i].wires, {}, c.items[i].other >= 0};
    const int REACH = 4000;
    for (size_t at = 0; at < list.size(); at++) {
        if (list[at].done) continue;
        vector<int> wires, chosen;                       // the region's wires; places in `list`
        vector<char> state(c.n, 0);                      // 0: free, 1: in the region, 2: something left out is in the way
        int alive = 0;
        for (size_t j = at; j < list.size() && j < at + REACH; j++) {
            Block& b = list[j];
            bool touches = false, stopped = b.done;
            int fresh = 0;
            for (int w : b.wires) {
                touches |= state[w] != 0;
                stopped |= state[w] == 2;
                fresh += state[w] == 0;
            }
            if (j == at) touches = true;
            if (!touches) continue;
            if (!stopped && int(wires.size()) + fresh > most) stopped = true;
            if (!stopped)
                for (size_t s = 0; s < b.wires.size(); s++)
                    if (state[b.wires[s]] == 1 && !c.framed(b.items[0], s).monomial()) stopped = true;
            for (int w : b.wires) {
                if (stopped) {
                    alive -= state[w] == 1;
                    state[w] = 2;
                } else if (state[w] == 0) {
                    state[w] = 1;
                    wires.push_back(w);
                    alive++;
                }
            }
            if (!stopped) chosen.push_back(int(j));
            if (!alive) break;
        }
        list[at].done = true;
        if (chosen.size() < 2) continue;
        std::map<int, int> local;
        std::sort(wires.begin(), wires.end());
        for (size_t i = 0; i < wires.size(); i++) local[wires[i]] = int(i);
        Network net(int(wires.size()));
        vector<char> begun(wires.size(), 0);
        for (int j : chosen) {
            const Item& it = c.items[list[j].items[0]];
            int l[2] = {local[it.wires[0]], local[it.wires[1]]};
            for (int s = 0; s < 2; s++) {
                if (begun[l[s]]) {
                    Run f = c.framed(list[j].items[0], s);
                    if (f.x) net.flips[l[s]] ^= 1;
                    net.rz(l[s], f.a[0]);
                }
                begun[l[s]] = 1;
            }
            if (it.target < 0) net.cz(l[0], l[1]);
            else net.cx(l[1 - it.target], l[it.target]);
        }
        Block made{{}, wires, {}, true};
        if (!r.rebuild(net, wires, int(chosen.size()), made.fresh)) continue;
        int now = 0;
        for (Op& o : made.fresh) {
            now += o.kind == CX || o.kind == CZ;
            o.a = wires[o.a];
            if (o.kind == CX || o.kind == CZ) o.b = wires[o.b];
        }
        saved += int(chosen.size()) - now;
        made_any++;
        for (int j : chosen) made.items.push_back(list[j].items[0]);
        // what the region does not depend on stays before it, the rest goes after it
        vector<Block> before, after;
        std::fill(state.begin(), state.end(), 0);
        size_t next = 0;
        for (size_t j = at; j <= size_t(chosen.back()); j++) {
            if (next < chosen.size() && chosen[next] == int(j)) {
                next++;
                for (int w : list[j].wires) state[w] = 1;
                continue;
            }
            bool later = false;
            for (int w : list[j].wires) later |= state[w] != 0;
            if (later)
                for (int w : list[j].wires) state[w] = 2;
            (later ? after : before).push_back(std::move(list[j]));
        }
        size_t put = at;
        for (Block& b : before) list[put++] = std::move(b);
        list[put++] = std::move(made);
        for (Block& b : after) list[put++] = std::move(b);
        list.erase(list.begin() + put, list.begin() + chosen.back() + 1);
        at--;                                            // whatever moved here has not been looked at
    }
    if (!made_any) return -1;
    out = Step{false, {}, {}, {}, {}};
    for (const Block& b : list) {
        if (b.fresh.empty() && b.items.size() == 1) {
            const Item& it = c.items[b.items[0]];
            for (Ops* o : {&out.a, &out.b}) {
                for (size_t s = 0; s < it.wires.size(); s++) c.framed(b.items[0], s).write(*o, it.wires[s]);
                c.gate(*o, b.items[0]);
            }
            continue;
        }
        std::map<int, bool> begun;
        Ops inside;
        for (int i : b.items) {
            for (size_t s = 0; s < 2; s++) {
                int w = c.items[i].wires[s];
                Run f = c.framed(i, s);
                if (begun[w]) f.write(inside, w);
                else { f.write(out.a, w); f.write(out.b, w); }
                begun[w] = true;
            }
            c.gate(inside, i);
        }
        out.cuts_a.push_back(int(out.a.size()));
        out.a.insert(out.a.end(), inside.begin(), inside.end());
        out.cuts_a.push_back(int(out.a.size()));
        out.cuts_b.push_back(int(out.b.size()));
        out.b.insert(out.b.end(), b.fresh.begin(), b.fresh.end());
        out.cuts_b.push_back(int(out.b.size()));
    }
    for (int w = 0; w < c.n; w++)
        for (Ops* o : {&out.a, &out.b}) c.framed_tail(w).write(*o, w);
    return saved;
}

void reverse(Ops& ops) {                                 // the inverse circuit
    std::reverse(ops.begin(), ops.end());
    for (Op& o : ops)
        if (o.kind == RZ) o.angle = wrap(-o.angle);
}

void reverse(vector<int>& cuts, size_t size) {
    std::reverse(cuts.begin(), cuts.end());
    for (int& x : cuts) x = int(size) - x;
}

struct Result { vector<Step> steps; Ops end; };

}  // namespace

// kind, a, b, angle per op; `wires`/`starts`/`keeps` describe the others; widths: the region sizes to try, in this order.
API void* parity_new(int n, int size, const int* ints, const double* angles, int others, const int* wires, const int* starts,
                     const int* keeps, int extra, const int* pairs, int sizes, const int* widths, int budget, int beam_width, int rounds, int folding,
                     double work, int patience, int seed) {
    vector<vector<int>> other(others);
    vector<char> keep(others);
    for (int i = 0; i < others; i++) {
        other[i].assign(wires + starts[i], wires + starts[i + 1]);
        keep[i] = char(keeps[i]);
    }
    Ops ops(size);
    Rebuilder r;
    r.budget = budget;
    r.width = beam_width;
    r.most = i64(work);
    r.random ^= mix(seed);
    for (int i = 0; i < size; i++) {
        ops[i] = {ints[3 * i], ints[3 * i + 1], ints[3 * i + 2], angles[i]};
        if (ops[i].kind == CZ || ops[i].kind == CX) r.pairs.push_back(pair(ops[i].a, ops[i].b));
    }
    for (int i = 0; i < extra; i++) r.pairs.push_back(pair(pairs[2 * i], pairs[2 * i + 1]));
    std::sort(r.pairs.begin(), r.pairs.end());
    r.pairs.erase(std::unique(r.pairs.begin(), r.pairs.end()), r.pairs.end());
    Result* res = new Result;
    Circuit c{n, &other, &keep, {}, {}, {}};
    c.read(ops);
    auto accept = [&](Step& s) {
        c.read(s.b);
        res->steps.push_back(std::move(s));
    };
    auto turn = [&] {
        Ops now = c.write();
        reverse(now);
        c.read(now);
    };
    int fewest = 1 << 30, idle = 0;
    size_t kept = 0;
    Circuit best = c;
    for (int round = 0; round < rounds; round++) {
        bool better = false;
        for (int again = 0; again < 2 && folding; again++) {
            c.orient(seed * 1000 + round * 7 + again + 1, 4);
            Step s;
            if (fold(c, round % 2, s)) accept(s);
        }
        for (int i = 0; i < sizes; i++)
            for (int back = 0; back < 2; back++) {
                if (back) {
                    turn();
                }
                c.orient(seed * 1000 + round * 7 + i * 2 + back + 3, 4);
                Step s;
                int less = regions(c, r, widths[i], s);
                bool found = less >= 0;
                if (back) {
                    if (found) {
                        reverse(s.cuts_a, s.a.size());
                        reverse(s.cuts_b, s.b.size());
                        reverse(s.a);
                        reverse(s.b);
                    } else turn();
                }
                if (found) { accept(s); better |= less > 0; }
            }
        int now = 0;
        for (const Item& it : c.items) now += it.other < 0;
        if (now < fewest) {
            fewest = now;
            kept = res->steps.size();
            best = c;
            idle = 0;
        } else if (++idle > patience || r.work > r.most) break;
        r.sideways = !better && patience;                // nothing gets shorter: other networks of the same size may open the way
    }
    res->steps.resize(kept);
    c = best;
    c.orient(99, 6);
    res->end = c.write();
    return res;
}

API void parity_free(void* p) { delete static_cast<Result*>(p); }
API int parity_steps(void* p) { return int(static_cast<Result*>(p)->steps.size()); }

// Sizes of step i: {is a fold, ops before, ops after, regions}; i = the number of steps: the final circuit in place of `after`.
API void parity_size(void* p, int i, int* out) {
    Result& r = *static_cast<Result*>(p);
    if (i == int(r.steps.size())) { out[0] = 0; out[1] = 0; out[2] = int(r.end.size()); out[3] = 0; return; }
    const Step& s = r.steps[i];
    out[0] = s.fold; out[1] = int(s.a.size()); out[2] = int(s.b.size()); out[3] = int(s.cuts_a.size() / 2);
}

API void parity_ops(void* p, int i, int after, int* ints, double* angles, int* cuts) {
    Result& r = *static_cast<Result*>(p);
    bool end = i == int(r.steps.size());
    const Ops& ops = end ? r.end : after ? r.steps[i].b : r.steps[i].a;
    for (size_t k = 0; k < ops.size(); k++) {
        ints[3 * k] = ops[k].kind; ints[3 * k + 1] = ops[k].a; ints[3 * k + 2] = ops[k].b;
        angles[k] = ops[k].angle;
    }
    if (end) return;
    const vector<int>& c = after ? r.steps[i].cuts_b : r.steps[i].cuts_a;
    std::copy(c.begin(), c.end(), cuts);
}
