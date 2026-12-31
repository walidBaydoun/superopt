// The slowest path of a routed circuit, shortened. Called from critical_path.py, which proves every step again from the lists it gets.
//
// A circuit takes as long as its slowest chain of gates. This search picks groups of neighbouring CZs on a few wires that hold a piece of
// that chain, and builds each group again so that the circuit ends earlier. It works on the device's clock: every coupler has its own CZ
// time, a rotation about Z takes none, and every H that does not cancel takes one SX pulse.
//
// Between two gates a wire holds a Word of one-qubit gates in a normal form. A group is read in frames: at each gate a wire is either in the Z
// frame (the control of a CNOT, or a wire of a CZ) or in the X frame (the target of a CNOT), and an H between two gates changes the frame.
// Read like this the group only moves parities between its wires and turns the phase of some of them (parity.cpp does the same for the
// number of gates). Rotations commute with the CZs of their wire, so those that are in the way in the X frame may slide to either end of
// the group, as long as they meet no H.
//
// The new network comes from a best-first search over CNOTs and CZs. Its state is what every wire holds, which phases are done, the frame of
// each wire and the time at which each wire is free. It looks for the earliest end of the circuit, then for the most room beside the slowest
// path and for few gates.
//
// Between two such searches the circuit may be written in another order (`reorder`), because CZs that have no H between them commute.
#include <algorithm>
#include <cmath>
#include <cstdint>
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
enum Kind { H, RZ, X, CZ, CX, OTHER };                   // as in parity.cpp. CX: a is the control. OTHER: number b of the caller's list
const int WIRES = 5, NEAR = 400, REACH = 400;            // most wires of a group; how far (ns) from the slowest path it may start; items it looks at
const double SOFT = 24;                                  // ns: how fast room beside the slowest path loses its worth
const double GRAIN = 1 << 30;                            // the worths are rounded to this, so that every machine adds them up alike
const double NOISE = 1e-10;                              // an angle this close to a multiple of pi/4 is meant to be one (the check allows 1e-9)

struct Op { int kind, a, b; double angle; };
typedef vector<Op> Ops;

double wrap(double t) {                                  // into [0, 2 pi), on the nearest multiple of pi/4 if it is one
    if (t >= 2 * TURN || t < -TURN) t = std::fmod(t, TURN);
    if (t < 0) t += TURN;
    if (t >= TURN) t -= TURN;
    double k = std::nearbyint(t * (4 / PI));
    if (std::fabs(t - k * (PI / 4)) < NOISE) t = (int(k) & 7) * (PI / 4);
    return t;
}

int quarter(double t) {                                  // k if t is k quarter turns (pi/2), else -1
    double k = std::nearbyint(t * (2 / PI));
    return std::fabs(t - k * (PI / 2)) < NOISE ? int(k) & 3 : -1;
}
bool half(double t) { int k = quarter(t); return k == 0 || k == 2; }

struct Word {                                            // X (if x), then rz(a[0]), H, rz(a[1]), H, ..., rz(a[n])
    static const int MOST = 7;
    bool x = false;
    int n = 0;
    double a[MOST + 1] = {0};

    void rz(double t) { if (t != 0) a[n] = wrap(a[n] + t); }
    void flip(int i) {                                   // an X right after a[i]: moved to the front, or into a Z before the H there
        a[i] = wrap(-a[i]);
        if (i == 0) x = !x;
        else a[i - 1] = wrap(a[i - 1] + PI);
    }
    void h() {
        if (n == MOST) shrink();
        a[++n] = 0;
        reduce();
    }
    void reduce() {                                      // no angle between two H's stays a multiple of pi/2
        for (int j = n - 1; j >= 1; j--) {
            int k = quarter(a[j]);
            if (k < 0) continue;
            double next = a[j + 1];
            int gone;
            if (k == 0 || k == 2) {                      // H Z H = X
                if (k == 2) flip(j - 1);
                a[j - 1] = wrap(a[j - 1] + next);
                gone = 2;
            } else {                                     // H S H = S+ H S+
                double t = k == 1 ? -PI / 2 : PI / 2;
                a[j - 1] = wrap(a[j - 1] + t);
                a[j + 1] = wrap(next + t);
                gone = 1;
            }
            for (int i = j; i + gone <= n; i++) a[i] = a[i + gone];
            n -= gone;
            j = std::min(j + 1, n);                      // an angle beside it may be one now
        }
    }
    void shrink() {                                      // any one-qubit gate is rz H rz H rz
        double re[4] = {1, 0, 0, 1}, im[4] = {0, 0, 0, 0};       // rows (0 1), (2 3)
        const double r = std::sqrt(0.5);
        for (int i = 0; i <= n; i++) {
            if (i)
                for (int c = 0; c < 2; c++) {
                    double pr = re[c], pi = im[c], qr = re[2 + c], qi = im[2 + c];
                    re[c] = r * (pr + qr); im[c] = r * (pi + qi);
                    re[2 + c] = r * (pr - qr); im[2 + c] = r * (pi - qi);
                }
            double s = std::sin(a[i]), k = std::cos(a[i]);
            for (int c = 2; c < 4; c++) {
                double u = re[c], v = im[c];
                re[c] = k * u - s * v; im[c] = k * v + s * u;
            }
        }
        // rz(p) H rz(t) H rz(q) = e^{it/2} [[cos, -i sin e^{ip}], [-i sin e^{iq}, cos e^{i(p+q)}]] of t/2
        double c0 = std::hypot(re[0], im[0]), s0 = std::hypot(re[2], im[2]), t = 2 * std::atan2(s0, c0), p = 0, q = 0;
        double g = std::atan2(im[0], re[0]), d = std::atan2(im[3], re[3]), b = std::atan2(im[1], re[1]), e = std::atan2(im[2], re[2]);
        if (t < NOISE) { t = 0; q = d - g; }
        else if (t > PI - NOISE) { t = PI; q = e - b; }
        else {                                           // p + q = d - g is exact where t is small, p - q = b - e where it is close to pi
            const double mean = (d - g + b - e) / 2;
            p = mean + PI * std::nearbyint((b - g + PI / 2 - mean) / PI);
            q = c0 > s0 ? d - g - p : p - (b - e);
        }
        n = 2;
        a[0] = wrap(p); a[1] = wrap(t); a[2] = wrap(q);
        reduce();
    }
    void add(const Word& r) {
        if (r.x) flip(n);
        for (int i = 0; i <= r.n; i++) {
            if (i) h();
            rz(r.a[i]);
        }
    }
    int pulses() const { return n > 2 ? 2 : n; }
    void write(Ops& out, int wire) const {
        if (x) out.push_back({X, wire, 0, 0});
        for (int i = 0; i <= n; i++) {
            if (i) out.push_back({H, wire, 0, 0});
            if (a[i] != 0) out.push_back({RZ, wire, 0, a[i]});
        }
    }
};

struct Others {                                          // the caller's instructions that are neither CZs nor one-qubit gates of a Word
    vector<int> starts, wires, time, wait;               // time: ns, or -1 if it takes none and nothing waits for it; wait: ns per wire before it
    vector<char> holds;                                  // per wire: is it busy with it? (a bit that is only read is not)
};

void plain(Ops& out, const Ops& in) {                    // in, with every CNOT as H CZ H, so that a word lies between the gates in the list
    for (const Op& o : in) {
        if (o.kind != CX) { out.push_back(o); continue; }
        out.push_back({H, o.b, 0, 0});
        out.push_back({CZ, o.a, o.b, 0});
        out.push_back({H, o.b, 0, 0});
    }
}

struct Item { int other, first, count, at, time; };      // other: -1 for a CZ; its slots; its place in the list of ops; ns, or -1
struct Slot {                                            // an item on one of its wires
    int wire, item, last, next;                          // last, next: the slots before and after it on the wire, or -1
    Word word;                                           // before the item
    int from, to;                                        // the word's ops lie between these places of the list (from = -1: it has none)
    int free, left;                                      // ns: when the wire is free, before the word; from the item to the circuit's end
};

struct Step { int from, to, cut0, cut1; Ops a, b; };     // the ops [from, to) read as a, of which [cut0, cut1) becomes b

struct Region {
    int k = 0;
    int rows[WIRES];                                     // what every wire holds at the end, as a sum of the inputs
    vector<int> need;                                    // the parities that need a phase other than a half turn
    vector<char> half;                                   // it is +-pi/2, so a CZ can give it as well
    vector<std::pair<int, int>> edges;
    vector<int> time;                                    // of a CZ there
    int in[WIRES][2][2];                                 // ns of the word up to a wire's first gate: [with the phase of its input][gate in the X frame]
    int out[WIRES][2][2];                                // ns of the word after its last gate: [that gate in the X frame][with the phase of its output]
    int idle[WIRES][2];                                  // ns of the word on a wire without a gate: [with the phase]
    int free[WIRES], left[WIRES];                        // when the wire is free; from the end of its last word to the circuit's end
};
struct Move { int8_t kind, c, t, put; };                 // put: the phase of c's parity goes before the gate (bit 0), t's (bit 1)

// Best-first search for the network of a region that ends earliest.
struct Search {
    struct Node { u64 key; int t[WIRES]; int parent, next, last; int16_t gates; bool dead; Move move; };
    struct Entry {
        int bound; float sum; int gates, node;
        bool operator<(const Entry& o) const {           // std::push_heap keeps the largest first: the worst is the smallest
            if (bound != o.bound) return bound > o.bound;
            if (sum != o.sum) return sum > o.sum;
            if (gates != o.gates) return gates < o.gates;
            return node > o.node;
        }
    };
    static const int BITS = 17, TABLE = 1 << BITS;
    vector<Node> nodes;
    vector<Entry> open;
    vector<int> head, stamp;
    vector<u64> keys;
    vector<double> soft;
    int round = 0;
    i64 work = 0;
    u64 random = 88172645463325252ull;
    u64 next() { random ^= random << 13; random ^= random >> 7; random ^= random << 17; return random >> 16; }

    int k, m, sx, shortest;
    int of[1 << WIRES];
    const Region* g;

    Search() : head(TABLE), stamp(TABLE, 0), keys(TABLE), soft(4097) {
        for (int i = 0; i <= 4096; i++) soft[i] = std::nearbyint(std::exp(-i / SOFT) * GRAIN) / GRAIN;
    }
    double worth(int late) const {                       // what an end `late` ns after the circuit's end now (mostly before it) counts
        return late <= 0 ? late < -4096 ? 0 : soft[-late] : 1 + late / SOFT;
    }
    // key: k bits per wire for its row, one per phase, two per wire for its frame (0: no gate yet, 1: Z, 2: X)
    int row(u64 s, int w) const { return int(s >> (w * k)) & ((1 << k) - 1); }
    int frame(u64 s, int w) const { return int(s >> (k * k + m + 2 * w)) & 3; }
    bool done(u64 s, int i) const { return s >> (k * k + i) & 1; }

    int before(u64 s, int w, bool put, bool x) const {   // ns of the word up to the next gate, in the X frame or not
        int f = frame(s, w);
        if (f == 0) return g->in[w][put][x];
        if (f == 1) return x ? sx : 0;
        if (!x) return sx;
        if (!put) return 0;
        return g->half[of[row(s, w)]] ? sx : 2 * sx;
    }
    int after(u64 s, int w, bool put) const {
        int f = frame(s, w);
        return f == 0 ? g->idle[w][put] : g->out[w][f == 2][put];
    }
    bool finished(u64 s, int& put) const {               // are the rows right, and can the phases left go into the last words?
        put = 0;
        u64 have = s >> (k * k) & ((1ull << m) - 1);
        for (int w = 0; w < k; w++) {
            if (row(s, w) != g->rows[w]) return false;
            int i = of[g->rows[w]];
            if (i >= 0 && !(have >> i & 1)) { put |= 1 << w; have |= 1ull << i; }
        }
        return have == (1ull << m) - 1;
    }
    int bound(const Node& nd) const {                    // no network from here on ends earlier
        u64 s = nd.key, rest = ~(s >> (k * k)) & ((1ull << m) - 1);
        for (int w = 0; w < k; w++) {
            int i = of[row(s, w)];
            if (i >= 0) rest &= ~(1ull << i);
        }
        int gates = __builtin_popcountll(rest), out = 0; // each gate gives one missing parity or puts one row right
        for (int w = 0; w < k; w++) {
            int f = frame(s, w), want = g->rows[w];
            if (row(s, w) != want) {
                int i = of[want];
                if (!(i >= 0 && rest >> i & 1)) gates++;
                int c = f == 0 ? std::min(g->in[w][0][1], g->in[w][1][1]) : f == 1 ? sx : 0;
                out = std::max(out, nd.t[w] + c + shortest + std::min(g->out[w][1][0], g->out[w][1][1]) + g->left[w]);
            } else out = std::max(out, nd.t[w] + g->left[w]);
        }
        if (gates > 0) {
            int first = 1 << 28, tail = 1 << 28;
            for (auto [a, b] : g->edges) {
                first = std::min(first, std::max(nd.t[a], nd.t[b]));
                tail = std::min(tail, std::max(g->left[a], g->left[b]));
            }
            if (k <= 3 && nd.parent >= 0) first = nd.last;           // on three wires no two gates run side by side
            out = std::max(out, first + (k <= 3 ? gates : (gates + 1) / 2) * shortest + tail);
        }
        return out;
    }
    int* find(u64 key) {                                 // the nodes with this key
        size_t h = (key * 0x9E3779B97F4A7C15ull) >> (64 - BITS);
        while (stamp[h] == round && keys[h] != key) h = (h + 1) & (TABLE - 1);
        if (stamp[h] != round) { stamp[h] = round; keys[h] = key; head[h] = -1; }
        return &head[h];
    }

    // The network that ends first: before `end`, or then with a smaller sum than `sum`. gate: what a gate adds to the sum. loose: any network that
    // does not end later will do, more or less at random.
    bool run(const Region& region, int pulse, int budget, int most, double gate, bool loose, int& end, double sum, vector<Move>& out, int& last) {
        g = &region;
        k = g->k;
        m = int(g->need.size());
        sx = pulse;
        std::fill(of, of + (1 << k), -1);
        for (int i = 0; i < m; i++) of[g->need[i]] = i;
        shortest = *std::min_element(g->time.begin(), g->time.end());
        const int now = end;
        auto shake = [&] { return loose ? 1 + 0.4 * double(next() % 1024) / 1024 : 1; };
        nodes.clear();
        open.clear();
        round++;
        Node s{};
        for (int w = 0; w < k; w++) { s.key |= u64(1 << w) << (w * k); s.t[w] = g->free[w]; }
        s.parent = s.next = -1;
        nodes.push_back(s);
        *find(s.key) = 0;
        open.push_back({bound(s), 0, 0, 0});
        int found = -1, spent = 0;
        while (!open.empty()) {
            std::pop_heap(open.begin(), open.end());
            Entry e = open.back();
            open.pop_back();
            if (e.bound > end) break;
            if (e.bound == end && e.sum >= sum) continue;
            const Node nd = nodes[e.node];
            if (nd.dead) continue;
            int put;
            if (finished(nd.key, put)) {
                int ends = 0;
                double x = 0;
                for (int w = 0; w < k; w++) {
                    int t = nd.t[w] + after(nd.key, w, put >> w & 1) + g->left[w];
                    ends = std::max(ends, t);
                    x += worth(t - now);
                }
                x = x * shake() + gate * nd.gates;
                if (ends < end || (ends == end && x < sum - 1e-9)) { end = ends; sum = x; found = e.node; last = put; }
            }
            work++;
            if (++spent > budget || nodes.size() > TABLE / 2) break;
            if (nd.gates >= most) continue;
            for (size_t i = 0; i < g->edges.size(); i++)
                for (int kind = 0; kind < 3; kind++) {   // a CNOT each way, a CZ
                    int c = kind == 1 ? g->edges[i].second : g->edges[i].first, t = kind == 1 ? g->edges[i].first : g->edges[i].second;
                    int rc = row(nd.key, c), rt = row(nd.key, t), by_cz = -1;
                    if (kind == 2) {
                        by_cz = of[rc ^ rt];
                        if (by_cz < 0 || !g->half[by_cz] || done(nd.key, by_cz)) continue;
                    }
                    int pc = of[rc], pt = of[rt];
                    bool can_c = pc >= 0 && !done(nd.key, pc), can_t = pt >= 0 && !done(nd.key, pt), x = kind < 2;
                    for (int put2 = 0; put2 < 4; put2++) {
                        if ((put2 & 1 && !can_c) || (put2 & 2 && !can_t)) continue;
                        int cost_c = before(nd.key, c, put2 & 1, false), cost_t = before(nd.key, t, put2 >> 1 & 1, x);
                        if (!(put2 & 1) && can_c && before(nd.key, c, true, false) <= cost_c) continue;     // the phase is free here
                        if (!(put2 & 2) && can_t && before(nd.key, t, true, x) <= cost_t) continue;
                        Node nw = nd;
                        nw.t[c] = nw.t[t] = nw.last = std::max(nd.t[c] + cost_c, nd.t[t] + cost_t) + g->time[i];
                        if (put2 & 1) nw.key |= 1ull << (k * k + pc);
                        if (put2 & 2) nw.key |= 1ull << (k * k + pt);
                        if (by_cz >= 0) nw.key |= 1ull << (k * k + by_cz);
                        else nw.key ^= u64(rc) << (t * k);
                        nw.key &= ~(3ull << (k * k + m + 2 * c)) & ~(3ull << (k * k + m + 2 * t));
                        nw.key |= 1ull << (k * k + m + 2 * c) | (x ? 2ull : 1ull) << (k * k + m + 2 * t);
                        nw.parent = e.node;
                        nw.move = {int8_t(kind == 2 ? CZ : CX), int8_t(c), int8_t(t), int8_t(put2)};
                        nw.gates = int16_t(nd.gates + 1);
                        int low = std::max(e.bound, bound(nw));
                        if (low > end) continue;
                        int* first = find(nw.key);
                        bool worse = false;
                        for (int j = *first; j >= 0 && !worse; j = nodes[j].next) {
                            if (nodes[j].dead) continue;
                            bool le = true, ge = true;
                            for (int w = 0; w < k; w++) { le &= nodes[j].t[w] <= nw.t[w]; ge &= nodes[j].t[w] >= nw.t[w]; }
                            if (le) worse = true;
                            else if (ge) nodes[j].dead = true;
                        }
                        if (worse) continue;
                        double x2 = 0;
                        for (int w = 0; w < k; w++) x2 += worth(nw.t[w] + g->left[w] - now);
                        nw.next = *first;
                        *first = int(nodes.size());
                        open.push_back({low, float(x2 * shake() + gate * nw.gates), nw.gates, int(nodes.size())});
                        std::push_heap(open.begin(), open.end());
                        nodes.push_back(nw);
                    }
                }
        }
        if (found < 0) return false;
        out.clear();
        for (int i = found; nodes[i].parent >= 0; i = nodes[i].parent) out.push_back(nodes[i].move);
        std::reverse(out.begin(), out.end());
        return true;
    }
};

u64 mix(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct Options { int wires, gates, extra, budget, tries, sx, loose; double gate; };

struct Shortener {
    int n;                                               // wires: qubits, then bits
    Others others;
    Options opt;
    vector<int> cz;                                      // ns of a CZ on wires a and b: cz[a * n + b], or -1
    Ops ops;                                             // the circuit
    vector<Item> items;
    vector<Slot> slots;
    vector<Word> tail;                                   // after the last item of each wire
    vector<int> tail_from, tail_to, end_of;              // end_of: the wire's last slot
    vector<int> start, left;                             // per item: when it starts, and from there to the circuit's end
    int total = 0, critical = 0;                         // ns of the circuit; how many items lie on a slowest path
    vector<Step> steps;
    std::unordered_set<u64> failed;                      // groups that could not be improved
    Search search;
    i64 tried = 0, better = 0;
    u64 random = 88172645463325252ull;
    u64 next() { random ^= random << 13; random ^= random >> 7; random ^= random << 17; return random >> 16; }

    // ---------- the circuit ----------

    void read() {
        items.clear();
        slots.clear();
        tail.assign(n, Word());
        tail_from.assign(n, -1);
        tail_to.assign(n, -1);
        end_of.assign(n, -1);
        for (int at = 0; at < int(ops.size()); at++) {
            const Op& o = ops[at];
            if (o.kind == H || o.kind == RZ || o.kind == X) {
                Word& w = tail[o.a];
                if (o.kind == H) w.h();
                else if (o.kind == RZ) w.rz(o.angle);
                else w.flip(w.n);
                if (tail_from[o.a] < 0) tail_from[o.a] = at;
                tail_to[o.a] = at + 1;
                continue;
            }
            int i = int(items.size()), other = o.kind == OTHER ? o.b : -1, base = other < 0 ? 0 : others.starts[other];
            int count = other < 0 ? 2 : others.starts[other + 1] - base;
            items.push_back({other, int(slots.size()), count, at, other < 0 ? cz[o.a * n + o.b] : others.time[other]});
            for (int s = 0; s < count; s++) {
                int w = other < 0 ? s ? o.b : o.a : others.wires[base + s], me = int(slots.size());
                slots.push_back({w, i, end_of[w], -1, tail[w], tail_from[w], tail_to[w], 0, 0});
                if (end_of[w] >= 0) slots[end_of[w]].next = me;
                end_of[w] = me;
                tail[w] = Word();
                tail_from[w] = tail_to[w] = -1;
            }
        }
    }

    int cost(const Word& w, bool lone) const { return opt.sx * (w.n ? w.pulses() : lone && w.x); }

    void clock(bool lone = false) {                      // lone: count an X that stands alone (most find a pulse to join in the end, see absorb)
        const int m = int(items.size());
        start.assign(m, 0);
        left.assign(m, 0);
        vector<int> now(n, 0);
        for (int i = 0; i < m; i++) {
            const Item& it = items[i];
            const int base = it.other < 0 ? 0 : others.starts[it.other];
            for (int s = 0; s < it.count; s++) {
                Slot& sl = slots[it.first + s];
                sl.free = now[sl.wire];
                now[sl.wire] += cost(sl.word, lone);
                if (it.time >= 0) start[i] = std::max(start[i], now[sl.wire] + (it.other < 0 ? 0 : others.wait[base + s]));
            }
            if (it.time < 0) continue;
            for (int s = 0; s < it.count; s++)
                if (it.other < 0 || others.holds[base + s]) now[slots[it.first + s].wire] = start[i] + it.time;
        }
        total = 0;
        for (int w = 0; w < n; w++) total = std::max(total, now[w] + cost(tail[w], lone));
        for (int w = 0; w < n; w++) now[w] = cost(tail[w], lone);
        critical = 0;
        for (int i = m - 1; i >= 0; i--) {
            const Item& it = items[i];
            const int base = it.other < 0 ? 0 : others.starts[it.other];
            if (it.time >= 0) {
                int most = 0;
                for (int s = 0; s < it.count; s++)
                    if (it.other < 0 || others.holds[base + s]) most = std::max(most, now[slots[it.first + s].wire]);
                left[i] = most + it.time;
                critical += start[i] + left[i] >= total;
            }
            for (int s = 0; s < it.count; s++) {
                Slot& sl = slots[it.first + s];
                int& t = now[sl.wire];
                if (it.time >= 0) {
                    int need = left[i] + (it.other < 0 ? 0 : others.wait[base + s]);
                    t = it.other < 0 || others.holds[base + s] ? need : std::max(t, need);
                }
                sl.left = t;
                t += cost(sl.word, lone);
            }
        }
    }

    // ---------- one group ----------

    struct Wire {                                        // a wire of the group
        int wire, first, last;                           // its slots at both ends of the group
        bool x, one;                                     // its frame now; no H since its first gate
        bool late;                                       // the rotations before its first H slide to the end
        bool started, crossed;                           // for the second reading: was its first gate passed? an odd number of X's since then?
        double early, slid;                              // what slides to the start and to the end
        Word entry, leave;                               // the words before and after the group, in the group's frames
        u64 framed;                                      // the readings in which it is in the X frame now
        double sum;                                      // its rotations since the last H in the group
    };
    vector<Wire> group;
    vector<int> chosen;                                  // items
    vector<char> frames;                                 // of a chosen item: is its wire 0 (bit 0) or 1 (bit 1) in the X frame?
    vector<int> state, mark, place;                      // per wire: 1 in the group and open, -1 closed; valid if mark is the epoch; its place in the group
    int epoch = 0;
    int& at(int w) {
        if (mark[w] != epoch) { mark[w] = epoch; state[w] = 0; place[w] = -1; }
        return state[w];
    }

    // Reading r of a group has wire i in the X frame at its first gate if bit i of r is set; every H changes the frame. A set of readings is a u64.
    static u64 readings(int i) {
        static const u64 SETS[6] = {0xAAAAAAAAAAAAAAAAull, 0xCCCCCCCCCCCCCCCCull, 0xF0F0F0F0F0F0F0F0ull, 0xFF00FF00FF00FF00ull, 0xFFFF0000FFFF0000ull, 0xFFFFFFFF00000000ull};
        return SETS[i];
    }

    // Wire g passes word w. The readings for which that works: rotations in the X frame slide to an end of the group, but over no H.
    static u64 passes(Wire& g, const Word& w) {
        if (w.n > 2) return 0;
        g.sum = (w.x ? -g.sum : g.sum) + w.a[0];
        if (!w.n) return ~0ull;
        u64 ok = g.one || half(wrap(g.sum)) ? ~0ull : ~g.framed;
        if (w.n == 2) ok &= g.framed;                    // H rz H: a phase between two gates in the X frame
        else g.framed = ~g.framed;
        g.one = false;
        g.sum = w.a[w.n];
        return ok;
    }

    bool grow(int from, int wires, int gates) {
        epoch++;
        group.clear();
        chosen.clear();
        int open = 0;
        const int m = std::min(int(items.size()), from + REACH);
        bool slow = false;
        u64 alive = ~0ull;                               // the readings that work so far
        for (int j = from; j < m; j++) {
            const Item& it = items[j];
            bool touches = j == from;
            for (int s = 0; s < it.count; s++) touches |= at(slots[it.first + s].wire) != 0;
            if (!touches) continue;
            const Slot* s = &slots[it.first];
            u64 now = 0;
            Wire next_[2];
            if (it.other < 0) {
                int v[2] = {at(s[0].wire), at(s[1].wire)};
                if (v[0] >= 0 && v[1] >= 0 && int(group.size()) + !v[0] + !v[1] <= wires) {
                    now = alive;
                    int fresh = int(group.size());
                    for (int i = 0; i < 2; i++)
                        if (v[i]) {
                            next_[i] = group[place[s[i].wire]];
                            now &= passes(next_[i], s[i].word);
                            next_[i].last = it.first + i;
                        } else next_[i] = {s[i].wire, it.first + i, it.first + i, false, true, false, false, false, 0, 0, {}, {}, readings(fresh++), 0};
                    now &= ~(next_[0].framed & next_[1].framed);     // no gate has both wires in the X frame
                }
            }
            if (!now) {                                  // left out: nothing after it can be in the group
                for (int i = 0; i < it.count; i++) {
                    int& v = at(s[i].wire);
                    open -= v > 0;
                    v = -1;
                }
                if (!open) break;
                continue;
            }
            alive = now;
            for (int i = 0; i < 2; i++) {
                if (!at(s[i].wire)) {
                    place[s[i].wire] = int(group.size());
                    state[s[i].wire] = 1;
                    group.push_back(next_[i]);
                    open++;
                } else group[place[s[i].wire]] = next_[i];
            }
            chosen.push_back(j);
            slow |= start[j] + left[j] >= total;
            if (int(chosen.size()) == gates) break;
        }
        if (!slow || chosen.size() < 2) return false;
        const int k = int(group.size());
        alive &= k < 6 ? (1ull << (1 << k)) - 1 : ~0ull;
        for (int skip = int(next() % __builtin_popcountll(alive)); skip; skip--) alive &= alive - 1;
        const int reading = __builtin_ctzll(alive);
        for (int i = 0; i < k; i++) {
            Wire& g = group[i];
            g.x = reading >> i & 1;
            g.late = g.one && g.x && next() % 2;
            g.one = true;
        }
        frames.assign(chosen.size(), 0);                 // each wire's frame at every gate
        for (size_t c = 0; c < chosen.size(); c++)
            for (int e = 0; e < 2; e++) {
                const Slot& s = slots[items[chosen[c]].first + e];
                Wire& g = group[place[s.wire]];
                if (g.first != items[chosen[c]].first + e && s.word.n == 1) g.x = !g.x;
                frames[c] |= char(g.x << e);
            }
        return true;
    }

    double phase[1 << WIRES];                            // of every sum of inputs
    int rows[WIRES];
    bool odd[WIRES];
    Ops old, fresh;                                      // the group's ops, as it is and as it will be
    vector<Move> moves;

    void turn(int i, double t) {                         // a rotation on the group's wire i, in its frames
        if (t == 0) return;
        phase[rows[i]] += odd[i] ? -t : t;
        old.push_back({RZ, group[i].wire, 0, t});
    }
    void flip(int i) {
        odd[i] = !odd[i];
        old.push_back({X, group[i].wire, 0, 0});
    }

    // The word before slot s inside the group: g.x is the frame before it, x the one after it.
    void inside(int i, const Word& w, bool x) {
        Wire& g = group[i];
        auto slide = [&](double t) { (g.one && !g.late ? g.early : g.slid) += g.one && !g.late && g.crossed ? -t : t; };
        if (w.x) {
            g.crossed = !g.crossed;
            g.slid = -g.slid;
            if (g.x) turn(i, PI); else flip(i);
        }
        if (g.x) slide(w.a[0]); else turn(i, w.a[0]);
        if (!w.n) return;
        if (g.x && quarter(wrap(g.slid)) == 2) flip(i);  // half a turn is an X in the X frame
        g.slid = 0;
        g.one = false;
        if (w.n == 2) turn(i, w.a[1]);
        g.x = x;
        if (g.x) slide(w.a[w.n]); else turn(i, w.a[w.n]);
    }

    // One try: a group that starts at item `from`. True if the circuit changed.
    bool attempt(int from, int wires, int gates, bool loose) {
        if (!grow(from, wires, gates)) return false;
        tried++;
        const int k = int(group.size());

        // what the group does
        std::fill(phase, phase + (1 << k), 0.0);
        old.clear();
        for (int i = 0; i < k; i++) { rows[i] = 1 << i; odd[i] = false; }
        for (size_t c = 0; c < chosen.size(); c++) {
            const Slot* s = &slots[items[chosen[c]].first];
            int l[2];
            for (int e = 0; e < 2; e++) {
                l[e] = place[s[e].wire];
                Wire& g = group[l[e]];
                const bool x = frames[c] >> e & 1;
                if (g.started) { inside(l[e], s[e].word, x); continue; }
                g.started = g.one = true;
                g.x = x;
                g.entry = s[e].word;
                if (g.late) std::swap(g.slid, g.entry.a[g.entry.n]);
            }
            if (!frames[c]) {
                int a = l[0], b = l[1];
                phase[rows[a]] += odd[a] ? -PI / 2 : PI / 2;
                phase[rows[b]] += odd[b] ? -PI / 2 : PI / 2;
                phase[rows[a] ^ rows[b]] += odd[a] ^ odd[b] ? PI / 2 : -PI / 2;
                old.push_back({CZ, group[a].wire, group[b].wire, 0});
            } else {
                int t = l[frames[c] == 2], q = l[frames[c] != 2];
                rows[t] ^= rows[q];
                odd[t] ^= odd[q];
                old.push_back({CX, group[q].wire, group[t].wire, 0});
            }
        }
        Region g;
        g.k = k;
        Ops begin;
        int now = 0, ends[WIRES], first = 1 << 28, rest = 1 << 28;
        for (int i = 0; i < k; i++) {                    // the words at both ends: the rotations beside the group belong to it
            Wire& w = group[i];
            const Slot& a = slots[w.first];
            const Slot& b = slots[w.last];
            Word after = b.next < 0 ? tail[w.wire] : slots[b.next].word;
            bool x0 = false;
            for (size_t c = 0; c < chosen.size(); c++)
                if (chosen[c] == a.item) x0 = frames[c] >> (w.first - items[a.item].first) & 1;
            ends[i] = start[b.item] + items[b.item].time + cost(after, false);
            if (w.x && w.one && !w.late) {
                w.early += w.crossed != after.x ? -after.a[0] : after.a[0];
                after.a[0] = 0;
            }
            w.entry.rz(w.early);
            if (x0) w.entry.h();
            double& t = w.entry.a[w.entry.n];
            if (t != 0) {
                begin.push_back({RZ, w.wire, 0, t});
                phase[1 << i] += t;
                t = 0;
            }
            w.leave = Word();
            if (w.x) w.leave.h();
            w.leave.rz(w.slid);
            w.leave.add(after);
            if (w.leave.x) { flip(i); w.leave.x = false; }
            turn(i, w.leave.a[0]);
            w.leave.a[0] = 0;
            g.rows[i] = rows[i];
            g.free[i] = a.free;
            g.left[i] = b.next < 0 ? 0 : slots[b.next].left;
            ends[i] += g.left[i];
            now = std::max(now, ends[i]);
            first = std::min(first, g.free[i]);
            rest = std::min(rest, g.left[i]);
        }
        old.insert(old.begin(), begin.begin(), begin.end());

        // the goal
        double single[WIRES] = {0};
        for (int p = 1; p < 1 << k; p++) {
            phase[p] = wrap(phase[p]);
            if (quarter(phase[p]) != 2) continue;        // half a turn on a sum is half a turn on each of its inputs
            for (int i = 0; i < k; i++)
                if (p >> i & 1) single[i] += PI;
            phase[p] = 0;
        }
        for (int i = 0; i < k; i++) phase[1 << i] = wrap(phase[1 << i] + single[i]);
        for (int p = 1; p < 1 << k; p++)
            if (int q = quarter(phase[p]); q != 0 && q != 2) {
                g.need.push_back(p);
                g.half.push_back(q > 0);
            }
        if (k * k + int(g.need.size()) + 2 * k > 62) return false;
        for (int a = 0; a < k; a++)
            for (int b = a + 1; b < k; b++)
                if (int t = cz[group[a].wire * n + group[b].wire]; t >= 0) {
                    g.edges.push_back({a, b});
                    g.time.push_back(t);
                }
        u64 sign = mix(k);
        auto feed = [&](i64 x) { sign = mix(sign ^ u64(x)); };
        double sum = 0;
        for (int i = 0; i < k; i++) {
            const Wire& w = group[i];
            const double in = phase[1 << i], out = phase[rows[i]];
            for (int put = 0; put < 2; put++) {
                Word r = w.entry;
                if (put) r.rz(in);
                Word s = r;
                g.in[i][put][0] = opt.sx * r.pulses();
                r.h();
                g.in[i][put][1] = opt.sx * r.pulses();
                s.add(w.leave);
                g.idle[i][put] = opt.sx * s.pulses();
                for (int x = 0; x < 2; x++) {
                    Word o;
                    if (x) o.h();
                    if (put) o.rz(out);
                    o.add(w.leave);
                    g.out[i][x][put] = opt.sx * o.pulses();
                }
                feed(g.in[i][put][0] + 1000 * i64(g.in[i][put][1]) + 1000000 * i64(g.idle[i][put]));
                feed(g.out[i][0][put] + 1000 * i64(g.out[i][1][put]));
            }
            feed(g.free[i] - first);
            feed(g.left[i] - rest);
            feed(ends[i] - first - rest);
            feed(rows[i]);
            sum += search.worth(ends[i] - now);
        }
        for (size_t i = 0; i < g.need.size(); i++) feed(2 * g.need[i] + g.half[i]);
        feed(-1);
        for (size_t i = 0; i < g.edges.size(); i++) feed((8 * g.edges[i].first + g.edges[i].second) * 100000 + g.time[i]);
        feed(chosen.size());
        if (!loose && failed.count(sign)) return false;

        // the search
        sum += opt.gate * double(chosen.size());
        int end = now, put_last = 0;
        if (loose) sum = 1.2 * sum + 0.05;
        if (!search.run(g, opt.sx, opt.budget, int(chosen.size()) + opt.extra, opt.gate, loose, end, sum, moves, put_last)) {
            if (!loose) failed.insert(sign);
            return false;
        }
        better += end < now;

        // the new network
        fresh.clear();
        int held[WIRES];
        for (int i = 0; i < k; i++) {
            held[i] = 1 << i;
            if (quarter(phase[1 << i]) == 2) { fresh.push_back({RZ, group[i].wire, 0, PI}); phase[1 << i] = 0; }
        }
        auto put = [&](int i) { fresh.push_back({RZ, group[i].wire, 0, phase[held[i]]}); phase[held[i]] = 0; };
        for (const Move& mv : moves) {
            if (mv.put & 1) put(mv.c);
            if (mv.put & 2) put(mv.t);
            fresh.push_back({mv.kind, group[mv.c].wire, group[mv.t].wire, 0});
            if (mv.kind == CX) { held[mv.t] ^= held[mv.c]; continue; }
            double& p = phase[held[mv.c] ^ held[mv.t]];  // a CZ is -pi/2 on the sum and pi/2 on both, up to half turns
            double t = quarter(p) == 3 ? wrap(-PI / 2) : PI / 2;
            p = 0;
            fresh.push_back({RZ, group[mv.c].wire, 0, t});
            fresh.push_back({RZ, group[mv.t].wire, 0, t});
        }
        for (int i = 0; i < k; i++) if (put_last >> i & 1) put(i);
        for (int i = 0; i < k; i++) if (odd[i]) fresh.push_back({X, group[i].wire, 0, 0});
        splice();
        return true;
    }

    // The group's new ops in place of the old ones: first what does not depend on the group, then the group, then what does.
    void splice() {
        int from = int(ops.size()), to = 0;
        for (const Wire& g : group) {
            const Slot& a = slots[g.first];
            const Slot& b = slots[g.last];
            const int next_from = b.next < 0 ? tail_from[g.wire] : slots[b.next].from, next_to = b.next < 0 ? tail_to[g.wire] : slots[b.next].to;
            from = std::min(from, a.from < 0 ? items[a.item].at : a.from);
            to = std::max(to, next_from < 0 ? items[b.item].at + 1 : next_to);
        }
        Step step{from, to, 0, 0, {}, fresh};
        Ops after;
        epoch++;                                         // state: -1 once something after the group is on the wire
        size_t c = 0;
        for (int i = 0; i < int(group.size()); i++) { at(group[i].wire); place[group[i].wire] = i; }
        for (int p = from; p < to; p++) {
            const Op& o = ops[p];
            if (o.kind == H || o.kind == RZ || o.kind == X) {
                const int l = at(o.a) || place[o.a] >= 0 ? place[o.a] : -1;
                if (l >= 0) {
                    const Slot& a = slots[group[l].first];
                    const Slot& b = slots[group[l].last];
                    const int next_to = b.next < 0 ? tail_to[o.a] : slots[b.next].to;
                    const int begin = a.from < 0 ? items[a.item].at : a.from, end = std::max(next_to, items[b.item].at + 1);
                    if (p >= begin && p < end) continue; // written anew
                }
                (at(o.a) < 0 ? after : step.a).push_back(o);
                continue;
            }
            if (c < chosen.size() && items[chosen[c]].at == p) {
                for (int e = 0; e < 2; e++) {
                    const Slot& s = slots[items[chosen[c]].first + e];
                    if (group[place[s.wire]].last == items[chosen[c]].first + e) state[s.wire] = -1;
                }
                c++;
                continue;
            }
            const int base = o.kind == OTHER ? others.starts[o.b] : 0, count = o.kind == OTHER ? others.starts[o.b + 1] - base : 2;
            bool later = false;
            auto wire = [&](int s) { return o.kind == OTHER ? others.wires[base + s] : s ? o.b : o.a; };
            for (int s = 0; s < count; s++) later |= at(wire(s)) < 0;
            if (later) for (int s = 0; s < count; s++) at(wire(s)) = -1;
            (later ? after : step.a).push_back(o);
        }
        for (const Wire& g : group) g.entry.write(step.a, g.wire);
        step.cut0 = int(step.a.size());
        step.a.insert(step.a.end(), old.begin(), old.end());
        step.cut1 = int(step.a.size());
        for (const Wire& g : group) g.leave.write(step.a, g.wire);
        step.a.insert(step.a.end(), after.begin(), after.end());
        Ops all(ops.begin(), ops.begin() + from);
        all.insert(all.end(), step.a.begin(), step.a.begin() + step.cut0);
        plain(all, fresh);
        all.insert(all.end(), step.a.begin() + step.cut1, step.a.end());
        all.insert(all.end(), ops.begin() + to, ops.end());
        ops.swap(all);
        steps.push_back(std::move(step));
        read();
        clock();
    }

    // Another order of the circuit. A stretch of a wire goes from one word with an H or X to the next, or to one of the others; its CZs commute. The
    // items go one after the other, first the one that can start first, among equals the one with the longest rest behind it, more or less (noise: ns).
    void reorder(double noise) {
        const int m = int(items.size());
        vector<int> stretch(slots.size()), lead, waits(m, 0), free(n, 0), current(n, -1);
        vector<vector<int>> members;                     // of a stretch: its items
        vector<int> before, after;                       // the stretches beside it on the wire, or -1
        vector<Ops> words;                               // its ops on the wire alone
        for (int i = 0; i < m; i++)
            for (int k = items[i].first; k < items[i].first + items[i].count; k++) {
                const Slot& s = slots[k];
                const bool alone = items[i].other >= 0;
                int& c = current[s.wire];
                if (c < 0 || alone || s.word.n || s.word.x || items[members[c].back()].other >= 0) {
                    const int now = int(members.size());
                    if (c >= 0) after[c] = now;
                    members.push_back({});
                    before.push_back(c);
                    after.push_back(-1);
                    lead.push_back(cost(s.word, false));
                    words.push_back({});
                    c = now;
                }
                stretch[k] = c;
                members[c].push_back(i);
                for (int p = s.from; p >= 0 && p < s.to; p++)
                    if (ops[p].kind != CZ && ops[p].kind != OTHER && ops[p].a == s.wire) words[c].push_back(ops[p]);
            }
        vector<int> open(members.size());
        for (size_t c = 0; c < members.size(); c++) open[c] = int(members[c].size());
        for (int i = 0; i < m; i++)
            for (int k = items[i].first; k < items[i].first + items[i].count; k++) waits[i] += before[stretch[k]] >= 0;
        vector<double> rest(m, 0);
        for (int i = m - 1; i >= 0; i--) {
            int most = 0;
            for (int k = items[i].first; k < items[i].first + items[i].count; k++)
                if (int c = after[stretch[k]]; c >= 0)
                    for (int j : members[c]) most = std::max(most, int(rest[j]) + lead[c]);
            rest[i] = most + std::max(items[i].time, 0);
        }
        for (double& r : rest) r += noise * double(next() % 1024) / 1024;
        vector<int> ready;
        for (int i = 0; i < m; i++) if (!waits[i]) ready.push_back(i);
        Step step{0, int(ops.size()), 0, 0, {}, {}};
        vector<char> begun(members.size(), 0);
        while (!ready.empty()) {
            int best = -1, soon = 0;
            for (int r = 0; r < int(ready.size()); r++) {
                const Item& it = items[ready[r]];
                const int base = it.other < 0 ? 0 : others.starts[it.other];
                int t = 0;
                if (it.time >= 0)
                    for (int s = 0; s < it.count; s++) {
                        const int k = it.first + s, c = stretch[k];
                        t = std::max(t, free[slots[k].wire] + (begun[c] ? 0 : lead[c]) + (it.other < 0 ? 0 : others.wait[base + s]));
                    }
                if (best < 0 || t < soon || (t == soon && rest[ready[r]] > rest[ready[best]])) { best = r; soon = t; }
            }
            const int i = ready[best];
            ready[best] = ready.back();
            ready.pop_back();
            const Item& it = items[i];
            const int base = it.other < 0 ? 0 : others.starts[it.other];
            for (int s = 0; s < it.count; s++) {
                const int k = it.first + s, c = stretch[k], w = slots[k].wire;
                if (!begun[c]) {
                    begun[c] = 1;
                    free[w] += lead[c];
                    step.a.insert(step.a.end(), words[c].begin(), words[c].end());
                }
                if (it.time >= 0 && (it.other < 0 || others.holds[base + s])) free[w] = soon + it.time;
                if (!--open[c] && after[c] >= 0)
                    for (int j : members[after[c]]) if (!--waits[j]) ready.push_back(j);
            }
            step.a.push_back(ops[it.at]);
        }
        for (int w = 0; w < n; w++)
            for (int p = tail_from[w]; p >= 0 && p < tail_to[w]; p++)
                if (ops[p].kind != CZ && ops[p].kind != OTHER && ops[p].a == w) step.a.push_back(ops[p]);
        step.cut0 = step.cut1 = int(step.a.size());
        ops = step.a;
        steps.push_back(std::move(step));
        read();
        clock();
    }

    // ---------- the whole circuit ----------

    void descend(int tries) {                            // until `tries` groups in a row give no better circuit
        vector<int> starts;
        auto list = [&] {
            starts.clear();
            for (int i = 0; i < int(items.size()); i++)
                if (items[i].other < 0 && start[i] + left[i] >= total - NEAR) starts.push_back(i);
        };
        list();
        int low = total, few = critical;
        for (int since = 0; since < tries && !starts.empty(); since++) {
            int from = starts[next() % starts.size()], wires = 2 + int(next() % (opt.wires - 1)), gates = 2 + int(next() % (opt.gates - 1));
            if (!attempt(from, wires, gates, int(next() % 100) < opt.loose)) continue;
            list();
            if (total < low || (total == low && critical < few)) { low = total; few = critical; since = 0; }
        }
    }

    void again(int rounds, int tries) {                  // the same from other orders of the circuit, each kept if it is no worse
        for (int r = 0; r < rounds; r++) {
            const Ops kept = ops;
            const size_t before = steps.size();
            const int end = total, few = critical;
            reorder(r % 3 == 0 ? 30 : r % 3 == 1 ? 100 : 300);
            if (total <= end + 40) descend(tries);
            if (total < end || (total == end && critical <= few)) continue;
            steps.resize(before);
            ops = kept;
            read();
            clock();
        }
    }

    Ops write() {                                        // every word with at most two H's, right before the next gate
        Ops out;
        auto put = [&](Word& w, int wire) {
            if (w.n > 2) w.shrink();
            w.write(out, wire);
        };
        for (const Item& it : items) {
            for (int s = 0; s < it.count; s++) put(slots[it.first + s].word, slots[it.first + s].wire);
            out.push_back(ops[it.at]);
        }
        for (int w = 0; w < n; w++) put(tail[w], w);
        return out;
    }

    // An X that stands alone needs a pulse of its own. It goes through CZs, which leaves a Z on their other wire, until it meets a word with a pulse.
    void absorb() {
        auto partner = [&](int s) -> Slot& { const Item& it = items[slots[s].item]; return slots[it.first + (s == it.first)]; };
        auto gate = [&](int s) { return s >= 0 && items[slots[s].item].other < 0; };
        for (int w = 0; w < n; w++) {
            vector<int> on;                              // the wire's slots, then -1 for its tail
            for (int s = end_of[w]; s >= 0; s = slots[s].last) on.push_back(s);
            std::reverse(on.begin(), on.end());
            on.push_back(-1);
            auto word = [&](int i) -> Word& { return on[i] < 0 ? tail[w] : slots[on[i]].word; };
            for (int i = 0; i < int(on.size()); i++) {
                if (!word(i).x || word(i).n) continue;
                int j = i;                               // forwards
                while (gate(on[j]) && !(j > i && (word(j).n || word(j).x))) j++;
                if (j > i && (word(j).n || word(j).x)) {
                    for (int q = i; q < j; q++) {        // X rz(a) = rz(-a) X
                        word(q).x = false;
                        word(q).a[0] = wrap(-word(q).a[0]);
                        partner(on[q]).word.rz(PI);
                        word(q + 1).x = !word(q + 1).x;
                    }
                    continue;
                }
                j = i;                                   // backwards
                while (j > 0 && gate(on[j - 1]) && !(j < i && (word(j).n || word(j).x))) j--;
                if (j < i && (word(j).n || word(j).x)) {
                    for (int q = i; q > j; q--) {
                        word(q).x = false;
                        partner(on[q - 1]).word.rz(PI);
                        word(q - 1).flip(word(q - 1).n);
                    }
                }
            }
        }
    }
};

struct Result { vector<Step> steps; Ops end; };

}  // namespace

// kind, a, b and angle per op; `starts`/`wires` describe the others, with their time, the wait before them on each wire and whether they keep it busy;
// pairs: a, b and ns of every CZ the device has. info: ns before and after, the number of steps, of ops in all lists and of those in the last one, and
// counts for the curious: groups tried, groups that made the circuit shorter, and states of the search.
API void* critical_new(int n, int size, const int* ints, const double* angles, int others, const int* starts, const int* wires, const int* time,
                       const int* wait, const int* holds, int pairs, const int* pair, int sx, int width, int gates, int extra, int budget, int tries,
                       int loose, int rounds, double gate, int seed, int* info) {
    Shortener s;
    s.n = n;
    s.others.starts.assign(starts, starts + others + 1);
    s.others.wires.assign(wires, wires + starts[others]);
    s.others.time.assign(time, time + others);
    s.others.wait.assign(wait, wait + starts[others]);
    s.others.holds.assign(holds, holds + starts[others]);
    s.opt = {std::min(width, WIRES), gates, extra, budget, tries, sx, loose, gate};
    s.cz.assign(size_t(n) * n, -1);
    for (int i = 0; i < pairs; i++) s.cz[pair[3 * i] * n + pair[3 * i + 1]] = s.cz[pair[3 * i + 1] * n + pair[3 * i]] = pair[3 * i + 2];
    s.state.assign(n, 0);
    s.place.assign(n, -1);
    s.mark.assign(n, 0);
    s.random ^= mix(u64(seed) + 1);
    s.search.random ^= mix(u64(seed) + 2);
    Ops given(size);
    for (int i = 0; i < size; i++) given[i] = {ints[3 * i], ints[3 * i + 1], ints[3 * i + 2], angles[i]};
    plain(s.ops, given);
    s.read();
    s.clock(true);
    info[0] = s.total;
    s.clock();
    s.descend(tries);
    s.again(rounds, tries);
    s.absorb();
    s.clock(true);
    Result* r = new Result{std::move(s.steps), s.write()};
    size_t all = r->end.size();
    for (const Step& step : r->steps) all += step.a.size() + step.b.size();
    info[1] = s.total;
    info[2] = int(r->steps.size());
    info[3] = int(all);
    info[4] = int(r->end.size());
    info[5] = int(s.tried);
    info[6] = int(s.better);
    info[7] = int(s.search.work / 1000);
    return r;
}

// Per step from, to, cut0, cut1 and the sizes of a and b; then all lists one after the other: a and b of every step, and the circuit at the end.
API void critical_get(void* p, int* sizes, int* ints, double* angles) {
    const Result& r = *static_cast<Result*>(p);
    auto put = [&](const Ops& ops) {
        for (const Op& o : ops) {
            *ints++ = o.kind;
            *ints++ = o.a;
            *ints++ = o.b;
            *angles++ = o.angle;
        }
    };
    for (const Step& s : r.steps) {
        for (int x : {s.from, s.to, s.cut0, s.cut1, int(s.a.size()), int(s.b.size())}) *sizes++ = x;
        put(s.a);
        put(s.b);
    }
    put(r.end);
}

API void critical_free(void* p) { delete static_cast<Result*>(p); }
