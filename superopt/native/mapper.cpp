// Mapping a circuit to the couplers: SABRE (Li, Ding, Xie, ASPLOS 2019: swaps chosen by the distance of the
// front gates and of the next ones, layouts refined by routing back and forth), scored by the scheduled time
// of the routed circuit instead of its number of swaps. Called from mapper.py, which describes the circuit,
// builds the routed one from what this file returns, and checks it.
//
// Everything is integer arithmetic or plain double sums with its own random numbers, so a seed gives the
// same mapping on every machine (compiled with -ffp-contract=off).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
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

// How an op is scheduled, as in mapping_search.routed_time.
enum Kind { PLAIN, FREE, CX, CZ, SWAP, CONDITIONAL, RESET };

struct Op {
    int kind;
    i64 ps;                             // duration; for a conditional, of its longest branch
    vector<int> q, c;                   // virtual qubits and bits
    bool pair;                          // must act on a coupler
};

struct Random {                         // splitmix64
    u64 x;
    u64 next() {
        u64 z = (x += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)((next() >> 32) * (u64)n >> 32); }
};

struct Circuit {                        // ops in one direction: how many ops each waits for, and who follows
    vector<int> waits;
    vector<vector<int>> next;
};

struct Routed {
    i64 time;
    int swaps;
    vector<int> initial, final, steps;  // virtual -> physical; steps: an op's number, or -1 - coupler for a swap
};

struct Mapper {
    int n = 0, bits = 0, virt = 0;
    i64 sx = 0, feed = 0;
    vector<std::pair<int, int>> edges;
    vector<i64> cz;                     // per coupler
    vector<vector<std::pair<int, int>>> near;             // qubit -> (neighbour, coupler)
    vector<int> dist, coupler;          // n x n
    vector<Op> ops;
    Circuit way[2];                     // forwards, backwards
    vector<i64> tail;                   // per op: the least time (ps) from its end to the circuit's
    i64 cutoff = 0;                     // a recorded routing stops once it cannot end by then
    vector<Routed> found;
    double ahead = 0.5, decay = 0.001;
    int window = 20;

    // state of one routing
    vector<int> at, holds;              // virtual -> physical and back
    vector<int> waits, ready, front, slot;
    vector<i64> free_q, free_c;
    vector<char> used;
    vector<double> tired;
    vector<int> steps, dirty;           // dirty: qubits with something in slot or ext
    vector<vector<int>> ext;            // physical -> partners' virtual qubits in the next gates
    vector<int> stamp;
    int stamps = 0;

    void link(Circuit& w, bool back) {
        int m = (int)ops.size();
        w.waits.assign(m, 0);
        w.next.assign(m, {});
        vector<int> lq(virt, -1), lc(bits, -1);
        for (int k = 0; k < m; k++) {
            int i = back ? m - 1 - k : k;
            auto after = [&](int& last) {
                if (last >= 0 && (w.next[last].empty() || w.next[last].back() != i)) {
                    w.next[last].push_back(i);
                    w.waits[i]++;
                }
                last = i;
            };
            for (int q : ops[i].q) after(lq[q]);
            for (int c : ops[i].c) after(lc[c]);
        }
    }

    void swap_time(int e) {
        int a = edges[e].first, b = edges[e].second;
        free_q[a] = free_q[b] = std::max(free_q[a], free_q[b]) + 3 * cz[e] + 4 * sx;
        used[a] = used[b] = 1;
    }

    // Moves the clocks of its wires; returns a time it ends at or after.
    i64 op_time(const Op& op) {
        if (op.kind == FREE) return 0;
        if (op.kind == CX || op.kind == CZ || op.kind == SWAP) {
            int a = at[op.q[0]], b = at[op.q[1]];
            int e = coupler[a * n + b];
            if (op.kind == SWAP) { swap_time(e); return free_q[a]; }
            i64 side = op.kind == CX ? sx : 0;
            i64 end = std::max(free_q[a], free_q[b] + side) + cz[e];
            free_q[a] = end; free_q[b] = end + side;
            used[a] = used[b] = 1;
            return end;
        }
        bool cond = op.kind == CONDITIONAL;
        i64 t = 0;
        for (int q : op.q) t = std::max(t, free_q[at[q]]);
        for (int c : op.c) t = std::max(t, free_c[c] + (cond ? feed : 0));
        if (!(op.kind == RESET && !used[at[op.q[0]]])) t += op.ps;
        for (int q : op.q) { free_q[at[q]] = t; used[at[q]] = 1; }
        if (!cond) for (int c : op.c) free_c[c] = t;
        return t;
    }

    void set_tail() {
        i64 least = *std::min_element(cz.begin(), cz.end());
        auto ps = [&](const Op& op) { return op.kind == CX || op.kind == CZ ? least : op.kind == SWAP ? 3 * least : op.kind == RESET ? 0 : op.ps; };
        tail.assign(ops.size(), 0);
        for (int i = (int)ops.size() - 1; i >= 0; i--)
            for (int j : way[0].next[i]) tail[i] = std::max(tail[i], ps(ops[j]) + tail[j]);
    }

    // Route from the layout in at/holds, which becomes the final one. record: keep the steps and the time.
    // Returns the number of swaps, or -1 when it would end after `cutoff`.
    int route(const Circuit& w, Random& rng, bool record) {
        int swaps = 0;
        waits = w.waits;
        ready.clear(); front.clear();
        steps.clear();
        if (record) {
            std::fill(free_q.begin(), free_q.end(), 0);
            std::fill(free_c.begin(), free_c.end(), 0);
            std::fill(used.begin(), used.end(), 0);
        }
        std::fill(tired.begin(), tired.end(), 1.0);
        for (int p = 0; p < n; p++) { ext[p].clear(); slot[p] = -1; }     // slot: qubit -> the partner of its front gate
        dirty.clear();
        for (int i = 0; i < (int)ops.size(); i++) if (!waits[i]) ready.push_back(i);
        vector<int> cand;
        int since = 0, stuck = 0;
        for (;;) {
            bool ran = false;
            for (size_t k = 0; k < ready.size(); k++) {          // everything that can run now
                int i = ready[k];
                const Op& op = ops[i];
                if (op.pair && dist[at[op.q[0]] * n + at[op.q[1]]] != 1) {
                    front.push_back(i);
                    continue;
                }
                ran = true;
                if (record) { steps.push_back(i); if (op_time(op) + tail[i] > cutoff) return -1; }
                for (int j : w.next[i]) if (!--waits[j]) ready.push_back(j);
            }
            ready.clear();
            if (front.empty()) return swaps;
            if (ran || since == 5) { std::fill(tired.begin(), tired.end(), 1.0); since = 0; }
            if (ran) stuck = 0;
            // the gates after the front ones
            for (int p : dirty) { ext[p].clear(); slot[p] = -1; }
            dirty.clear();
            for (int i : front) {
                int a = at[ops[i].q[0]], b = at[ops[i].q[1]];
                slot[a] = b; slot[b] = a;
                dirty.push_back(a); dirty.push_back(b);
            }
            if (ran || !have_next) gather(w);
            for (int i : later) {
                int a = at[ops[i].q[0]], b = at[ops[i].q[1]];
                ext[a].push_back(b); ext[b].push_back(a);
                dirty.push_back(a); dirty.push_back(b);
            }
            double weight = later.empty() ? 0 : ahead * front.size() / later.size();
            // the best swap on a qubit of a front gate
            double best = 1e300;
            cand.clear();
            int now = ++stamps;
            for (int i : front) for (int v : ops[i].q) for (auto& nb : near[at[v]]) {
                int e = nb.second;
                if (stamp[e] == now) continue;
                stamp[e] = now;
                int a = edges[e].first, b = edges[e].second;
                const int *da = &dist[a * n], *db = &dist[b * n];
                int d = 0, x = 0;
                if (slot[a] >= 0 && slot[a] != b) d += db[slot[a]] - da[slot[a]];
                if (slot[b] >= 0 && slot[b] != a) d += da[slot[b]] - db[slot[b]];
                for (int p : ext[a]) if (p != b) x += db[p] - da[p];
                for (int p : ext[b]) if (p != a) x += da[p] - db[p];
                double s = d + weight * x + late * (record ? (double)std::max(free_q[a], free_q[b]) : 0.0);
                s += (std::max(tired[a], tired[b]) - 1.0) * front.size();
                if (s < best - 1e-9) { best = s; cand.clear(); }
                if (s <= best + 1e-9) cand.push_back(e);
            }
            int e = cand[cand.size() == 1 ? 0 : rng.below((int)cand.size())];
            if (++stuck > 4 * n) {                       // going round in circles: bring the closest pair together
                int i = front[0];
                for (int j : front)
                    if (dist[at[ops[j].q[0]] * n + at[ops[j].q[1]]] < dist[at[ops[i].q[0]] * n + at[ops[i].q[1]]]) i = j;
                int a = at[ops[i].q[0]], b = at[ops[i].q[1]];
                for (auto& nb : near[a]) if (dist[nb.first * n + b] < dist[a * n + b]) { e = nb.second; break; }
            }
            int a = edges[e].first, b = edges[e].second;
            std::swap(holds[a], holds[b]);
            at[holds[a]] = a; at[holds[b]] = b;
            tired[a] += decay; tired[b] += decay;
            since++;
            swaps++;
            if (record) { steps.push_back(-1 - e); swap_time(e); }
            ready.swap(front);
            std::sort(ready.begin(), ready.end());
        }
    }

    vector<int> later;                  // up to `window` two-qubit gates after the front
    bool have_next = false;
    double late = 0;
    vector<int> seen, down;
    int visits = 0;

    void gather(const Circuit& w) {
        later.clear();
        have_next = true;
        vector<int>& queue = down;
        queue.assign(front.begin(), front.end());
        int now = ++visits;
        for (size_t k = 0; k < queue.size() && (int)later.size() < window; k++)
            for (int j : w.next[queue[k]]) {
                if (seen[j] == now) continue;
                seen[j] = now;
                queue.push_back(j);
                if (ops[j].pair && (int)later.size() < window) later.push_back(j);
            }
    }

    void start(Random& rng, int spread) {
        // a random layout: over the whole device, or over a random connected patch around a random qubit
        vector<int> place;
        if (spread) {
            for (int p = 0; p < n; p++) place.push_back(p);
        } else {
            vector<char> in(n, 0);
            vector<int> edge = {rng.below(n)};
            in[edge[0]] = 1;
            while (!edge.empty() && (int)place.size() < virt) {
                int k = rng.below((int)std::min<size_t>(edge.size(), 3)), p = edge[k];
                edge.erase(edge.begin() + k);
                place.push_back(p);
                for (auto& nb : near[p]) if (!in[nb.first]) { in[nb.first] = 1; edge.push_back(nb.first); }
            }
            int m = (int)place.size();
            for (int i = m - 1; i > 0; i--) std::swap(place[i], place[rng.below(i + 1)]);
            vector<char> taken(n, 0);
            for (int p : place) taken[p] = 1;
            for (int p = 0; p < n; p++) if (!taken[p]) place.push_back(p);
        }
        if (spread) for (int i = n - 1; i > 0; i--) std::swap(place[i], place[rng.below(i + 1)]);
        at = place;
        for (int v = 0; v < n; v++) holds[at[v]] = v;
    }

    void keep(Routed&& r, int most) {
        for (auto& f : found) if (f.time == r.time && f.swaps == r.swaps) return;
        auto less = [](const Routed& a, const Routed& b) { return a.time != b.time ? a.time < b.time : a.swaps < b.swaps; };
        found.insert(std::upper_bound(found.begin(), found.end(), r, less), std::move(r));
        if ((int)found.size() > most) found.pop_back();
    }
};

}  // namespace

API void* mapper_new(int n, const int* pairs, const i64* cz, int m, i64 sx, i64 feed) {
    Mapper* h = new Mapper();
    h->n = n; h->sx = sx; h->feed = feed;
    h->near.resize(n);
    h->coupler.assign(n * n, -1);
    for (int e = 0; e < m; e++) {
        int a = pairs[2 * e], b = pairs[2 * e + 1];
        h->edges.push_back({a, b});
        h->cz.push_back(cz[e]);
        h->near[a].push_back({b, e}); h->near[b].push_back({a, e});
        h->coupler[a * n + b] = h->coupler[b * n + a] = e;
    }
    h->dist.assign(n * n, 1 << 20);
    for (int s = 0; s < n; s++) {
        vector<int> q = {s};
        h->dist[s * n + s] = 0;
        for (size_t k = 0; k < q.size(); k++)
            for (auto& nb : h->near[q[k]])
                if (h->dist[s * n + nb.first] == 1 << 20) {
                    h->dist[s * n + nb.first] = h->dist[s * n + q[k]] + 1;
                    q.push_back(nb.first);
                }
    }
    h->holds.resize(n); h->slot.resize(n); h->tired.resize(n); h->ext.resize(n);
    h->free_q.resize(n); h->used.resize(n);
    h->stamp.assign(m, 0);
    return h;
}
API void mapper_free(void* h) { delete (Mapper*)h; }

// ops: per op (kind, number of qubits, number of bits, pair), its wires in `wires`, its duration in ps.
// Returns 0 if some qubits of the device cannot be reached from others.
API int mapper_circuit(void* handle, int virt, int bits, const int* ops, const int* wires, const i64* ps, int m) {
    Mapper* h = (Mapper*)handle;
    for (int d : h->dist) if (d == 1 << 20) return 0;
    h->virt = virt; h->bits = bits;
    h->ops.clear();
    for (int i = 0; i < m; i++, ops += 4) {
        Op op;
        op.kind = ops[0]; op.pair = ops[3] != 0; op.ps = ps[i];
        op.q.assign(wires, wires + ops[1]); wires += ops[1];
        op.c.assign(wires, wires + ops[2]); wires += ops[2];
        h->ops.push_back(op);
    }
    h->free_c.assign(bits + 1, 0);
    h->seen.assign(m + 1, 0); h->visits = 0;
    h->link(h->way[0], false);
    h->link(h->way[1], true);
    h->set_tail();
    h->found.clear();
    return 1;
}

// `tries` layouts, each refined by `rounds` routings forwards and backwards and routed `finals` times; the
// `most` fastest different results are kept. Returns their number.
API int mapper_search(void* handle, u64 seed, int tries, int rounds, int finals, int most, const double* options) {
    Mapper* h = (Mapper*)handle;
    h->ahead = options[0]; h->window = (int)options[1]; h->decay = options[2]; h->late = options[3];
    int spread = (int)options[4];
    h->found.clear();
    for (int t = 0; t < tries; t++) {
        Random rng = {seed * 1000003ull + (u64)t * 0x2545f4914f6cdd1dull};
        rng.next();
        h->start(rng, spread);
        for (int r = 0; r < rounds; r++)
            for (int back = 0; back < 2; back++) { h->have_next = false; h->route(h->way[back], rng, false); }
        vector<int> at = h->at, holds = h->holds;
        for (int f = 0; f < finals; f++) {
            h->at = at; h->holds = holds; h->have_next = false;
            h->cutoff = (int)h->found.size() == most ? h->found.back().time : INT64_MAX / 2;
            Random own = {rng.x + (u64)(f + 1) * 0x9fb21c651e98df25ull};
            int swaps = h->route(h->way[0], own, true);
            if (swaps < 0) continue;
            i64 end = 0;
            for (i64 x : h->free_q) end = std::max(end, x);
            for (i64 x : h->free_c) end = std::max(end, x);
            if ((int)h->found.size() == most && std::make_pair(end, swaps) >= std::make_pair(h->found.back().time, h->found.back().swaps)) continue;
            Routed r;
            r.time = end; r.swaps = swaps; r.initial = at; r.final = h->at; r.steps = h->steps;
            h->keep(std::move(r), most);
        }
    }
    return (int)h->found.size();
}

// out: time, number of swaps, number of steps
API void mapper_size(void* handle, int k, i64* out) {
    const Routed& r = ((Mapper*)handle)->found[k];
    out[0] = r.time; out[1] = r.swaps; out[2] = (i64)r.steps.size();
}
API void mapper_result(void* handle, int k, int* initial, int* final, int* steps) {
    const Routed& r = ((Mapper*)handle)->found[k];
    std::copy(r.initial.begin(), r.initial.end(), initial);
    std::copy(r.final.begin(), r.final.end(), final);
    std::copy(r.steps.begin(), r.steps.end(), steps);
}
