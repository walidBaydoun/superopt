// One pass of the search mode (search_rewrite.py) with one state, one child and a local beam of one, the
// setting of the joint search. It follows the Python code step by step (SearchRewriter._pass, _expand,
// _reopen, _local_search, _moves) and gives the same rewrites in the same order; the Python code stays the
// reference and is used where no compiler is found. Rules, proofs and the replay on the circuit are not
// here: the rules for a set of instructions on local wires (a shape) are asked for through a callback the
// first time it is met, and what this file returns is a list of proposed rewrites that Python replays and
// checks as before.
//
// Wires are 2q for qubit q and 2c + 1 for bit c. An instruction is a number (proto); an opaque
// instruction has a proto of its own. Times are integers (ps); -1 means "not touched yet".
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

typedef int64_t i64;
typedef uint64_t u64;
using std::vector;

namespace {

struct Proto {
    vector<int> wires;                  // qubits first, each group sorted
    vector<char> writes;                // per wire: a qubit, or a bit that is written
    vector<std::pair<int, i64>> waits;
    vector<int> upd;
    i64 ps, serial, weight, order;      // order: how the op compares with other ops (Python's tuple order)
    bool reset, opaque;
    int sets;                           // the bit a measurement sets without reading it, else -1
    int kind, arg[2], form;             // the op: its name, qubits and bits, and angle
};

const int MAX_SET = 6;

// Names of the ops, in the order of native/__init__.py's KINDS, and what their arguments are.
enum Kind { H, S, T, TDG, X, CX, MEASURE, RESET, IF_X, IF_Z, COPY, RZ, IF_RZ, KINDS };
const char* const ARGS[KINDS] = {"q", "q", "q", "q", "q", "qq", "qc", "q", "cq", "cq", "cc", "q", "cq"};

// An angle: a sum of coefficient * symbol, sorted by symbol; the symbol -1 is pi/4 (angles.py).
typedef vector<std::pair<int, double>> Form;

// The right side of a rule on local wires; its angles are over the positions of the set.
struct Local { int kind = 0, arg[2] = {0, 0}; Form form; };
struct Option { vector<Local> ops; int dead; bool alt; };
// The rule table and the alternatives (packed_table.PackedTable, search_rewrite.Alternatives): circuits over
// the alphabet's ops as integers, looked up by the smallest of their relabelings (Alphabet.canonical).
struct Rules {
    struct Relabeling { vector<int> op, q, c; };            // images of the ops; inverse on wires; images of bits
    int n = 0;
    vector<Local> ops;
    int number[KINDS][8][8];
    vector<Relabeling> relabelings;
    vector<i64> offset;
    struct Map {                        // open addressing; keys are not negative
        vector<std::pair<i64, i64>> at;
        size_t mask = 0;
        static size_t place(i64 k) { u64 h = (u64)k * 0x9e3779b97f4a7c15ull; return (size_t)(h ^ h >> 32); }
        void build(const i64* keys, const i64* values, i64 m) {      // values: null for the position
            size_t size = 16;
            while (size < 2 * (size_t)m) size *= 2;
            at.assign(size, {-1, 0}); mask = size - 1;
            for (i64 i = 0; i < m; i++) {
                size_t x = place(keys[i]) & mask;
                while (at[x].first >= 0) x = (x + 1) & mask;
                at[x] = {keys[i], values ? values[i] : i};
            }
        }
        const i64* get(i64 k) const {
            if (at.empty()) return nullptr;
            for (size_t x = place(k) & mask; at[x].first >= 0; x = (x + 1) & mask) if (at[x].first == k) return &at[x].second;
            return nullptr;
        }
    } table, others;
    vector<i64> start, values;          // the alternatives of others' positions

    void add(i64 code, const Relabeling& r, int nq, int nc, int dead, bool alt, vector<Option>& out) const {
        int len = 0;
        while (offset[len + 1] <= code) len++;
        i64 i = code - offset[len];
        Option o;
        o.ops.resize(len); o.dead = dead; o.alt = alt;
        for (int j = len - 1; j >= 0; j--, i /= n) {
            Local op = ops[i % n];
            for (int x = 0; ARGS[op.kind][x]; x++) {
                bool q = ARGS[op.kind][x] == 'q';
                op.arg[x] = (q ? r.q : r.c)[op.arg[x]];
                if (op.arg[x] >= (q ? nq : nc)) return;      // a wire the set does not have
            }
            o.ops[j] = op;
        }
        out.push_back(o);
    }

    // GraphRewriter._options for a set without angles; false if it has an op the alphabet lacks
    bool options(const Local* set, int k, vector<Option>& out) const {
        int row[MAX_SET], nq = 0, nc = 0;
        for (int i = 0; i < k; i++) {
            row[i] = number[set[i].kind][set[i].arg[0]][ARGS[set[i].kind][1] ? set[i].arg[1] : 0];
            if (row[i] < 0) return false;
            for (int x = 0; ARGS[set[i].kind][x]; x++) {
                int& m = ARGS[set[i].kind][x] == 'q' ? nq : nc;
                m = std::max(m, set[i].arg[x] + 1);
            }
        }
        i64 keys[256], least = INT64_MAX;
        const int count = (int)relabelings.size();
        int first = 0;
        for (int r = 0; r < count; r++) {
            i64 v = 0;
            for (int i = 0; i < k; i++) v = v * n + relabelings[r].op[row[i]];
            keys[r] = v;
            if (v < least) { least = v; first = r; }
        }
        const i64 code = offset[k] + least, *own = table.get(3 * code);
        if (own) add(*own, relabelings[first], nq, nc, -1, false, out);
        if (const i64* p = others.get(code))
            for (i64 i = start[*p]; i < start[*p + 1]; i++)
                if (!own || values[i] != *own) add(values[i], relabelings[first], nq, nc, -1, true, out);
        for (int lc = 0; lc < nc; lc++) {
            int best = -1;
            for (int r = 0; r < count; r++)
                if (keys[r] == least && (best < 0 || image(r, lc) < image(best, lc))) best = r;
            if (const i64* h = table.get(3 * code + 1 + image(best, lc))) add(*h, relabelings[best], nq, nc, lc, false, out);
        }
        return true;
    }
    int image(int r, int bit) const {                       // of a bit under a relabeling
        const vector<int>& back = relabelings[r].c;
        return (int)(std::find(back.begin(), back.end(), bit) - back.begin());
    }
};

struct Shapes {                         // set on local wires -> its options, kept with the rule table
    std::unordered_map<u64, vector<Option>> known;
    const Rules* rules = nullptr;       // null: every shape is asked for
    int max_symbols = 0;

    // The options without asking, if that is possible. Sets with rotations by any angle need Python only
    // when the table has something for the same set with T and Z in their place (angles.options).
    bool find(const Local* set, int k, vector<Option>& out) const {
        if (!rules || k > MAX_SET) return false;
        int turns = 0;
        Local probe[MAX_SET];
        for (int i = 0; i < k; i++) {
            probe[i] = set[i];
            if (set[i].kind == RZ) { probe[i].kind = T; turns++; }
            if (set[i].kind == IF_RZ) { probe[i].kind = IF_Z; turns++; }
        }
        if (turns > max_symbols) return true;
        if (!turns) return rules->options(set, k, out);
        if (k == 2 && set[1].kind == IF_RZ) return false;            // their own rules
        vector<Option> some;
        return rules->options(probe, k, some) && some.empty();
    }
};

struct Move {
    vector<int> protos;
    int dead;
    bool alt;
    i64 serial, weight;
    int option;                         // which option of the set's shape
    int n, set[6];                      // the set it was found for
};

struct Hash {                           // 128 bits
    u64 a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full;
    void add(u64 x) {
        a = (a ^ x) * 0xff51afd7ed558ccdull; a ^= a >> 32;
        b = (b + x) * 0xc4ceb9fe1a85ec53ull; b ^= b >> 29;
    }
    bool operator==(const Hash& o) const { return a == o.a && b == o.b; }
};
struct HashOf { size_t operator()(const Hash& h) const { return (size_t)(h.a ^ h.b); } };
typedef std::unordered_set<Hash, HashOf> HashSet;

struct Key {
    int n = 0, v[MAX_SET];              // n = 0: none
    bool operator==(const Key& o) const { return n == o.n && !memcmp(v, o.v, n * sizeof(int)); }
};
// Sets of instructions -> their moves [first, end): open addressing, never erased.
struct Known {
    struct Slot { Key key; int first, end; };
    vector<Slot> at;
    size_t used = 0;
    static size_t place(const Key& k) {
        u64 h = k.n;
        for (int i = 0; i < k.n; i++) h = (h ^ (u64)(unsigned)k.v[i]) * 0x9fb21c651e98df25ull, h ^= h >> 28;
        return (size_t)h;
    }
    size_t find(const Key& k) const {                     // the key's slot, or the free one where it belongs
        size_t mask = at.size() - 1, x = place(k) & mask;
        while (at[x].key.n && !(at[x].key == k)) x = (x + 1) & mask;
        return x;
    }
    Known() { at.resize(1 << 14); }
    void add(const Key& k, int first, int end) {
        if (2 * ++used > at.size()) {
            vector<Slot> old(at.size() * 2);
            old.swap(at);
            for (auto& s : old) if (s.key.n) at[find(s.key)] = s;
        }
        at[find(k)] = {k, first, end};
    }
};

typedef int (*Ask)(u64 shape);            // adds the shape's options (shape_option); 0 if that failed
// the number of an op (search_proto), or -1; form: its number of terms
typedef int (*Make)(int kind, int a, int b, const int* symbols, const double* factors, int terms);

struct Entry { int id, p; bool fresh; i64 fin; };
struct Rewrite { vector<int> old_ids, new_ids; int move; };
struct Score {
    i64 v[4];
    bool operator<(const Score& o) const { return std::lexicographical_compare(v, v + 4, o.v, o.v + 4); }
    bool operator==(const Score& o) const { return !memcmp(v, o.v, sizeof v); }
};

template <int W> struct Bits {
    u64 w[W];
    Bits() { memset(w, 0, sizeof w); }
    void set(int i) { w[i >> 6] |= 1ull << (i & 63); }
    bool has(int i) const { return w[i >> 6] >> (i & 63) & 1; }
    size_t hash() const {
        u64 h = 0;
        for (int i = 0; i < W; i++) h = (h ^ w[i]) * 0x9fb21c651e98df25ull, h ^= h >> 32;
        return (size_t)h;
    }
    void operator|=(const Bits& o) { for (int i = 0; i < W; i++) w[i] |= o.w[i]; }
    bool operator==(const Bits& o) const { return !memcmp(w, o.w, sizeof w); }
};

struct Search {
    int max_ops, max_qubits, max_bits, reopen, scan, max_depth;
    bool alt_strict;
    Ask ask;
    Make make;
    Shapes* shapes;
    std::unordered_set<u64> pairs;       // the couplings a cx may use, if any_pair is false
    bool any_pair = true;
    std::map<Form, int> form_number;
    vector<Form> forms;
    std::map<std::array<int, 4>, int> op_number;     // (kind, arguments, form) -> proto
    vector<Proto> protos;
    vector<Move> moves;
    Known known;
    vector<int> marks;                  // each_move: hash table of the sets seen from one root (index + 1)
    HashSet quiet;
    // result of the last pass
    vector<Rewrite> rewrites;
    vector<Entry> prefix;
    i64 end, serial, weight, states;
    // scratch
    int n_wires, next_id;
    vector<int> slot;                   // global wire -> local index, -1 outside a local search
    bool failed;

    int number_of(const Form& f) {
        auto it = form_number.find(f);
        if (it != form_number.end()) return it->second;
        forms.push_back(f);
        return form_number[f] = (int)forms.size() - 1;
    }
    bool turn(Local& op, const Form& f);
    bool find_moves(const Key& key);

    bool less_sig(const vector<int>& a, const vector<int>& b) const {
        size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; i++)
            if (a[i] != b[i]) return protos[a[i]].order < protos[b[i]].order;
        return a.size() < b.size();
    }
    // SearchRewriter._advance; at: index of a wire in ready
    template <class At> i64 advance(const Proto& p, vector<i64>& ready, At at) const {
        i64 t = 0;
        for (auto& x : p.waits) t = std::max(t, std::max<i64>(ready[at(x.first)], 0) + x.second);
        if (!(p.reset && ready[at(p.upd[0])] < 0)) t += p.ps;
        for (int w : p.upd) ready[at(w)] = t;
        return t;
    }
    static Score score(const vector<i64>& ready, i64 serial, i64 weight) {
        Score s = {{0, 0, serial, weight}};
        for (i64 r : ready) if (r > 0) { s.v[0] = std::max(s.v[0], r); s.v[1] += r; }
        return s;
    }

    template <int W, class Use> void each_move(const vector<Entry>& es, const vector<char>& dead_after, int nw, Use use);
    template <int W> void local_t(vector<Entry>& es, vector<i64>& ready0, const vector<int>& wires,
                                  const vector<char>& dead_after, vector<Rewrite>& hist);
    void local(vector<Entry>& es, vector<i64>& ready0, const vector<int>& wires, const vector<char>& dead,
               vector<Rewrite>& hist) {
        size_t n = es.size() + (size_t)max_depth * MAX_SET;
        if (n <= 64) local_t<1>(es, ready0, wires, dead, hist);
        else if (n <= 128) local_t<2>(es, ready0, wires, dead, hist);
        else if (n <= 256) local_t<4>(es, ready0, wires, dead, hist);
        else local_t<16>(es, ready0, wires, dead, hist);
    }
    bool pass(const int* seq, const int* ids, int n, const int* cuts, int n_cuts, int n_bits);
};

// angles.make: the op with angle f, as one of the table's own where there is one; false if the angle is 0
bool Search::turn(Local& op, const Form& f) {
    if (f.empty()) return false;
    op.form = f;
    if (f.size() == 1 && f[0].first == -1 && f[0].second == std::floor(f[0].second)) {
        int k = (int)(((i64)f[0].second % 8 + 8) % 8);
        if (!k) return false;
        op.form[0].second = k;
        if (op.kind == RZ && (k == 1 || k == 2 || k == 7)) { op.kind = k == 1 ? T : k == 2 ? S : TDG; op.form.clear(); }
        else if (op.kind == IF_RZ && k == 4) { op.kind = IF_Z; op.form.clear(); }
    }
    return true;
}

// SearchRewriter._replacements: adds the moves of a set; false if a callback failed
bool Search::find_moves(const Key& key) {
    int q[8], c[8], nq = 0, nc = 0;
    u64 shape = 1;
    Local set[MAX_SET];
    bool turns = false;
    i64 serial0 = 0, weight0 = 0;
    for (int i = 0; i < key.n; i++) {
        const Proto& p = protos[key.v[i]];
        int local[2] = {0, 0};
        for (int x = 0; ARGS[p.kind][x]; x++) {
            int* a = ARGS[p.kind][x] == 'q' ? q : c;
            int& m = ARGS[p.kind][x] == 'q' ? nq : nc;
            int j = (int)(std::find(a, a + m, p.arg[x]) - a);
            if (j == m) a[m++] = p.arg[x];
            local[x] = j;
        }
        shape = shape << 10 | (u64)p.kind << 6 | (u64)local[0] << 3 | (u64)local[1];
        set[i].kind = p.kind; set[i].arg[0] = local[0]; set[i].arg[1] = local[1];
        turns |= p.kind == RZ || p.kind == IF_RZ;
        serial0 += p.serial; weight0 += p.weight;
    }
    auto hit = shapes->known.find(shape);
    if (hit == shapes->known.end()) {
        vector<Option>& fresh = shapes->known[shape];          // the callback fills it in
        if (!shapes->find(set, key.n, fresh) && !ask(shape)) { shapes->known.erase(shape); return false; }
        hit = shapes->known.find(shape);
    }
    const vector<Option>& options = hit->second;
    for (size_t o = 0; o < options.size(); o++) {
        Move mv;
        bool fits = true;
        vector<Local> ops;
        for (const Local& r : options[o].ops) {
            Local op = r;
            for (int x = 0; ARGS[r.kind][x]; x++) op.arg[x] = ARGS[r.kind][x] == 'q' ? q[r.arg[x]] : c[r.arg[x]];
            if (op.kind == CX && !any_pair && !pairs.count((u64)std::min(op.arg[0], op.arg[1]) << 32 | (u64)std::max(op.arg[0], op.arg[1]))) {
                fits = false;                      // a coupling the input does not have
                break;
            }
            if (turns && (op.kind == RZ || op.kind == IF_RZ)) {          // angles.instantiate
                std::map<int, double> sum;
                for (auto& term : r.form) {
                    if (term.first == -1) sum[-1] += term.second;
                    else for (auto& y : forms[protos[key.v[term.first]].form]) sum[y.first] += y.second * term.second;
                }
                Form f;
                for (auto& y : sum) if (y.second != 0) f.push_back(y);
                if (!turn(op, f)) continue;
            }
            ops.push_back(op);
        }
        if (!fits) continue;
        mv.serial = -serial0; mv.weight = -weight0;
        for (Local& op : ops) {
            int f = number_of(op.form);
            std::array<int, 4> id = {op.kind, op.arg[0], ARGS[op.kind][1] ? op.arg[1] : 0, f};
            auto at = op_number.find(id);
            int n = at == op_number.end() ? -1 : at->second;
            if (n < 0) {
                vector<int> symbols;
                vector<double> factors;
                for (auto& y : op.form) { symbols.push_back(y.first); factors.push_back(y.second); }
                n = make(op.kind, id[1], id[2], symbols.data(), factors.data(), (int)symbols.size());
                if (n < 0) return false;
            }
            mv.protos.push_back(n);
            mv.serial += protos[n].serial; mv.weight += protos[n].weight;
        }
        mv.alt = options[o].alt;
        if (mv.alt) {                              // judged by the schedule alone
            if ((int)mv.protos.size() == key.n && std::equal(mv.protos.begin(), mv.protos.end(), key.v)) continue;
        } else if (mv.serial > 0 || (mv.serial == 0 && mv.weight >= 0)) continue;
        mv.dead = options[o].dead < 0 ? -1 : c[options[o].dead];
        mv.option = (int)o;
        mv.n = key.n;
        std::copy(key.v, key.v + key.n, mv.set);
        moves.push_back(mv);
    }
    return true;
}

// SearchRewriter._moves: use(positions, their number, moved positions, move) for every rewrite of the list
template <int W, class Use>
void Search::each_move(const vector<Entry>& es, const vector<char>& dead_after, int nw, Use use) {
    const int n = (int)es.size();
    typedef Bits<W> B;
    struct Near { int at; const Proto* p; };
    vector<vector<int>> on(nw);
    for (int i = 0; i < n; i++) for (int w : protos[es[i].p].wires) on[slot[w]].push_back(i);
    vector<vector<Near>> near(n);
    vector<int> spot(nw, 0);
    for (int i = 0; i < n; i++)
        for (int gw : protos[es[i].p].wires) {
            int w = slot[gw], k = spot[w]++;
            if (k > 0 && !protos[es[on[w][k - 1]].p].opaque) near[i].push_back({on[w][k - 1], 0});
            if (k + 1 < (int)on[w].size() && !protos[es[on[w][k + 1]].p].opaque) near[i].push_back({on[w][k + 1], 0});
        }
    vector<B> after(n), before(n), write(nw), reads(nw);
    for (int i = n - 1; i >= 0; i--) {
        const Proto& p = protos[es[i].p];
        B m;
        for (size_t x = 0; x < p.wires.size(); x++) {
            int w = slot[p.wires[x]];
            m |= write[w];
            if (p.writes[x]) m |= reads[w];
        }
        after[i] = m;
        m.set(i);
        for (size_t x = 0; x < p.wires.size(); x++) {
            int w = slot[p.wires[x]];
            if (p.writes[x]) { write[w] = m; reads[w] = B(); }
            else reads[w] |= m;
        }
    }
    for (int i = 0; i < n; i++)
        for (int x = i >> 6; x < W; x++)
            for (u64 m = after[i].w[x]; m; m &= m - 1) before[(x << 6) + __builtin_ctzll(m)].set(i);

    struct Set { B S; int k, nq, nc, pos[MAX_SET], q[8], c[8]; };
    vector<Set> stack;
    vector<B> seen;
    vector<int> dpos, where;
    if (marks.empty()) marks.assign(1024, 0);
    std::fill(marks.begin(), marks.end(), 0);
    size_t mask = marks.size() - 1;
    for (int v = 0; v < n; v++) {
        const Proto& pv = protos[es[v].p];
        if (pv.opaque) continue;
        Set r;
        r.S.set(v); r.k = 1; r.nq = r.nc = 0; r.pos[0] = v;
        for (int w : pv.wires) { if (w & 1) r.c[r.nc++] = w; else r.q[r.nq++] = w; }
        for (int x : where) marks[x] = 0;
        where.clear();
        seen.clear();
        stack.clear();
        stack.push_back(r);
        while (!stack.empty()) {
            const Set s = stack.back();
            stack.pop_back();
            if (s.k < max_ops)
                for (int x = 0; x < s.k; x++)
                    for (const Near& nb : near[s.pos[x]]) {
                        int i = nb.at;
                        if (i < v || s.S.has(i)) continue;
                        B T = s.S;
                        T.set(i);
                        size_t x1 = T.hash() & mask;
                        while (marks[x1] && !(seen[marks[x1] - 1] == T)) x1 = (x1 + 1) & mask;
                        if (marks[x1]) continue;
                        Set t = s;
                        bool wide = false;
                        for (int w : protos[es[i].p].wires) {
                            int* a = w & 1 ? t.c : t.q;
                            int& m = w & 1 ? t.nc : t.nq;
                            if (std::find(a, a + m, w) == a + m) {
                                if (m == (w & 1 ? max_bits : max_qubits)) { wide = true; break; }
                                a[m++] = w;
                            }
                        }
                        if (wide) continue;
                        seen.push_back(T);
                        marks[x1] = (int)seen.size();
                        where.push_back((int)x1);
                        if (2 * seen.size() > mask) {            // larger table
                            mask = 2 * mask + 1;
                            marks.assign(mask + 1, 0);
                            where.clear();
                            for (size_t y = 0; y < seen.size(); y++) {
                                size_t z = seen[y].hash() & mask;
                                while (marks[z]) z = (z + 1) & mask;
                                marks[z] = (int)y + 1;
                                where.push_back((int)z);
                            }
                        }
                        t.S = T;
                        int j = s.k;
                        while (t.pos[j - 1] > i) { t.pos[j] = t.pos[j - 1]; j--; }
                        t.pos[j] = i;
                        t.k = s.k + 1;
                        stack.push_back(t);
                    }
            if (s.k < 2) continue;
            bool fresh = false;
            for (int x = 0; x < s.k; x++) fresh |= es[s.pos[x]].fresh;
            if (!fresh) continue;
            Key key;
            key.n = s.k;
            for (int x = 0; x < s.k; x++) key.v[x] = es[s.pos[x]].p;
            const Known::Slot* hit = &known.at[known.find(key)];
            int from = hit->first, to = hit->end;
            if (!hit->key.n) {
                from = (int)moves.size();
                if (!find_moves(key)) { failed = true; return; }
                to = (int)moves.size();
                known.add(key, from, to);
            }
            if (from == to) continue;
            B down, up;
            for (int x = 0; x < s.k; x++) { down |= after[s.pos[x]]; up |= before[s.pos[x]]; }
            bool convex = true;
            for (int x = 0; x < W; x++) convex &= !(down.w[x] & up.w[x] & ~s.S.w[x]);
            if (!convex) continue;
            int lo = s.pos[0], hi = s.pos[s.k - 1];
            dpos.clear();
            for (int i = lo; i < hi; i++) if (down.has(i) && !s.S.has(i)) dpos.push_back(i);
            for (int m = from; m < to; m++) {
                if (moves[m].dead >= 0) {
                    int gw = 2 * moves[m].dead + 1;
                    bool ok = false;
                    for (int x = 0; x < s.k && !ok; x++) {
                        const Proto& p = protos[es[s.pos[x]].p];
                        for (size_t y = 0; y < p.wires.size(); y++) ok |= p.wires[y] == gw && p.writes[y];
                    }
                    if (!ok) continue;
                    // the first instruction on the bit after the set: a moved one, else one after the span
                    int first = -1;
                    for (int i : on[slot[gw]])
                        if (i < hi && down.has(i) && !s.S.has(i)) { first = i; break; }
                    if (first < 0)
                        for (int i : on[slot[gw]]) if (i > hi) { first = i; break; }
                    ok = first < 0 ? (bool)dead_after[moves[m].dead] : protos[es[first].p].sets == moves[m].dead;
                    if (!ok) continue;
                }
                use(s.pos, s.k, dpos, m);
            }
        }
    }
}

// SearchRewriter._local_search: es and hist become the best state's
template <int W>
void Search::local_t(vector<Entry>& es, vector<i64>& ready0, const vector<int>& wires, const vector<char>& dead_after,
                     vector<Rewrite>& hist) {
    const int nw = (int)wires.size();
    auto at = [this](int w) { return slot[w]; };
    i64 shift = 0;
    if (nw && *std::min_element(ready0.begin(), ready0.end()) >= 0) shift = *std::min_element(ready0.begin(), ready0.end());
    Hash memo;
    memo.add(es.size());
    {
        vector<int> opaque;
        for (auto& e : es) if (protos[e.p].opaque) opaque.push_back(e.id);
        std::sort(opaque.begin(), opaque.end());
        for (auto& e : es) {
            memo.add(2 * (u64)e.p + e.fresh);
            if (protos[e.p].opaque) memo.add(std::lower_bound(opaque.begin(), opaque.end(), e.id) - opaque.begin());
        }
        for (int x = 0; x < nw; x++) {
            memo.add((u64)(ready0[x] - shift));
            if (wires[x] & 1) memo.add(dead_after[wires[x] >> 1]);
        }
    }
    if (quiet.count(memo)) return;

    auto hash = [](const vector<int>& sig) { Hash h; h.add(sig.size()); for (int p : sig) h.add((u64)p); return h; };
    vector<Entry> cur = es, best_es;
    vector<Rewrite> cur_hist, best_hist;
    vector<int> sig, best_sig, kid_sig, s;
    vector<i64> ready = ready0;
    i64 serial = 0, weight = 0;
    for (auto& e : es) {
        advance(protos[e.p], ready, at);
        serial += protos[e.p].serial; weight += protos[e.p].weight;
        sig.push_back(e.p);
    }
    Score key = score(ready, serial, weight), best = key;
    best_sig = sig;
    bool changed = false;
    HashSet seen;
    seen.insert(hash(sig));
    vector<vector<i64>> before;
    for (int depth = 0; depth < max_depth; depth++) {
        const int n = (int)cur.size();
        before.assign(n, ready0);
        ready = ready0;
        for (int i = 0; i < n; i++) { before[i] = ready; advance(protos[cur[i].p], ready, at); }
        bool any = false;
        Score kid = key;
        struct { vector<int> S, D; int move; } made;
        each_move<W>(cur, dead_after, nw, [&](const int* S, int k, const vector<int>& D, int m) {
            const Move& mv = moves[m];
            const int lo = S[0], hi = S[k - 1];
            s.assign(sig.begin(), sig.begin() + lo);
            for (int i = lo, x = 0, y = 0; i < hi; i++) {
                if (S[x] == i) { x++; continue; }
                if (y < (int)D.size() && D[y] == i) { y++; continue; }
                s.push_back(sig[i]);
            }
            const int stays = (int)s.size();
            s.insert(s.end(), mv.protos.begin(), mv.protos.end());
            for (int j : D) s.push_back(sig[j]);
            s.insert(s.end(), sig.begin() + hi + 1, sig.end());
            if (!seen.insert(hash(s)).second) return;
            (void)stays;
            ready = before[lo];
            for (size_t i = lo; i < s.size(); i++) advance(protos[s[i]], ready, at);
            Score v = score(ready, key.v[2] + mv.serial, key.v[3] + mv.weight);
            if (mv.alt && alt_strict && !(v < key)) return;
            states++;
            if (!any || v < kid || (v == kid && less_sig(s, kid_sig))) {
                any = true;
                kid = v; kid_sig = s;
                made.S.assign(S, S + k); made.D = D; made.move = m;
            }
        });
        if (failed) return;
        if (!any) break;
        // the best rewrite's circuit, for the next round
        const int lo = made.S[0], hi = made.S.back();
        vector<Entry> next(cur.begin(), cur.begin() + lo);
        Rewrite r;
        r.move = made.move;
        for (int i : made.S) r.old_ids.push_back(cur[i].id);
        for (int i = lo; i < hi; i++)
            if (!std::binary_search(made.S.begin(), made.S.end(), i) && !std::binary_search(made.D.begin(), made.D.end(), i))
                next.push_back(cur[i]);
        for (int p : moves[made.move].protos) { r.new_ids.push_back(next_id); next.push_back({next_id++, p, true, 0}); }
        for (int j : made.D) next.push_back(cur[j]);
        next.insert(next.end(), cur.begin() + hi + 1, cur.end());
        cur.swap(next);
        cur_hist.push_back(r);
        key = kid; sig = kid_sig;
        if (key < best || (key == best && less_sig(sig, best_sig))) {
            best = key; best_sig = sig; best_es = cur; best_hist = cur_hist;
            changed = true;
        }
    }
    if (!changed) { quiet.insert(memo); return; }
    es.swap(best_es);
    hist.insert(hist.end(), best_hist.begin(), best_hist.end());
}

// SearchRewriter._pass with a beam of one: cuts are the starts of the windows, then n
bool Search::pass(const int* seq, const int* ids, int n, const int* cuts, int n_cuts, int n_bits) {
    rewrites.clear(); prefix.clear();
    failed = false; states = 0; next_id = n;
    n_wires = 2;
    for (int i = 0; i < n; i++) for (int w : protos[seq[i]].wires) n_wires = std::max(n_wires, w + 2);
    n_bits = std::max(n_bits, n_wires / 2 + 1);
    // rules use only the wires of the set they replace, so no others appear later
    slot.assign(n_wires, -1);
    const int nk = n_cuts - 1;
    vector<vector<char>> dead_after(nk);
    vector<char> nxt(n_bits, 0);
    for (int k = nk - 1; k >= 0; k--) {
        dead_after[k] = nxt;
        for (int i = cuts[k + 1] - 1; i >= cuts[k]; i--) {
            const Proto& p = protos[seq[i]];
            for (int w : p.wires) if (w & 1) nxt[w >> 1] = p.sets == w >> 1;
        }
    }
    serial = weight = 0;
    vector<i64> total(n_wires, -1), ready(n_wires, -1), ready0;
    vector<char> reach(n_wires), blocked(n_wires), in_local(n_wires), dwire(n_wires), need(n_wires), left(n_wires);
    vector<int> depth(n_wires), taken, wires;
    vector<Entry> R, rest_tail, desc;
    auto self = [](int w) { return w; };
    for (int k = 0; k < nk; k++) {
        std::fill(reach.begin(), reach.end(), 0); std::fill(blocked.begin(), blocked.end(), 0);
        std::fill(in_local.begin(), in_local.end(), 0); std::fill(depth.begin(), depth.end(), 0);
        int open = 0;                                          // wires reached and not blocked
        for (int i = cuts[k]; i < cuts[k + 1]; i++)
            for (int w : protos[seq[i]].wires) { if (!reach[w]) { reach[w] = 1; open++; } in_local[w] = 1; }
        // _reopen
        taken.clear();
        for (int i = (int)prefix.size() - 1; i >= std::max(0, (int)prefix.size() - scan) && open; i--) {
            const Proto& p = protos[prefix[i].p];
            bool touches = false, can = !p.opaque;
            for (int w : p.wires) {
                touches |= (bool)reach[w];
                can &= !blocked[w] && depth[w] < reopen;
            }
            if (!touches) continue;
            for (int w : p.wires) if (!reach[w]) { reach[w] = 1; if (!blocked[w]) open++; }
            if (can) { taken.push_back(i); for (int w : p.wires) depth[w]++; }
            else for (int w : p.wires) if (!blocked[w]) { blocked[w] = 1; open--; }
        }
        std::reverse(taken.begin(), taken.end());
        // the reopened instructions, those that depend on them, and the rest
        R.clear(); rest_tail.clear(); desc.clear();
        vector<char> dead = dead_after[k];
        if (!taken.empty()) {
            std::fill(dwire.begin(), dwire.end(), 0);
            size_t x = 0;
            for (int i = taken[0]; i < (int)prefix.size(); i++) {
                const Entry& e = prefix[i];
                const Proto& p = protos[e.p];
                bool dep = false;
                for (int w : p.wires) dep |= (bool)dwire[w];
                if (x < taken.size() && taken[x] == i) { R.push_back(e); x++; dep = true; for (int w : p.wires) in_local[w] = 1; }
                else if (dep) { desc.push_back(e); for (int w : p.wires) if (w & 1) dead[w >> 1] = 0; }
                else rest_tail.push_back(e);
                if (dep) for (int w : p.wires) dwire[w] = 1;
            }
            prefix.resize(taken[0]);
            prefix.insert(prefix.end(), rest_tail.begin(), rest_tail.end());
        }
        need = in_local;
        for (auto& e : desc) for (int w : protos[e.p].wires) need[w] = 1;
        left = need;
        int missing = 0;
        for (int w = 0; w < n_wires; w++) { missing += left[w]; if (need[w]) ready[w] = -1; }
        for (int i = (int)prefix.size() - 1; i >= 0 && missing; i--)
            for (int w : protos[prefix[i].p].upd) if (left[w]) { ready[w] = prefix[i].fin; left[w] = 0; missing--; }
        wires.clear(); ready0.clear();
        for (int w = 0; w < n_wires; w++) if (in_local[w]) { slot[w] = (int)wires.size(); wires.push_back(w); ready0.push_back(ready[w]); }
        vector<Entry> es;
        for (auto& e : R) { serial -= protos[e.p].serial; weight -= protos[e.p].weight; es.push_back({e.id, e.p, false, 0}); }
        for (int i = cuts[k]; i < cuts[k + 1]; i++) es.push_back({ids[i], seq[i], true, 0});
        local(es, ready0, wires, dead, rewrites);
        for (int w : wires) slot[w] = -1;
        if (failed) return false;
        for (auto& e : es) { serial += protos[e.p].serial; weight += protos[e.p].weight; }
        es.insert(es.end(), desc.begin(), desc.end());
        for (auto& e : es) { e.fin = advance(protos[e.p], ready, self); prefix.push_back(e); }
        for (int w = 0; w < n_wires; w++) if (need[w] && ready[w] >= 0) total[w] = ready[w];
    }
    end = 0;
    for (i64 r : total) end = std::max(end, r);
    return true;
}

}  // namespace

API void* search_new(int max_ops, int max_qubits, int max_bits, int reopen, int scan, int max_depth, int alt_strict, void* shapes,
                       Ask ask, Make make) {
    if (max_ops > MAX_SET || max_qubits > 7 || max_bits > 7 || scan > 900) return nullptr;
    Search* s = new Search();
    s->max_ops = max_ops; s->max_qubits = max_qubits; s->max_bits = max_bits; s->reopen = reopen; s->scan = scan;
    s->max_depth = max_depth; s->alt_strict = alt_strict; s->shapes = (Shapes*)shapes; s->ask = ask; s->make = make;
    s->number_of(Form());
    return s;
}
API void search_free(void* h) { delete (Search*)h; }

API void* shapes_new() { return new Shapes(); }
API void shapes_free(void* h) { delete (Shapes*)h; }
// The rule table: n ops as (kind, first and second argument); relabelings as the images of the ops, then of 4
// qubits, then of 2 bits; circuits of length L are numbered from offsets[L].
API void* rules_new(int n, const int* ops, int count, const int* images, const i64* offsets, int lengths,
                    const i64* keys, const i64* values, i64 m, const i64* other_keys, const i64* start, const i64* others, i64 m2) {
    Rules* r = new Rules();
    r->n = n;
    std::fill(&r->number[0][0][0], &r->number[0][0][0] + KINDS * 64, -1);
    for (int i = 0; i < n; i++, ops += 3) {
        Local op;
        op.kind = ops[0]; op.arg[0] = ops[1]; op.arg[1] = ops[2];
        r->ops.push_back(op);
        r->number[ops[0]][ops[1]][ops[2]] = i;
    }
    for (int k = 0; k < count; k++) {
        Rules::Relabeling x;
        x.op.assign(images, images + n); images += n;
        x.q.resize(4); for (int q = 0; q < 4; q++) x.q[*images++] = q;
        x.c.resize(2); for (int c = 0; c < 2; c++) x.c[*images++] = c;
        r->relabelings.push_back(x);
    }
    r->offset.assign(offsets, offsets + lengths);
    r->table.build(keys, values, m);
    if (m2) {
        r->others.build(other_keys, nullptr, m2);
        r->start.assign(start, start + m2 + 1);
        r->values.assign(others, others + start[m2]);
    }
    return r;
}
API void rules_free(void* r) { delete (Rules*)r; }
// The options of a set of k ops, as (length, discarded bit or -1, alternative) and the ops of each; their number,
// or -1 if the set has an op the alphabet lacks or `room` is too small.
API int rules_options(const void* r, const int* set, int k, int* out, int room) {
    Local ops[MAX_SET];
    vector<Option> found;
    if (k > MAX_SET) return -1;
    for (int i = 0; i < k; i++) { ops[i].kind = set[3 * i]; ops[i].arg[0] = set[3 * i + 1]; ops[i].arg[1] = set[3 * i + 2]; }
    if (!((const Rules*)r)->options(ops, k, found)) return -1;
    for (auto& o : found) {
        if ((room -= 3 + 3 * (int)o.ops.size()) < 0) return -1;
        *out++ = (int)o.ops.size(); *out++ = o.dead; *out++ = o.alt;
        for (auto& op : o.ops) { *out++ = op.kind; *out++ = op.arg[0]; *out++ = op.arg[1]; }
    }
    return (int)found.size();
}
API void shapes_rules(void* h, const void* rules, int max_symbols) {
    ((Shapes*)h)->rules = (const Rules*)rules;
    ((Shapes*)h)->max_symbols = max_symbols;
}
// One more option of a shape: ops as (kind, first and second argument, number of angle terms), then the terms.
API void shape_option(void* h, u64 shape, const int* ops, int n, const int* symbols, const double* factors, int dead, int alt) {
    Option o;
    for (int i = 0; i < n; i++, ops += 4) {
        Local r;
        r.kind = ops[0]; r.arg[0] = ops[1]; r.arg[1] = ops[2];
        for (int k = 0; k < ops[3]; k++) r.form.push_back({*symbols++, *factors++});
        o.ops.push_back(r);
    }
    o.dead = dead; o.alt = alt != 0;
    ((Shapes*)h)->known[shape].push_back(o);
}
API void search_pairs(void* h, const int* pairs, int n) {
    Search* s = (Search*)h;
    s->any_pair = false;
    for (int i = 0; i < n; i++)
        s->pairs.insert((u64)std::min(pairs[2 * i], pairs[2 * i + 1]) << 32 | (u64)std::max(pairs[2 * i], pairs[2 * i + 1]));
}

// flags: 1 reset of a qubit (free when untouched), 2 opaque
API int search_proto(void* h, const int* wires, const char* writes, int nw, const int* waits, const i64* extra, int na,
                     const int* upd, int nu, i64 ps, i64 serial, i64 weight, int flags, int sets,
                     int kind, int a, int b, const int* symbols, const double* factors, int terms) {
    Proto p;
    p.wires.assign(wires, wires + nw);
    p.writes.assign(writes, writes + nw);
    for (int i = 0; i < na; i++) p.waits.push_back({waits[i], extra[i]});
    p.upd.assign(upd, upd + nu);
    p.ps = ps; p.serial = serial; p.weight = weight; p.order = 0;
    p.reset = flags & 1; p.opaque = (flags & 2) != 0; p.sets = sets;
    Search* s = (Search*)h;
    Form f;
    for (int i = 0; i < terms; i++) f.push_back({symbols[i], factors[i]});
    p.kind = kind; p.arg[0] = a; p.arg[1] = b; p.form = s->number_of(f);
    s->protos.push_back(p);
    int n = (int)s->protos.size() - 1;
    if (!p.opaque) s->op_number[{kind, a, b, p.form}] = n;
    return n;
}
API void search_order(void* h, int proto, i64 order) { ((Search*)h)->protos[proto].order = order; }
// the set a move was found for and the option of its shape; returns the set's size
API int search_move(void* h, int move, int* set, int* option) {
    const Move& m = ((Search*)h)->moves[move];
    std::copy(m.set, m.set + m.n, set);
    *option = m.option;
    return m.n;
}
// out: end, serial, weight, local states, rewrites, their ids in total, length of the circuit. 0 if a lookup failed.
API int search_pass(void* h, const int* seq, const int* ids, int n, const int* cuts, int n_cuts, i64* out) {
    Search* s = (Search*)h;
    if (!s->pass(seq, ids, n, cuts, n_cuts, 0)) return 0;
    i64 total = 0;
    for (auto& r : s->rewrites) total += r.old_ids.size() + r.new_ids.size();
    i64 v[7] = {s->end, s->serial, s->weight, s->states, (i64)s->rewrites.size(), total, (i64)s->prefix.size()};
    memcpy(out, v, sizeof v);
    return 1;
}
// heads: (move, number of old ids, number of new ids) per rewrite; ids: all of them in a row; circuit: protos
API void search_result(void* h, int* heads, int* ids, int* circuit) {
    Search* s = (Search*)h;
    for (auto& r : s->rewrites) {
        *heads++ = r.move; *heads++ = (int)r.old_ids.size(); *heads++ = (int)r.new_ids.size();
        for (int x : r.old_ids) *ids++ = x;
        for (int x : r.new_ids) *ids++ = x;
    }
    for (auto& e : s->prefix) *circuit++ = e.p;
}
