/*
 * Ultra-fast exact C++ word-class & D4/D2/D2_diag/D1 symmetry-block generator for H19 (v2).
 * Adds exact site-centered reflection modes 10_3s, 11_3s, 10_4s, 11_4s, 12_4s (2x smaller!)
 * using exact sublattice sign flip sub -> (ssgn * sub + sub_of(ax, ay)) % N_SUB!
 * Zero floating point in class generation, normal ordering, or commutator tables.
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

struct Op { int8_t t, s, x, y; };
using Mon = vector<Op>;
using Poly = vector<pair<int64_t, Mon>>;

static inline int op_key(const Op& o) {
    return (int(o.t) << 22) | ((int(o.x) + 64) << 14) | ((int(o.y) + 64) << 6) | int(o.s);
}

static int sort_mon(Op* m, int n) {
    int sgn = 1;
    for (int i = 1; i < n; ++i)
        for (int j = i; j > 0 && op_key(m[j]) < op_key(m[j - 1]); --j) {
            swap(m[j], m[j - 1]);
            sgn = -sgn;
        }
    for (int i = 1; i < n; ++i)
        if (op_key(m[i]) == op_key(m[i - 1])) return 0;
    return sgn;
}

static pair<int, int> shift_mon(Op* m, int n) {
    if (n == 0) return {0, 0};
    int ax = m[0].x, ay = m[0].y;
    for (int i = 1; i < n; ++i)
        if (m[i].x < ax || (m[i].x == ax && m[i].y < ay)) { ax = m[i].x; ay = m[i].y; }
    for (int i = 0; i < n; ++i) { m[i].x -= ax; m[i].y -= ay; }
    return {ax, ay};
}

static inline int mod_pos(int a, int m) { int r = a % m; return r < 0 ? r + m : r; }

struct GMat { int a, b, c, d, ssgn; };
static const GMat G_D4[8] = {
    {1,0,0,1,1}, {-1,0,0,1,1}, {1,0,0,-1,1}, {-1,0,0,-1,1},
    {0,1,1,0,1}, {0,-1,1,0,1}, {0,1,-1,0,1}, {0,-1,-1,0,1}
};
static const GMat G_D2[4] = {{1,0,0,1,1}, {-1,0,0,1,1}, {1,0,0,-1,1}, {-1,0,0,-1,1}};
static const GMat G_D2_SUBX[4] = {{1,0,0,1,1}, {-1,0,0,1,-1}, {1,0,0,-1,1}, {-1,0,0,-1,-1}};
static const GMat G_D2_DIAG[4] = {{1,0,0,1,1}, {0,1,1,0,1}, {-1,0,0,-1,-1}, {0,-1,-1,0,-1}};
static const GMat G_D1y[2] = {{1,0,0,1,1}, {1,0,0,-1,1}};
static const GMat G_D1d[2] = {{1,0,0,1,1}, {0,1,1,0,1}};

static string MODE;
static int N_SUB = 2;
static int N_ACT_SUB = 2;
static bool DO_SHIFT = true;
static vector<GMat> G_LIST;

static int sub_of(int x, int y) {
    if (MODE == "pipi") return mod_pos(x + y, 2);
    if (MODE == "pi0") return mod_pos(x, 2);
    if (MODE == "10_3" || MODE == "10_3s") return mod_pos(x, 3);
    if (MODE == "11_3" || MODE == "11_3s") return mod_pos(x + y, 3);
    if (MODE == "10_4" || MODE == "10_4s") return mod_pos(x, 4);
    if (MODE == "11_4" || MODE == "11_4s") return mod_pos(x + y, 4);
    if (MODE == "12_4" || MODE == "12_4s") return mod_pos(x + 2 * y, 4);
    return 0; // pw
}

struct MKey {
    uint64_t w[8];
    uint8_t sub;
    bool operator==(const MKey& o) const { return sub == o.sub && memcmp(w, o.w, sizeof(w)) == 0; }
};
struct MKeyHash {
    size_t operator()(const MKey& k) const {
        uint64_t h = 1469598103934665603ULL ^ k.sub;
        for (int i = 0; i < 8; ++i) { h ^= k.w[i]; h *= 1099511628211ULL; h ^= h >> 29; }
        return h;
    }
};

static MKey pack_key(const Op* m, int n, int sub) {
    MKey k;
    memset(&k, 0, sizeof(k));
    k.sub = (uint8_t)sub;
    uint8_t b[64]; memset(b, 0, sizeof(b));
    b[0] = (uint8_t)n;
    for (int i = 0; i < n; ++i) {
        b[1 + 3 * i] = (uint8_t)((m[i].t << 1) | m[i].s) + 1;
        b[2 + 3 * i] = (uint8_t)(m[i].x + 64);
        b[3 + 3 * i] = (uint8_t)(m[i].y + 64);
    }
    memcpy(k.w, b, 64);
    return k;
}

static bool key_less(const MKey& a, const MKey& b) {
    int c = memcmp(a.w, b.w, sizeof(a.w));
    if (c != 0) return c < 0;
    return a.sub < b.sub;
}

static unordered_map<MKey, pair<int, int>, MKeyHash> cls_cache;
static unordered_map<MKey, int, MKeyHash> cls_ids;
static vector<pair<Mon, int>> cls_list;

static pair<int, int> canon_cls(const Op* mm, int n, int sub, bool register_new = true) {
    if (n == 0) return {0, 1};
    int q = 0, sz = 0;
    for (int i = 0; i < n; ++i) {
        int c = (mm[i].t == 0 ? 1 : -1);
        q += c;
        sz += (mm[i].s == 0 ? c : -c);
    }
    if (q != 0 || sz != 0) return {-1, 0};

    Op tmp[20];
    copy(mm, mm + n, tmp);
    int ss = sort_mon(tmp, n);
    if (!ss) return {-1, 0};
    int s0 = sub;
    if (DO_SHIFT) {
        auto sh = shift_mon(tmp, n);
        s0 = mod_pos(sub + sub_of(sh.first, sh.second), N_SUB);
    }
    MKey k0 = pack_key(tmp, n, s0);
    auto cit = cls_cache.find(k0);
    if (cit != cls_cache.end()) return {cit->second.first, ss * cit->second.second};

    bool have = false, zero = false;
    MKey best;
    Op best_m[20];
    int best_sub = 0, bs = 0;
    for (int hc = 0; hc < 2; ++hc) {
        for (const auto& g : G_LIST) {
            for (int sf = 0; sf < 2; ++sf) {
                Op r[20];
                for (int i = 0; i < n; ++i) {
                    Op o = hc ? tmp[n - 1 - i] : tmp[i];
                    if (hc) o.t ^= 1;
                    int nx = g.a * o.x + g.b * o.y;
                    int ny = g.c * o.x + g.d * o.y;
                    o.x = (int8_t)nx; o.y = (int8_t)ny;
                    o.s ^= (int8_t)sf;
                    r[i] = o;
                }
                int s = sort_mon(r, n);
                if (!s) { zero = true; break; }
                int csub = s0;
                if (DO_SHIFT) {
                    auto sh = shift_mon(r, n);
                    csub = mod_pos(g.ssgn * s0 + sub_of(sh.first, sh.second), N_SUB);
                }
                MKey kr = pack_key(r, n, csub);
                if (!have || key_less(kr, best)) {
                    best = kr; copy(r, r + n, best_m); best_sub = csub; bs = s; zero = false; have = true;
                } else if (kr == best && s != bs) {
                    zero = true;
                }
            }
        }
    }
    if (zero) {
        if (register_new) cls_cache[k0] = {-1, 0};
        return {-1, 0};
    }
    auto it = cls_ids.find(best);
    int cid;
    if (it == cls_ids.end()) {
        if (!register_new) return {-2, 0};
        cid = (int)cls_list.size();
        cls_ids[best] = cid;
        cls_list.push_back({Mon(best_m, best_m + n), best_sub});
    } else {
        cid = it->second;
    }
    pair<int, int> res_tmp = {cid, bs};
    if (register_new) cls_cache[k0] = res_tmp;
    return {cid, ss * bs};
}

static unordered_map<MKey, int, MKeyHash> ti_ids;
static int ti_cls_of(const Mon& m_in) {
    int n = (int)m_in.size();
    if (n == 0) return 1;
    Op tmp[20];
    copy(m_in.begin(), m_in.end(), tmp);
    int ss = sort_mon(tmp, n);
    if (!ss) return 0;
    bool have = false, zero = false;
    MKey best;
    int bs = 0;
    for (int hc = 0; hc < 2; ++hc) {
        for (int gi = 0; gi < 8; ++gi) {
            const auto& g = G_D4[gi];
            for (int sf = 0; sf < 2; ++sf) {
                Op r[20];
                for (int i = 0; i < n; ++i) {
                    Op o = hc ? tmp[n - 1 - i] : tmp[i];
                    if (hc) o.t ^= 1;
                    int nx = g.a * o.x + g.b * o.y;
                    int ny = g.c * o.x + g.d * o.y;
                    o.x = (int8_t)nx; o.y = (int8_t)ny;
                    o.s ^= (int8_t)sf;
                    r[i] = o;
                }
                int s = sort_mon(r, n);
                if (!s) return 0;
                shift_mon(r, n);
                MKey kr = pack_key(r, n, 0);
                if (!have || key_less(kr, best)) { best = kr; bs = s; zero = false; have = true; }
                else if (kr == best && s != bs) zero = true;
            }
        }
    }
    if (zero) return 0;
    auto it = ti_ids.find(best);
    if (it != ti_ids.end()) return it->second * ss * bs;
    int id = (int)ti_ids.size() + 2;
    ti_ids[best] = id;
    return id * ss * bs;
}

static Mon adj_mon(const Mon& m) {
    Mon r(m.rbegin(), m.rend());
    for (auto& o : r) o.t ^= 1;
    return r;
}

static Poly adj_poly(const Poly& A) {
    Poly R; R.reserve(A.size());
    for (const auto& t : A) {
        Mon m = adj_mon(t.second);
        int s = sort_mon(m.data(), (int)m.size());
        if (s) R.push_back({t.first * s, m});
    }
    return R;
}

static void mul_mon_cls(const Mon& a, const Mon& b, int64_t coef, int sub, map<int, int64_t>& out) {
    int ka = 0, kb = 0;
    while (ka < (int)a.size() && a[ka].t == 0) ++ka;
    while (kb < (int)b.size() && b[kb].t == 0) ++kb;
    int la = (int)a.size() - ka, lb = (int)b.size() - kb;
    int q = (ka + kb) - (la + lb);
    if (q != 0) return;
    int sz = 0;
    for (const auto& o : a) sz += (o.t == 0 ? 1 : -1) * (o.s == 0 ? 1 : -1);
    for (const auto& o : b) sz += (o.t == 0 ? 1 : -1) * (o.s == 0 ? 1 : -1);
    if (sz != 0) return;

    int pa[16], pb[16], nc = 0;
    for (int i = 0; i < la; ++i)
        for (int j = 0; j < kb; ++j)
            if (a[ka + i].s == b[j].s && a[ka + i].x == b[j].x && a[ka + i].y == b[j].y) {
                pa[nc] = i; pb[nc] = j; ++nc;
            }
    for (int mask = 0; mask < (1 << nc); ++mask) {
        int ca = 0, cb = 0, sq[24], p = 0;
        for (int k = 0; k < nc; ++k) {
            if ((mask >> k) & 1) {
                if ((ca & (1 << pa[k])) || (cb & (1 << pb[k]))) { p = -1; break; }
                ca |= (1 << pa[k]); cb |= (1 << pb[k]);
                sq[p++] = pa[k]; sq[p++] = la + pb[k];
            }
        }
        if (p < 0) continue;
        Op m[20]; int n = 0;
        for (int i = 0; i < ka; ++i) m[n++] = a[i];
        for (int j = 0; j < kb; ++j) if (!((cb >> j) & 1)) { sq[p++] = la + j; m[n++] = b[j]; }
        for (int i = 0; i < la; ++i) if (!((ca >> i) & 1)) { sq[p++] = i; m[n++] = a[ka + i]; }
        for (int j = 0; j < lb; ++j) m[n++] = b[kb + j];
        int sgn = 1;
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < i; ++j)
                if (sq[j] > sq[i]) sgn = -sgn;
        auto cr = canon_cls(m, n, sub, true);
        if (cr.first >= 0) {
            int64_t nv = out[cr.first] + coef * sgn * cr.second;
            if (nv == 0) out.erase(cr.first);
            else out[cr.first] = nv;
        }
    }
}

static void mul_poly_cls(const Poly& A, const Poly& B, int sub, map<int, int64_t>& out) {
    for (const auto& ta : A)
        for (const auto& tb : B)
            mul_mon_cls(ta.second, tb.second, ta.first * tb.first, sub, out);
}

static bool read_poly(Poly& p) {
    int nt;
    if (scanf("%d", &nt) != 1) return false;
    p.resize(nt);
    for (int i = 0; i < nt; ++i) {
        long long c; int k;
        if (scanf("%lld %d", &c, &k) != 2) return false;
        p[i].first = c; p[i].second.resize(k);
        for (int j = 0; j < k; ++j) {
            int t, s, x, y;
            if (scanf("%d %d %d %d", &t, &s, &x, &y) != 4) return false;
            p[i].second[j] = {(int8_t)t, (int8_t)s, (int8_t)x, (int8_t)y};
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mode> <out_prefix>\n", argv[0]);
        return 1;
    }
    MODE = argv[1];
    string prefix = argv[2];
    DO_SHIFT = (MODE != "pw");
    if (MODE == "pipi" || MODE == "pw") G_LIST.assign(G_D4, G_D4 + 8);
    else if (MODE == "pi0") G_LIST.assign(G_D2, G_D2 + 4);
    else if (MODE == "10_3" || MODE == "10_4" || MODE == "12_4") G_LIST.assign(G_D1y, G_D1y + 2);
    else if (MODE == "11_3" || MODE == "11_4") G_LIST.assign(G_D1d, G_D1d + 2);
    else if (MODE == "10_3s" || MODE == "10_4s" || MODE == "12_4s") G_LIST.assign(G_D2_SUBX, G_D2_SUBX + 4);
    else if (MODE == "11_3s" || MODE == "11_4s") G_LIST.assign(G_D2_DIAG, G_D2_DIAG + 4);
    else { fprintf(stderr, "Unknown mode %s\n", MODE.c_str()); return 1; }

    if (MODE == "pipi" || MODE == "pi0") { N_SUB = 2; N_ACT_SUB = 2; }
    else if (MODE == "10_3" || MODE == "11_3") { N_SUB = 3; N_ACT_SUB = 3; }
    else if (MODE == "10_3s" || MODE == "11_3s") { N_SUB = 3; N_ACT_SUB = 2; }
    else if (MODE == "10_4" || MODE == "11_4" || MODE == "12_4") { N_SUB = 4; N_ACT_SUB = 4; }
    else if (MODE == "10_4s" || MODE == "11_4s" || MODE == "12_4s") { N_SUB = 4; N_ACT_SUB = 3; }
    else { N_SUB = 1; N_ACT_SUB = 1; }

    MKey k_one = pack_key(nullptr, 0, 0);
    cls_ids[k_one] = 0;
    cls_list.push_back({Mon(), 0});

    int n_ops;
    if (scanf("%d", &n_ops) != 1) return 1;
    vector<Poly> O(n_ops), P(n_ops), Od(n_ops), Pd(n_ops);
    for (int i = 0; i < n_ops; ++i) {
        if (!read_poly(O[i]) || !read_poly(P[i])) return 1;
        Od[i] = adj_poly(O[i]);
        Pd[i] = adj_poly(P[i]);
        for (auto& t : Pd[i]) t.first = -t.first;
    }
    int n_stat;
    if (scanf("%d", &n_stat) != 1) return 1;
    vector<Poly> S(n_stat);
    for (int i = 0; i < n_stat; ++i) if (!read_poly(S[i])) return 1;

    int n_even;
    if (scanf("%d", &n_even) != 1) return 1;
    vector<Poly> E(n_even), Ed(n_even);
    for (int i = 0; i < n_even; ++i) {
        if (!read_poly(E[i])) return 1;
        Ed[i] = adj_poly(E[i]);
    }

    FILE* fb = fopen((prefix + "_blocks.bin").c_str(), "wb");
    auto emit_entry = [&](int bid, int sub, int a, int b, const map<int, int64_t>& d) {
        if (d.empty()) return;
        int32_t hdr[5] = {bid, sub, a, b, (int32_t)d.size()};
        fwrite(hdr, 4, 5, fb);
        for (const auto& kv : d) {
            int64_t rec[2] = {kv.first, kv.second};
            fwrite(rec, 8, 2, fb);
        }
    };

    for (int sub = 0; sub < N_ACT_SUB; ++sub) {
        for (int a = 0; a < n_ops; ++a) {
            for (int b = a; b < n_ops; ++b) {
                map<int, int64_t> d0, d1;
                mul_poly_cls(Od[a], O[b], sub, d0);
                emit_entry(0, sub, a, b, d0);
                mul_poly_cls(O[a], Od[b], sub, d1);
                emit_entry(1, sub, a, b, d1);
            }
            for (int b = 0; b < n_ops; ++b) {
                map<int, int64_t> d2, d3;
                mul_poly_cls(Od[a], P[b], sub, d2);
                emit_entry(2, sub, a, b, d2);
                mul_poly_cls(O[a], Pd[b], sub, d3);
                emit_entry(3, sub, a, b, d3);
            }
        }
        for (int a = 0; a < n_even; ++a) {
            for (int b = a; b < n_even; ++b) {
                map<int, int64_t> de;
                mul_poly_cls(Ed[a], E[b], sub, de);
                emit_entry(4, sub, a, b, de);
            }
        }
        fprintf(stderr, "sub=%d done: classes=%zu\n", sub, cls_list.size());
    }
    fclose(fb);

    vector<int> id_nup(N_SUB);
    vector<vector<pair<int, int64_t>>> h_sub(N_SUB);
    Op nup_m[2] = {{0,0,0,0}, {1,0,0,0}};
    Op dbl_m[4] = {{0,0,0,0}, {0,1,0,0}, {1,0,0,0}, {1,1,0,0}};
    int dirs[4][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
    for (int sub = 0; sub < N_SUB; ++sub) {
        auto rn = canon_cls(nup_m, 2, sub, true);
        id_nup[sub] = rn.first;
        map<int, int64_t> hd;
        auto rd = canon_cls(dbl_m, 4, sub, true);
        hd[rd.first] += -8 * rd.second;
        for (int k = 0; k < 4; ++k) {
            Op hm[2] = {{0,0,0,0}, {1,0,(int8_t)dirs[k][0],(int8_t)dirs[k][1]}};
            auto rh = canon_cls(hm, 2, sub, true);
            if (rh.first >= 0) hd[rh.first] += -2 * rh.second;
        }
        for (const auto& kv : hd) if (kv.second) h_sub[sub].push_back(kv);
    }

    size_t n_cls = cls_list.size();
    FILE* fe = fopen((prefix + "_eqs.txt").c_str(), "w");
    FILE* fsg = fopen((prefix + "_su2_gens.txt").c_str(), "w");
    int n_eq_stat = 0, n_eq_su2 = 0;
    for (int sub = 0; sub < N_ACT_SUB; ++sub) {
        for (const auto& st : S) {
            map<int, int64_t> d;
            bool ok = true;
            for (const auto& t : st) {
                auto cr = canon_cls(t.second.data(), (int)t.second.size(), sub, false);
                if (cr.first == -2) { ok = false; break; }
                if (cr.first >= 0) {
                    int64_t nv = d[cr.first] + t.first * cr.second;
                    if (nv == 0) d.erase(cr.first); else d[cr.first] = nv;
                }
            }
            if (ok && !d.empty()) {
                fprintf(fe, "0 %zu", d.size());
                for (const auto& kv : d) fprintf(fe, " %d %lld", kv.first, (long long)kv.second);
                fprintf(fe, "\n");
                ++n_eq_stat;
            }
        }
    }
    unordered_map<MKey, int, MKeyHash> seen_as;
    for (size_t i = 0; i < n_cls; ++i) {
        const Mon& m = cls_list[i].first;
        int sub = cls_list[i].second;
        int n = (int)m.size();
        for (int p = 0; p < n; ++p) {
            if ((m[p].t == 0 && m[p].s == 0) || (m[p].t == 1 && m[p].s == 1)) {
                Op As[20]; copy(m.begin(), m.end(), As);
                As[p].s ^= 1;
                if (!sort_mon(As, n)) continue;
                int as_sub = sub;
                if (DO_SHIFT) { auto sh = shift_mon(As, n); as_sub = mod_pos(sub + sub_of(sh.first, sh.second), N_SUB); }
                MKey ka = pack_key(As, n, as_sub);
                if (seen_as.count(ka)) continue;
                seen_as[ka] = 1;
                map<int, int64_t> d;
                bool ok = true;
                for (int q = 0; q < n; ++q) {
                    int sg = 0;
                    if (As[q].t == 0 && As[q].s == 1) sg = 1;
                    else if (As[q].t == 1 && As[q].s == 0) sg = -1;
                    if (!sg) continue;
                    Op B[20]; copy(As, As + n, B);
                    B[q].s ^= 1;
                    int s = sort_mon(B, n);
                    if (!s) continue;
                    auto cr = canon_cls(B, n, as_sub, false);
                    if (cr.first == -2) { ok = false; break; }
                    if (cr.first >= 0) {
                        int64_t nv = d[cr.first] + sg * s * cr.second;
                        if (nv == 0) d.erase(cr.first); else d[cr.first] = nv;
                    }
                }
                if (ok && !d.empty()) {
                    fprintf(fe, "1 %zu", d.size());
                    for (const auto& kv : d) fprintf(fe, " %d %lld", kv.first, (long long)kv.second);
                    fprintf(fe, "\n");
                    fprintf(fsg, "%d %d", as_sub, n);
                    for (int qi = 0; qi < n; ++qi) fprintf(fsg, " %d %d %d %d", As[qi].t, As[qi].s, As[qi].x, As[qi].y);
                    fprintf(fsg, "\n");
                    ++n_eq_su2;
                }
            }
        }
    }
    fclose(fsg);
    fclose(fe);

    FILE* fm = fopen((prefix + "_meta.txt").c_str(), "w");
    fprintf(fm, "%zu %d %d %d %d\n", n_cls, N_SUB, n_ops, n_even, N_ACT_SUB);
    for (int sub = 0; sub < N_SUB; ++sub) fprintf(fm, "%d%c", id_nup[sub], sub + 1 == N_SUB ? '\n' : ' ');
    for (int sub = 0; sub < N_SUB; ++sub) {
        fprintf(fm, "%zu", h_sub[sub].size());
        for (const auto& kv : h_sub[sub]) fprintf(fm, " %d %lld", kv.first, (long long)kv.second);
        fprintf(fm, "\n");
    }
    if (MODE == "pw") {
        for (size_t i = 0; i < n_cls; ++i)
            fprintf(fm, "%d%c", ti_cls_of(cls_list[i].first), i + 1 == n_cls ? '\n' : ' ');
    }
    fclose(fm);

    FILE* fc = fopen((prefix + "_classes.txt").c_str(), "w");
    for (size_t i = 0; i < n_cls; ++i) {
        const auto& m = cls_list[i].first;
        fprintf(fc, "%d %zu", cls_list[i].second, m.size());
        for (const auto& o : m) fprintf(fc, " %d %d %d %d", o.t, o.s, o.x, o.y);
        fprintf(fc, "\n");
    }
    fclose(fc);
    fprintf(stderr, "DONE mode=%s classes=%zu n_stat_eq=%d n_su2_eq=%d\n", MODE.c_str(), n_cls, n_eq_stat, n_eq_su2);
    return 0;
}
