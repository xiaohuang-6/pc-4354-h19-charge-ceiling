/*
 * Fast Multi-Threaded Mehrotra NT PDIP SDP Solver (v4):
 *   - Uses dsyrk_ ('L', 'T') + dgemm_ lower-triangle strips -> 2x fewer flops in Schur assembly!
 *   - Uses omp_set_max_active_levels(1) + persistent Schur buffers -> zero nested-OMP crashes!
 *   - v4 polish: finer regularization ladder {1e-15..1e-7}, adaptive last_ri reset near small mu
 *     (prevents stale elevated reg from capping rp at ~7.6e-6!), and multi-step dsymv_ iterative
 *     refinement (up to 4 steps, stopping on plateau or <=1e-14 relative residual).
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <vector>

using namespace std;

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
             double* b, const int* ldb, int* info);
void dtrsm_(const char* side, const char* uplo, const char* transa, const char* diag,
            const int* m, const int* n, const double* alpha, const double* a, const int* lda,
            double* b, const int* ldb);
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
void dsyrk_(const char* uplo, const char* trans, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda,
            const double* beta, double* c, const int* ldc);
void dsymv_(const char* uplo, const int* n, const double* alpha, const double* a, const int* lda,
            const double* x, const int* incx, const double* beta, double* y, const int* incy);
void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a, const int* lda,
             double* s, double* u, const int* ldu, double* vt, const int* ldvt,
             double* work, const int* lwork, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
             double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
}

struct Triplet { int32_t i, r, c; double v; };

struct Block {
    int d;
    vector<double> B;
    vector<Triplet> trips;
    vector<int> i_offsets;
    vector<int> nz_i;
};

static inline void sym_mat(vector<double>& M, int d) {
    for (int j = 0; j < d; ++j)
        for (int i = j + 1; i < d; ++i) {
            double v = 0.5 * (M[i + j * d] + M[j + i * d]);
            M[i + j * d] = v;
            M[j + i * d] = v;
        }
}

static bool chol_mat(const vector<double>& A, int d, vector<double>& L) {
    L = A;
    char uplo = 'L';
    int info = 0;
    dpotrf_(&uplo, &d, L.data(), &d, &info);
    if (info != 0) return false;
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < j; ++i)
            L[i + j * d] = 0.0;
    return true;
}

static void mat_mul(const double* A, const double* B, double* C, int d, char tA = 'N', char tB = 'N', double alpha = 1.0, double beta = 0.0) {
    dgemm_(&tA, &tB, &d, &d, &d, &alpha, A, &d, B, &d, &beta, C, &d);
}

static bool compute_nt(const vector<double>& X, const vector<double>& S, int d,
                       vector<double>& G, vector<double>& Ginv, vector<double>& s_out) {
    vector<double> Lx, Ls;
    if (!chol_mat(X, d, Lx)) return false;
    if (!chol_mat(S, d, Ls)) return false;
    vector<double> M(d * d);
    mat_mul(Lx.data(), Ls.data(), M.data(), d, 'T', 'N');
    vector<double> U(d * d), Vt(d * d);
    s_out.assign(d, 0.0);
    char job = 'A';
    int lwork = -1, info = 0;
    double wq = 0;
    dgesvd_(&job, &job, &d, &d, M.data(), &d, s_out.data(), U.data(), &d, Vt.data(), &d, &wq, &lwork, &info);
    lwork = (int)wq + 64;
    vector<double> work(lwork);
    dgesvd_(&job, &job, &d, &d, M.data(), &d, s_out.data(), U.data(), &d, Vt.data(), &d, work.data(), &lwork, &info);
    if (info != 0) return false;
    G.assign(d * d, 0.0);
    mat_mul(Lx.data(), U.data(), G.data(), d, 'N', 'N');
    vector<double> Ut(d * d);
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < d; ++i)
            Ut[i + j * d] = U[j + i * d];
    char side = 'R', uplo = 'L', tr = 'N', diag = 'N';
    double one = 1.0;
    dtrsm_(&side, &uplo, &tr, &diag, &d, &d, &one, Lx.data(), &d, Ut.data(), &d);
    Ginv.assign(d * d, 0.0);
    for (int j = 0; j < d; ++j) {
        double inv_sq = 1.0 / sqrt(max(s_out[j], 1e-30));
        double sq = sqrt(max(s_out[j], 1e-30));
        for (int i = 0; i < d; ++i) {
            G[i + j * d] *= inv_sq;
            Ginv[j + i * d] = sq * Ut[j + i * d];
        }
    }
    return true;
}

static double max_step(const vector<vector<double>>& V, const vector<vector<double>>& dV, const vector<int>& dims) {
    double alpha = 1.0;
    int nb = (int)dims.size();
    #pragma omp parallel for reduction(min:alpha) schedule(dynamic)
    for (int k = 0; k < nb; ++k) {
        int d = dims[k];
        vector<double> L;
        if (!chol_mat(V[k], d, L)) { alpha = 0.0; continue; }
        vector<double> E = dV[k];
        char sideL = 'L', sideR = 'R', uplo = 'L', trN = 'N', trT = 'T', diag = 'N';
        double one = 1.0;
        dtrsm_(&sideL, &uplo, &trN, &diag, &d, &d, &one, L.data(), &d, E.data(), &d);
        dtrsm_(&sideR, &uplo, &trT, &diag, &d, &d, &one, L.data(), &d, E.data(), &d);
        sym_mat(E, d);
        vector<double> w(d);
        char jobz = 'N';
        int lwork = -1, liwork = -1, info = 0, iwq = 0;
        double wq = 0;
        dsyevd_(&jobz, &uplo, &d, E.data(), &d, w.data(), &wq, &lwork, &iwq, &liwork, &info);
        lwork = max(1, (int)wq + 16); liwork = max(1, iwq + 16);
        vector<double> work(lwork); vector<int> iwork(liwork);
        dsyevd_(&jobz, &uplo, &d, E.data(), &d, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info == 0 && w[0] < 0.0) {
            double a = -1.0 / w[0];
            if (a < alpha) alpha = a;
        }
    }
    return alpha;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s prob.bin sol.bin [max_iter=60] [tol=1e-9]\n", argv[0]);
        return 1;
    }
    int max_iter = (argc >= 4) ? atoi(argv[3]) : 60;
    double tol = (argc >= 5) ? atof(argv[4]) : 1e-9;

    FILE* fp = fopen(argv[1], "rb");
    if (!fp) { perror("open prob"); return 1; }
    int32_t m, nb;
    if (fread(&m, 4, 1, fp) != 1 || fread(&nb, 4, 1, fp) != 1) return 1;
    vector<double> c(m), rhs(m);
    if (fread(c.data(), 8, m, fp) != (size_t)m) return 1;
    for (int i = 0; i < m; ++i) rhs[i] = -c[i];

    vector<Block> blks(nb);
    vector<int> dims(nb);
    int n_tot = 0;
    double norm_b = 1.0;
    for (int k = 0; k < nb; ++k) {
        int32_t d, nnz;
        if (fread(&d, 4, 1, fp) != 1 || fread(&nnz, 4, 1, fp) != 1) return 1;
        dims[k] = d; n_tot += d; blks[k].d = d;
        blks[k].B.assign(d * d, 0.0);
        vector<double> Brow(d * d);
        if (fread(Brow.data(), 8, d * d, fp) != (size_t)(d * d)) return 1;
        for (int r = 0; r < d; ++r)
            for (int col = 0; col < d; ++col)
                blks[k].B[r + col * d] = Brow[r * d + col];
        sym_mat(blks[k].B, d);
        double nbk = 0;
        for (double v : blks[k].B) nbk += v * v;
        norm_b = max(norm_b, sqrt(nbk));
        blks[k].trips.resize(nnz);
        if (nnz > 0 && fread(blks[k].trips.data(), sizeof(Triplet), nnz, fp) != (size_t)nnz) return 1;
        sort(blks[k].trips.begin(), blks[k].trips.end(), [](const Triplet& a, const Triplet& b) {
            if (a.i != b.i) return a.i < b.i;
            if (a.r != b.r) return a.r < b.r;
            return a.c < b.c;
        });
        blks[k].i_offsets.assign(m + 1, 0);
        for (const auto& t : blks[k].trips) blks[k].i_offsets[t.i + 1]++;
        for (int i = 0; i < m; ++i) {
            if (blks[k].i_offsets[i + 1] > 0) blks[k].nz_i.push_back(i);
            blks[k].i_offsets[i + 1] += blks[k].i_offsets[i];
        }
    }
    fclose(fp);
    double norm_rhs = 0;
    for (double v : rhs) norm_rhs += v * v;
    norm_rhs = sqrt(norm_rhs);
    int n_threads = omp_get_max_threads();
    omp_set_max_active_levels(1);
    fprintf(stderr, "PDIP_V4: m=%d nb=%d n_tot=%d threads=%d norm_b=%.2f\n", m, nb, n_tot, n_threads, norm_b);
    fflush(stderr);

    vector<double> y(m, 0.0);
    vector<vector<double>> X(nb), S(nb);
    for (int k = 0; k < nb; ++k) {
        int d = dims[k];
        X[k].assign(d * d, 0.0);
        S[k].assign(d * d, 0.0);
        for (int i = 0; i < d; ++i) {
            X[k][i + i * d] = 1.0;
            S[k][i + i * d] = max(2.0, norm_b);
        }
    }

    // Persistent Schur buffers to avoid repeated OS page-faulting!
    vector<double> M_glob((size_t)m * m, 0.0), M_fac((size_t)m * m, 0.0);

    int last_ri = 0;
    static const int N_REG = 8;
    static const double r_tbl[N_REG] = {1e-15, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7};

    auto solve_schur = [&](const vector<vector<double>>& G,
                           const vector<double>& res_p,
                           const vector<vector<double>>& res_d,
                           const vector<vector<double>>& res_c,
                           double cur_mu, int cur_it,
                           vector<double>& dy,
                           vector<vector<double>>& dX,
                           vector<vector<double>>& dS) -> bool {
        double _tw0 = omp_get_wtime();
        fill(M_glob.begin(), M_glob.end(), 0.0);
        vector<double> rhs_glob = res_p;
        vector<vector<double>> rhs_loc(nb, vector<double>(m, 0.0));
        #pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < nb; ++k) {
            const Block& bk = blks[k];
            int d = bk.d, d2 = d * d;
            int mk = (int)bk.nz_i.size();
            if (mk == 0) continue;
            vector<double> GA((size_t)d2 * mk, 0.0);
            const double* Gk = G[k].data();
            for (int p = 0; p < mk; ++p) {
                int ii = bk.nz_i[p];
                int s0 = bk.i_offsets[ii], s1 = bk.i_offsets[ii + 1];
                double* col = GA.data() + (size_t)p * d2;
                if (s1 - s0 <= 2 * d) {
                    for (int t = s0; t < s1; ++t) {
                        int r = bk.trips[t].r, col_t = bk.trips[t].c;
                        double v = bk.trips[t].v;
                        for (int b = 0; b < d; ++b) {
                            double vg = v * Gk[col_t + b * d];
                            double* cb = col + b * d;
                            for (int a = 0; a < d; ++a) cb[a] += vg * Gk[r + a * d];
                        }
                    }
                } else {
                    vector<double> AG(d2, 0.0);
                    for (int t = s0; t < s1; ++t) {
                        int r = bk.trips[t].r, col_t = bk.trips[t].c;
                        double v = bk.trips[t].v;
                        for (int b = 0; b < d; ++b) AG[r + b * d] += v * Gk[col_t + b * d];
                    }
                    mat_mul(Gk, AG.data(), col, d, 'T', 'N');
                }
            }
            vector<double> tmp(d2), GRdG(d2);
            mat_mul(Gk, res_d[k].data(), tmp.data(), d, 'T', 'N');
            mat_mul(tmp.data(), Gk, GRdG.data(), d, 'N', 'N');
            for (int p = 0; p < mk; ++p) {
                int ii = bk.nz_i[p];
                const double* col = GA.data() + (size_t)p * d2;
                double acc = 0.0;
                for (int q = 0; q < d2; ++q) acc += col[q] * GRdG[q];
                int s0 = bk.i_offsets[ii], s1 = bk.i_offsets[ii + 1];
                for (int t = s0; t < s1; ++t)
                    acc -= bk.trips[t].v * res_c[k][bk.trips[t].r + bk.trips[t].c * d];
                rhs_loc[k][ii] = acc;
            }
            const auto& nzi = bk.nz_i;
            char uploL = 'L', trT = 'T', trN = 'N';
            double one = 1.0, zero = 0.0;
            const int CH = 1024;
            vector<double> C_diag((size_t)min(mk, CH) * min(mk, CH), 0.0);
            vector<double> C_sub;
            for (int q0 = 0; q0 < mk; q0 += CH) {
                int csz = min(CH, mk - q0);
                dsyrk_(&uploL, &trT, &csz, &d2, &one, GA.data() + (size_t)q0 * d2, &d2, &zero, C_diag.data(), &csz);
                int rrem = mk - (q0 + csz);
                if (rrem > 0) {
                    C_sub.assign((size_t)rrem * csz, 0.0);
                    dgemm_(&trT, &trN, &rrem, &csz, &d2, &one,
                           GA.data() + (size_t)(q0 + csz) * d2, &d2,
                           GA.data() + (size_t)q0 * d2, &d2, &zero, C_sub.data(), &rrem);
                }
                #pragma omp critical(acc_m_glob)
                {
                    for (int q = 0; q < csz; ++q) {
                        int iq = nzi[q0 + q];
                        double* Mcol = M_glob.data() + (size_t)iq * m;
                        const double* dcol = C_diag.data() + (size_t)q * csz;
                        for (int p = q; p < csz; ++p) Mcol[nzi[q0 + p]] += dcol[p];
                        if (rrem > 0) {
                            const double* scol = C_sub.data() + (size_t)q * rrem;
                            for (int p = 0; p < rrem; ++p) Mcol[nzi[q0 + csz + p]] += scol[p];
                        }
                    }
                }
            }
        }
        for (int k = 0; k < nb; ++k) {
            if (blks[k].nz_i.empty()) continue;
            for (int i = 0; i < m; ++i) rhs_glob[i] += rhs_loc[k][i];
        }
        double _tw1 = omp_get_wtime();
        double tr = 0.0;
        for (int i = 0; i < m; ++i) tr += M_glob[(size_t)i + (size_t)i * m];
        double diag_scale = max(1e-12, tr / max(1, m));
        char uplo = 'L';
        int info = -1, nrhs = 1;
        double used_reg = 0.0;
        int start_ri = max(0, last_ri - 1);
        if (cur_mu < 1e-3 && m <= 8000) start_ri = 0;
        else if (cur_it % 5 == 0 && last_ri > 0) start_ri = max(0, last_ri - 2);
        for (int ri = start_ri; ri < N_REG; ++ri) {
            memcpy(M_fac.data(), M_glob.data(), (size_t)m * m * sizeof(double));
            double reg = r_tbl[ri] * diag_scale;
            for (int i = 0; i < m; ++i) M_fac[(size_t)i + (size_t)i * m] += reg;
            dpotrf_(&uplo, &m, M_fac.data(), &m, &info);
            if (info == 0) { used_reg = reg; last_ri = ri; break; }
        }
        double _tw2 = omp_get_wtime();
        static int _n_prof = 0;
        if (_n_prof < 4) {
            fprintf(stderr, "  [PROF] assm=%.2fs chol=%.2fs (m=%d reg=%.1e ri=%d)\n", _tw1 - _tw0, _tw2 - _tw1, m, used_reg, last_ri);
            fflush(stderr);
            ++_n_prof;
        }
        if (info != 0) { fprintf(stderr, "Schur dpotrf failed info=%d\n", info); return false; }
        dy = rhs_glob;
        dpotrs_(&uplo, &m, &nrhs, M_fac.data(), &m, dy.data(), &m, &info);
        if (info != 0) return false;
        if (used_reg > 0.0 && m <= 15000) {
            double rhs_nrm_sq = 0.0;
            for (int i = 0; i < m; ++i) rhs_nrm_sq += rhs_glob[i] * rhs_glob[i];
            double rhs_nrm = max(1e-30, sqrt(rhs_nrm_sq));
            double prev_nrm = 1e99;
            vector<double> res_r(m), best_dy = dy;
            double m_one = -1.0, p_one = 1.0; int inc1 = 1;
            for (int ir = 0; ir < 4; ++ir) {
                res_r = rhs_glob;
                dsymv_(&uplo, &m, &m_one, M_glob.data(), &m, dy.data(), &inc1, &p_one, res_r.data(), &inc1);
                double r_sq = 0.0;
                for (int i = 0; i < m; ++i) r_sq += res_r[i] * res_r[i];
                double r_nrm = sqrt(r_sq);
                if (r_nrm < prev_nrm) { best_dy = dy; prev_nrm = r_nrm; }
                else break;
                if (r_nrm <= 1e-14 * rhs_nrm) break;
                dpotrs_(&uplo, &m, &nrhs, M_fac.data(), &m, res_r.data(), &m, &info);
                if (info != 0) break;
                for (int i = 0; i < m; ++i) dy[i] += res_r[i];
            }
            dy = best_dy;
        }
        dX.resize(nb); dS.resize(nb);
        #pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < nb; ++k) {
            const Block& bk = blks[k];
            int d = bk.d;
            dS[k] = res_d[k];
            for (const auto& t : bk.trips) dS[k][t.r + t.c * d] -= dy[t.i] * t.v;
            sym_mat(dS[k], d);
            vector<double> tmp(d * d), GdSG(d * d), WdSW(d * d);
            mat_mul(G[k].data(), dS[k].data(), tmp.data(), d, 'T', 'N');
            mat_mul(tmp.data(), G[k].data(), GdSG.data(), d, 'N', 'N');
            mat_mul(G[k].data(), GdSG.data(), tmp.data(), d, 'N', 'N');
            mat_mul(tmp.data(), G[k].data(), WdSW.data(), d, 'N', 'T');
            dX[k].resize(d * d);
            for (int q = 0; q < d * d; ++q) dX[k][q] = res_c[k][q] - WdSW[q];
            sym_mat(dX[k], d);
        }
        return true;
    };

    int status = 1;
    double final_cTy = 0, final_pObj = 0, final_gap = 1, final_rp = 1, final_rd = 1;
    double best_score = 1e99, best_cTy = 0, best_pObj = 0, best_gap = 1, best_rp = 1, best_rd = 1;
    vector<double> best_y = y; vector<vector<double>> best_X = X;
    for (int it = 0; it < max_iter; ++it) {
        double p_val = 0.0, d_val = 0.0, mu_sum = 0.0;
        for (int i = 0; i < m; ++i) d_val += rhs[i] * y[i];
        vector<double> res_p = rhs;
        vector<vector<double>> res_d(nb);
        double rd_sq = 0.0;
        for (int k = 0; k < nb; ++k) {
            const Block& bk = blks[k];
            int d = bk.d;
            for (int q = 0; q < d * d; ++q) { p_val += bk.B[q] * X[k][q]; mu_sum += X[k][q] * S[k][q]; }
            for (const auto& t : bk.trips) res_p[t.i] -= t.v * X[k][t.r + t.c * d];
            res_d[k] = bk.B;
            for (const auto& t : bk.trips) res_d[k][t.r + t.c * d] -= y[t.i] * t.v;
            for (int q = 0; q < d * d; ++q) { res_d[k][q] -= S[k][q]; rd_sq += res_d[k][q] * res_d[k][q]; }
        }
        double rp_sq = 0.0;
        for (double v : res_p) rp_sq += v * v;
        double rp = sqrt(rp_sq) / (1.0 + norm_rhs);
        double rd = sqrt(rd_sq) / (1.0 + norm_b);
        double gap = fabs(p_val - d_val) / (1.0 + fabs(p_val) + fabs(d_val));
        double mu = mu_sum / max(1, n_tot);
        double cTy = -d_val;
        double score = max(gap, max(rp, rd));
        if (score < best_score) {
            best_score = score; best_cTy = cTy; best_pObj = -p_val; best_gap = gap; best_rp = rp; best_rd = rd;
            best_y = y; best_X = X;
        }
        final_cTy = best_cTy; final_pObj = best_pObj; final_gap = best_gap; final_rp = best_rp; final_rd = best_rd;
        if (it % 5 == 0 || (gap < tol && max(rp, rd) < max(tol, 1e-6))) {
            fprintf(stderr, "  it=%2d cTy=%+.9f -p=%+.9f mu=%.2e rp=%.2e rd=%.2e gap=%.2e ri=%d\n",
                    it, cTy, -p_val, mu, rp, rd, gap, last_ri);
            fflush(stderr);
        }
        if (gap < tol && max(rp, rd) < max(tol, 1e-6) && mu < tol * 100) { status = 0; break; }

        vector<vector<double>> G(nb), Ginv(nb), s_vec(nb);
        bool nt_ok = true;
        #pragma omp parallel for schedule(dynamic) reduction(&&:nt_ok)
        for (int k = 0; k < nb; ++k) nt_ok = nt_ok && compute_nt(X[k], S[k], dims[k], G[k], Ginv[k], s_vec[k]);
        if (!nt_ok) { fprintf(stderr, "NT failed at it=%d\n", it); break; }

        vector<vector<double>> rc_aff(nb);
        for (int k = 0; k < nb; ++k) {
            rc_aff[k].resize(dims[k] * dims[k]);
            for (int q = 0; q < dims[k] * dims[k]; ++q) rc_aff[k][q] = -X[k][q];
        }
        vector<double> dy_a; vector<vector<double>> dX_a, dS_a;
        if (!solve_schur(G, res_p, res_d, rc_aff, mu, it, dy_a, dX_a, dS_a)) break;
        double ap = min(1.0, max_step(X, dX_a, dims));
        double ad = min(1.0, max_step(S, dS_a, dims));
        double mu_aff = 0.0;
        for (int k = 0; k < nb; ++k)
            for (int q = 0; q < dims[k] * dims[k]; ++q)
                mu_aff += (X[k][q] + ap * dX_a[k][q]) * (S[k][q] + ad * dS_a[k][q]);
        mu_aff /= max(1, n_tot);
        double sigma = pow(max(0.0, min(1.0, mu_aff / max(mu, 1e-30))), 3.0);
        if (min(ap, ad) < 0.05) sigma = max(sigma, 0.25);
        else if (min(ap, ad) < 0.2) sigma = max(sigma, 0.1);

        vector<vector<double>> rc_cor(nb);
        #pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < nb; ++k) {
            int d = dims[k];
            vector<double> tmp(d * d), dXa(d * d), dSa(d * d), cor(d * d, 0.0), prod(d * d);
            mat_mul(Ginv[k].data(), dX_a[k].data(), tmp.data(), d, 'N', 'N');
            mat_mul(tmp.data(), Ginv[k].data(), dXa.data(), d, 'N', 'T');
            mat_mul(G[k].data(), dS_a[k].data(), tmp.data(), d, 'T', 'N');
            mat_mul(tmp.data(), G[k].data(), dSa.data(), d, 'N', 'N');
            mat_mul(dXa.data(), dSa.data(), prod.data(), d, 'N', 'N');
            for (int j = 0; j < d; ++j) {
                double invDj = 1.0 / max(s_vec[k][j], 1e-30);
                for (int i = 0; i < d; ++i) {
                    double invDi = 1.0 / max(s_vec[k][i], 1e-30);
                    cor[i + j * d] = -0.5 * (prod[i + j * d] * invDj + invDi * prod[j + i * d]);
                }
                cor[j + j * d] += sigma * mu * invDj - s_vec[k][j];
            }
            sym_mat(cor, d);
            mat_mul(G[k].data(), cor.data(), tmp.data(), d, 'N', 'N');
            rc_cor[k].resize(d * d);
            mat_mul(tmp.data(), G[k].data(), rc_cor[k].data(), d, 'N', 'T');
            sym_mat(rc_cor[k], d);
        }
        vector<double> dy; vector<vector<double>> dX, dS;
        if (!solve_schur(G, res_p, res_d, rc_cor, mu, it, dy, dX, dS)) break;
        ap = min(1.0, 0.96 * max_step(X, dX, dims));
        ad = min(1.0, 0.96 * max_step(S, dS, dims));
        if (min(ap, ad) < 1e-12) { fprintf(stderr, "tiny step at it=%d\n", it); break; }
        for (int i = 0; i < m; ++i) y[i] += ad * dy[i];
        for (int k = 0; k < nb; ++k) {
            for (int q = 0; q < dims[k] * dims[k]; ++q) {
                X[k][q] += ap * dX[k][q];
                S[k][q] += ad * dS[k][q];
            }
            sym_mat(X[k], dims[k]); sym_mat(S[k], dims[k]);
        }
    }
    fprintf(stderr, "PDIP_DONE st=%d best_gap=%.2e best_rp=%.2e best_rd=%.2e cTy=%.9f\n",
            status, final_gap, final_rp, final_rd, final_cTy);
    fflush(stderr);

    FILE* fo = fopen(argv[2], "wb");
    if (!fo) { perror("open sol"); return 1; }
    int32_t st = status;
    fwrite(&m, 4, 1, fo); fwrite(&nb, 4, 1, fo); fwrite(&st, 4, 1, fo);
    double hdr[5] = {final_cTy, final_pObj, final_gap, final_rp, final_rd};
    fwrite(hdr, 8, 5, fo); fwrite(best_y.data(), 8, m, fo);
    for (int k = 0; k < nb; ++k) {
        int32_t d = dims[k]; fwrite(&d, 4, 1, fo);
        vector<double> Xrow(d * d);
        for (int r = 0; r < d; ++r)
            for (int col = 0; col < d; ++col)
                Xrow[r * d + col] = best_X[k][r + col * d];
        fwrite(Xrow.data(), 8, d * d, fo);
    }
    fclose(fo);
    return 0;
}
