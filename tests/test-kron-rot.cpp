// CPU test of the online Kronecker rotation (GGML_OP_KRON_ROT, arXiv 2606.13054) and of the per-row shift
// (GGML_OP_ROW_SHIFT).
//
//  T1  kron_rot against the full matrix (R1 kron R2) in double             (F32 and F16, several shapes)
//  T2  the path built from existing ops (unfused branch) against the same full matrix
//  T3  row_shift against a double reference, with broadcast over slots/tokens
//  T4  weight convention: W' = W (R1 kron R2)^T  =>  W' (R x) == W x   (R orthogonal)
//  T5  asymmetric quantizer: (W' - mu 1^T)(R x) + mu * sum(R x) == W' (R x)
//  T6  bit-exact identity: kron_rot(x, I, I) == x and row_shift(y, 0, x) == y
//  T7  (informative) error of W x with W' quantized to TQ1_0R_1024 / TQ1_0, with and without a random rotation
//  T8  (informative) fused against composite rotation in front of a quantized product
//  T9  a ubatch without output rows builds and computes an empty graph
//
// Exit status 0 if everything passes. Usage: test-kron-rot [n_threads]

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_threads = 4;

static void check(bool ok, const std::string & what, double val, double tol) {
    printf("  [%s] %-58s %.3e (tolerance %.1e)\n", ok ? " ok " : "FAIL", what.c_str(), val, tol);
    if (!ok) {
        g_fail++;
    }
}

struct ctx_guard {
    ggml_context * ctx;
    explicit ctx_guard(size_t mb) {
        ggml_init_params p = { mb * 1024 * 1024, nullptr, false };
        ctx = ggml_init(p);
    }
    ~ctx_guard() { ggml_free(ctx); }
};

static void compute(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, g_threads);
}

static void fill_uniform(std::vector<float> & v, std::mt19937 & rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(rng);
}

// random orthogonal n x n matrix (Gram-Schmidt in double on a Gaussian one), row-major
static std::vector<double> orthogonal(int n, std::mt19937 & rng) {
    std::normal_distribution<double> d(0.0, 1.0);
    std::vector<double> q((size_t) n * n);
    for (auto & x : q) x = d(rng);
    for (int i = 0; i < n; ++i) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < i; ++j) {
                double dot = 0;
                for (int k = 0; k < n; ++k) dot += q[i*n + k] * q[j*n + k];
                for (int k = 0; k < n; ++k) q[i*n + k] -= dot * q[j*n + k];
            }
        }
        double nn = 0;
        for (int k = 0; k < n; ++k) nn += q[i*n + k] * q[i*n + k];
        nn = std::sqrt(nn);
        for (int k = 0; k < n; ++k) q[i*n + k] /= nn;
    }
    return q;
}

static ggml_tensor * new_mat(ggml_context * ctx, ggml_type type, int n, const std::vector<float> & v) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, type, n, n);
    if (type == GGML_TYPE_F16) {
        ggml_fp16_t * d = (ggml_fp16_t *) t->data;
        for (size_t i = 0; i < v.size(); ++i) d[i] = ggml_fp32_to_fp16(v[i]);
    } else {
        memcpy(t->data, v.data(), v.size() * sizeof(float));
    }
    return t;
}

// values as the kernel sees them (rounded to fp16 for F16)
static std::vector<double> as_seen(ggml_type type, const std::vector<float> & v) {
    std::vector<double> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        r[i] = type == GGML_TYPE_F16 ? (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(v[i])) : (double) v[i];
    }
    return r;
}

static double rel_err(const float * a, const std::vector<double> & ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += (a[i] - ref[i]) * (a[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// reference: y = (R1 kron R2) x on consecutive blocks of n1*n2, with the FULL matrix
static std::vector<double> kron_ref(const std::vector<double> & R1, int n1, const std::vector<double> & R2, int n2,
                                    const std::vector<float> & x, int64_t K, int64_t rows) {
    const int B = n1 * n2;
    std::vector<double> y((size_t) (K * rows), 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t blk = 0; blk < K / B; ++blk) {
            const float * xb = x.data() + r*K + blk*B;
            double * yb = y.data() + r*K + blk*B;
            for (int row = 0; row < B; ++row) {
                const int i = row / n2, j = row % n2;
                double acc = 0;
                for (int col = 0; col < B; ++col) {
                    const int a = col / n2, b = col % n2;
                    acc += R1[i*n1 + a] * R2[j*n2 + b] * xb[col];
                }
                yb[row] = acc;
            }
        }
    }
    return y;
}

// same graph as the unfused branch of llm_graph_context::build_kron_rot
static ggml_tensor * kron_composite(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * r1, ggml_tensor * r2) {
    const int64_t n1 = r1->ne[0], n2 = r2->ne[0];
    const int64_t nb = ggml_nelements(cur) / (n1 * n2);
    if (r1->type != GGML_TYPE_F32) { r1 = ggml_cast(ctx, r1, GGML_TYPE_F32); }
    if (r2->type != GGML_TYPE_F32) { r2 = ggml_cast(ctx, r2, GGML_TYPE_F32); }
    ggml_tensor * x = ggml_reshape_3d(ctx, cur, n2, n1, nb);
    ggml_tensor * t = ggml_mul_mat(ctx, r2, x);
    t = ggml_cont(ctx, ggml_transpose(ctx, t));
    ggml_tensor * y = ggml_mul_mat(ctx, r1, t);
    y = ggml_cont(ctx, ggml_transpose(ctx, y));
    return ggml_reshape_4d(ctx, y, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

static void test_kron(ggml_type tr, int n1, int n2, int64_t K, int64_t rows, std::mt19937 & rng) {
    ctx_guard g(256);
    std::vector<float> r1v((size_t) n1*n1), r2v((size_t) n2*n2), xv((size_t) (K*rows));
    fill_uniform(r1v, rng); fill_uniform(r2v, rng); fill_uniform(xv, rng);
    ggml_tensor * r1 = new_mat(g.ctx, tr, n1, r1v);
    ggml_tensor * r2 = new_mat(g.ctx, tr, n2, r2v);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, rows);
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));

    ggml_tensor * y  = ggml_kron_rot(g.ctx, x, r1, r2);
    compute(g.ctx, y);
    const auto ref = kron_ref(as_seen(tr, r1v), n1, as_seen(tr, r2v), n2, xv, K, rows);
    char buf[160];
    snprintf(buf, sizeof(buf), "T1 kron_rot %s %dx%d K=%lld rows=%lld vs full", ggml_type_name(tr), n1, n2, (long long) K, (long long) rows);
    check(rel_err((const float *) y->data, ref) < 2e-6, buf, rel_err((const float *) y->data, ref), 2e-6);

    ggml_tensor * yc = kron_composite(g.ctx, x, r1, r2);
    compute(g.ctx, yc);
    const double tol = 2e-6;   // R converted to F32 as in the graph (unfused branch)
    snprintf(buf, sizeof(buf), "T2 composite %s %dx%d K=%lld vs full", ggml_type_name(tr), n1, n2, (long long) K);
    check(rel_err((const float *) yc->data, ref) < tol, buf, rel_err((const float *) yc->data, ref), tol);
}

static void test_row_shift(int64_t N, int64_t K, std::array<int64_t, 3> ny, std::array<int64_t, 3> nm,
                           std::array<int64_t, 3> nx, std::mt19937 & rng) {
    ctx_guard g(256);
    ggml_tensor * y  = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, N, ny[0], ny[1], ny[2]);
    ggml_tensor * mu = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, N, nm[0], nm[1], nm[2]);
    ggml_tensor * x  = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, K, nx[0], nx[1], nx[2]);
    for (ggml_tensor * t : {y, mu, x}) {
        std::vector<float> v(ggml_nelements(t));
        fill_uniform(v, rng);
        memcpy(t->data, v.data(), v.size() * sizeof(float));
    }
    ggml_tensor * out = ggml_row_shift(g.ctx, y, mu, x);
    compute(g.ctx, out);
    std::vector<double> ref((size_t) ggml_nelements(out));
    const float * Y = (const float *) y->data, * M = (const float *) mu->data, * X = (const float *) x->data;
    for (int64_t i3 = 0; i3 < ny[2]; ++i3) for (int64_t i2 = 0; i2 < ny[1]; ++i2) for (int64_t i1 = 0; i1 < ny[0]; ++i1) {
        const int64_t xo = (((i3 % nx[2]) * nx[1] + (i2 % nx[1])) * nx[0] + (i1 % nx[0])) * K;
        const int64_t mo = (((i3 % nm[2]) * nm[1] + (i2 % nm[1])) * nm[0] + (i1 % nm[0])) * N;
        const int64_t yo = ((i3 * ny[1] + i2) * ny[0] + i1) * N;
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += X[xo + k];
        for (int64_t r = 0; r < N; ++r) ref[yo + r] = Y[yo + r] + (double) M[mo + r] * s;
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "T3 row_shift N=%lld K=%lld y=[%lld,%lld,%lld] mu=[%lld,%lld,%lld] x=[%lld,%lld,%lld]",
        (long long) N, (long long) K, (long long) ny[0], (long long) ny[1], (long long) ny[2],
        (long long) nm[0], (long long) nm[1], (long long) nm[2], (long long) nx[0], (long long) nx[1], (long long) nx[2]);
    const double e = rel_err((const float *) out->data, ref);
    check(e < 1e-5, buf, e, 1e-5);
}

// W' = W R^T in double (R = R1 kron R2, orthogonal), row-major [M, K]
static std::vector<double> rotate_weight(const std::vector<float> & W, int64_t M, int64_t K,
                                         const std::vector<double> & R1, int n1, const std::vector<double> & R2, int n2) {
    const int B = n1 * n2;
    std::vector<double> Wp((size_t) (M*K), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t blk = 0; blk < K / B; ++blk) {
            // row of W' in the block: W'[m, row] = sum_col W[m, col] R[row, col]
            for (int row = 0; row < B; ++row) {
                const int i = row / n2, j = row % n2;
                double acc = 0;
                for (int col = 0; col < B; ++col) {
                    acc += (double) W[m*K + blk*B + col] * R1[i*n1 + col / n2] * R2[j*n2 + col % n2];
                }
                Wp[m*K + blk*B + row] = acc;
            }
        }
    }
    return Wp;
}

static void test_convention(int n1, int n2, int64_t K, int64_t M, int64_t T, std::mt19937 & rng) {
    ctx_guard g(512);
    const auto R1 = orthogonal(n1, rng), R2 = orthogonal(n2, rng);
    std::vector<float> W((size_t) (M*K)), xv((size_t) (K*T));
    fill_uniform(W, rng); fill_uniform(xv, rng);
    const auto Wp = rotate_weight(W, M, K, R1, n1, R2, n2);

    std::vector<float> r1f(R1.begin(), R1.end()), r2f(R2.begin(), R2.end());
    ggml_tensor * r1 = new_mat(g.ctx, GGML_TYPE_F32, n1, r1f);
    ggml_tensor * r2 = new_mat(g.ctx, GGML_TYPE_F32, n2, r2f);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, T);
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));
    ggml_tensor * w  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, M);
    for (size_t i = 0; i < Wp.size(); ++i) ((float *) w->data)[i] = (float) Wp[i];

    // y_ref = W x (ORIGINAL weight, activation not rotated)
    std::vector<double> ref((size_t) (M*T));
    for (int64_t t = 0; t < T; ++t) for (int64_t m = 0; m < M; ++m) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += (double) W[m*K + k] * xv[t*K + k];
        ref[t*M + m] = acc;
    }
    ggml_tensor * xr = ggml_kron_rot(g.ctx, x, r1, r2);
    ggml_tensor * y  = ggml_mul_mat(g.ctx, w, xr);
    compute(g.ctx, y);
    char buf[160];
    snprintf(buf, sizeof(buf), "T4 W' (R x) == W x   %dx%d K=%lld M=%lld T=%lld", n1, n2, (long long) K, (long long) M, (long long) T);
    double e = rel_err((const float *) y->data, ref);
    check(e < 1e-5, buf, e, 1e-5);

    // T5: per-row shift. mu = mean of the row of W'; W'' = W' - mu 1^T
    ggml_tensor * mu = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, M);
    ggml_tensor * w2 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, M);
    for (int64_t m = 0; m < M; ++m) {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += Wp[m*K + k];
        const double mean = s / K + 0.25;   // moved on purpose: the shift is not zero
        ((float *) mu->data)[m] = (float) mean;
        for (int64_t k = 0; k < K; ++k) ((float *) w2->data)[m*K + k] = (float) (Wp[m*K + k] - mean);
    }
    ggml_tensor * y2 = ggml_row_shift(g.ctx, ggml_mul_mat(g.ctx, w2, xr), mu, xr);
    compute(g.ctx, y2);
    snprintf(buf, sizeof(buf), "T5 (W'-mu)(R x) + mu*sum(R x) == W x   K=%lld", (long long) K);
    e = rel_err((const float *) y2->data, ref);
    check(e < 1e-5, buf, e, 1e-5);
}

static void test_identity(int n1, int n2, int64_t K, int64_t rows, std::mt19937 & rng) {
    ctx_guard g(64);
    std::vector<float> I1((size_t) n1*n1, 0.0f), I2((size_t) n2*n2, 0.0f);
    for (int i = 0; i < n1; ++i) I1[i*n1 + i] = 1.0f;
    for (int i = 0; i < n2; ++i) I2[i*n2 + i] = 1.0f;
    ggml_tensor * r1 = new_mat(g.ctx, GGML_TYPE_F16, n1, I1);
    ggml_tensor * r2 = new_mat(g.ctx, GGML_TYPE_F16, n2, I2);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, rows);
    std::vector<float> xv((size_t) (K*rows));
    fill_uniform(xv, rng, -100.0f, 100.0f);
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));
    ggml_tensor * y = ggml_kron_rot(g.ctx, x, r1, r2);
    ggml_tensor * mu = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, K);
    memset(mu->data, 0, ggml_nbytes(mu));
    ggml_tensor * z = ggml_row_shift(g.ctx, y, mu, y);
    compute(g.ctx, z);
    const bool same_y = memcmp(y->data, x->data, ggml_nbytes(x)) == 0;
    const bool same_z = memcmp(z->data, x->data, ggml_nbytes(x)) == 0;
    char buf[160];
    snprintf(buf, sizeof(buf), "T6 bit-exact identity: kron_rot(x, I, I) == x   %dx%d K=%lld", n1, n2, (long long) K);
    check(same_y, buf, same_y ? 0.0 : 1.0, 0.0);
    snprintf(buf, sizeof(buf), "T6 bit-exact identity: row_shift(y, 0, y) == y");
    check(same_z, buf, same_z ? 0.0 : 1.0, 0.0);
}

// informative: relative error of W x when W' (rotated) is quantized, against W quantized without rotation
static void info_quant(ggml_type tq, int n1, int n2, int64_t K, int64_t M, std::mt19937 & rng) {
    ctx_guard g(512);
    const auto R1 = orthogonal(n1, rng), R2 = orthogonal(n2, rng);
    std::vector<float> W((size_t) (M*K)), xv((size_t) K);
    // heavy-tailed (Laplacian) weights, as in real models
    std::exponential_distribution<float> ex(1.0f);
    std::bernoulli_distribution sg(0.5);
    for (auto & v : W) v = (sg(rng) ? 1.0f : -1.0f) * ex(rng) * 0.02f;
    fill_uniform(xv, rng);
    const auto Wp = rotate_weight(W, M, K, R1, n1, R2, n2);
    std::vector<float> Wpf(Wp.begin(), Wp.end());

    std::vector<double> ref((size_t) M);
    for (int64_t m = 0; m < M; ++m) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += (double) W[m*K + k] * xv[k];
        ref[m] = acc;
    }
    auto run = [&](const std::vector<float> & src, bool rot) {
        ggml_tensor * w = ggml_new_tensor_2d(g.ctx, tq, K, M);
        ggml_quantize_chunk(tq, src.data(), w->data, 0, M, K, nullptr);
        std::vector<float> r1f(R1.begin(), R1.end()), r2f(R2.begin(), R2.end());
        ggml_tensor * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, 1);
        memcpy(x->data, xv.data(), xv.size() * sizeof(float));
        ggml_tensor * in = rot ? ggml_kron_rot(g.ctx, x, new_mat(g.ctx, GGML_TYPE_F16, n1, r1f), new_mat(g.ctx, GGML_TYPE_F16, n2, r2f)) : x;
        ggml_tensor * y = ggml_mul_mat(g.ctx, w, in);
        compute(g.ctx, y);
        return rel_err((const float *) y->data, ref);
    };
    const double e0 = run(W, false), e1 = run(Wpf, true);
    printf("  [info] T7 %-12s K=%lld M=%lld  rel. error of W x: no rotation %.4f, random R %dx%d %.4f\n",
        ggml_type_name(tq), (long long) K, (long long) M, e0, n1, n2, e1);
}

// informative: same quantized weight, activation rotated by the fused kernel or by the composite path.
// The two activations differ by ~1e-7; this measures how much of it goes through the quantized product.
static void info_fused_vs_composite(ggml_type tq, int n1, int n2, int64_t K, int64_t M, std::mt19937 & rng) {
    ctx_guard g(512);
    const auto R1 = orthogonal(n1, rng), R2 = orthogonal(n2, rng);
    std::vector<float> W((size_t) (M*K)), xv((size_t) K);
    fill_uniform(W, rng); fill_uniform(xv, rng);
    std::vector<float> r1f(R1.begin(), R1.end()), r2f(R2.begin(), R2.end());
    ggml_tensor * r1 = new_mat(g.ctx, GGML_TYPE_F16, n1, r1f);
    ggml_tensor * r2 = new_mat(g.ctx, GGML_TYPE_F16, n2, r2f);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, 1);
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));
    ggml_tensor * w  = ggml_new_tensor_2d(g.ctx, tq, K, M);
    ggml_quantize_chunk(tq, W.data(), w->data, 0, M, K, nullptr);
    ggml_tensor * xa = ggml_kron_rot(g.ctx, x, r1, r2);
    ggml_tensor * xb = kron_composite(g.ctx, x, r1, r2);
    ggml_tensor * ya = ggml_mul_mat(g.ctx, w, xa);
    ggml_tensor * yb = ggml_mul_mat(g.ctx, w, xb);
    compute(g.ctx, ya); compute(g.ctx, yb);
    std::vector<double> ref(M), xref(K);
    for (int64_t i = 0; i < M; ++i) ref[i] = ((const float *) ya->data)[i];
    for (int64_t i = 0; i < K; ++i) xref[i] = ((const float *) xa->data)[i];
    printf("  [info] T8 %-12s K=%lld: fused vs composite activation rel %.2e -> quantized output rel %.2e\n",
        ggml_type_name(tq), (long long) K, rel_err((const float *) xb->data, xref), rel_err((const float *) yb->data, ref));
}

// wide ffn_down (K = 12288 = 3 blocks of 64x64) in a ubatch without output rows: at the last layer the graph keeps
// only the output tokens, and a ubatch may have none (x and y with ne[1] = 0). Must build and compute an empty
// graph (regression test: y->ne[1] % x->ne[1] raised SIGFPE).
static void test_empty_rows(int n1, int n2, int64_t K, int64_t N, std::mt19937 & rng) {
    ctx_guard g(256);
    std::vector<float> r1v((size_t) n1*n1), r2v((size_t) n2*n2), muv((size_t) N);
    fill_uniform(r1v, rng); fill_uniform(r2v, rng); fill_uniform(muv, rng);
    ggml_tensor * r1 = new_mat(g.ctx, GGML_TYPE_F32, n1, r1v);
    ggml_tensor * r2 = new_mat(g.ctx, GGML_TYPE_F32, n2, r2v);
    ggml_tensor * mu = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N);
    memcpy(mu->data, muv.data(), muv.size() * sizeof(float));
    ggml_tensor * w  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, 0);
    ggml_tensor * xr = ggml_kron_rot(g.ctx, x, r1, r2);
    ggml_tensor * y  = ggml_mul_mat(g.ctx, w, xr);
    ggml_tensor * out = ggml_row_shift(g.ctx, y, mu, xr);
    compute(g.ctx, out);
    char buf[160];
    snprintf(buf, sizeof(buf), "T9 empty rows: row_shift(W (R x), mu, R x) with 0 tokens  %dx%d K=%lld", n1, n2, (long long) K);
    const bool ok = out->ne[0] == N && out->ne[1] == 0 && ggml_nelements(out) == 0;
    check(ok, buf, ok ? 0.0 : 1.0, 0.0);
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        g_threads = std::max(1, atoi(argv[1]));
    }
    ggml_cpu_init();
    std::mt19937 rng(20261013);

    printf("T1/T2 Kronecker rotation\n");
    for (ggml_type tr : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_kron(tr, 64, 64, 4096, 2, rng);
        test_kron(tr, 32, 64, 2048, 3, rng);
        test_kron(tr, 64, 32, 2048, 1, rng);
        test_kron(tr, 16, 32,  512, 8, rng);
        test_kron(tr,  8,  8,  256, 5, rng);   // block repeated 4 times
        test_kron(tr,  3,  5,   30, 4, rng);
        test_kron(tr, 64, 64, 12288, 3, rng);   // K = 3*4096, three 64x64 blocks
    }
    printf("T3 per-row shift\n");
    test_row_shift(2048, 4096, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, rng);
    test_row_shift( 512, 2048, {8, 5, 1}, {8, 5, 1}, {1, 5, 1}, rng);
    test_row_shift(  17,  300, {3, 2, 2}, {1, 2, 1}, {3, 1, 2}, rng);
    printf("T4/T5 convention of the rotated weight, and shift\n");
    test_convention(16, 32, 512, 64, 3, rng);
    test_convention(32, 64, 2048, 32, 2, rng);
    test_convention(64, 64, 12288, 16, 3, rng);   // three blocks (K = 12288)
    printf("T6 identity\n");
    test_identity(64, 64, 4096, 3, rng);
    test_identity(32, 64, 2048, 2, rng);
    test_identity(16, 32,  512, 8, rng);
    test_identity(64, 64, 12288, 3, rng);
    printf("T9 ubatch without output rows\n");
    test_empty_rows(64, 64, 12288, 4096, rng);
    test_empty_rows(32, 64,  2048, 512, rng);
    printf("T7/T8 informative (quantization)\n");
    info_quant(GGML_TYPE_TQ1_0,       16, 32,  512, 256, rng);
    info_quant(GGML_TYPE_TQ1_0R_1024, 32, 64, 2048, 128, rng);
    info_fused_vs_composite(GGML_TYPE_TQ1_0R_1024, 32, 64, 2048, 256, rng);
    info_fused_vs_composite(GGML_TYPE_TQ1_0,       16, 32,  512, 256, rng);
    info_fused_vs_composite(GGML_TYPE_Q8_0,        32, 64, 2048, 256, rng);
    info_fused_vs_composite(GGML_TYPE_F16,         32, 64, 2048, 256, rng);

    printf("%s: %d failed\n", g_fail ? "FAILED" : "ALL OK", g_fail);
    return g_fail ? 1 : 0;
}
