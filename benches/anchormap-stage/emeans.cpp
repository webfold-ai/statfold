// Original AnchorMap kernel excerpts, Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke.
// BSD-3-Clause; see ../../LICENSE-ANCHORMAP. Exact upstream rev 3739f4a4a420c603f40defa75b276526e3e6fa11.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
static void em_assign(const float* x, int64_t n, int D, const float* c, int k, int64_t* out, int nthreads) {
    std::vector<float> cn((size_t)k), cT((size_t)D * k);
    for (int j = 0; j < k; ++j) { float s = 0.f; for (int t = 0; t < D; ++t) { s += c[(size_t)j * D + t] * c[(size_t)j * D + t]; cT[(size_t)t * k + j] = c[(size_t)j * D + t]; } cn[j] = s; }
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> acc((size_t)k);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            std::fill(acc.begin(), acc.end(), 0.f);
            const float* xi = x + i * D;
            for (int t = 0; t < D; ++t) {
                const float xv = xi[t]; const float* ct = cT.data() + (size_t)t * k;
#pragma omp simd
                for (int j = 0; j < k; ++j) acc[j] += xv * ct[j];
            }
            float best = INFINITY; int bj = 0;
            for (int j = 0; j < k; ++j) { const float v = cn[j] - 2.f * acc[j]; if (v < best) { best = v; bj = j; } }
            out[i] = bj;
        }
    }
}
extern "C" {
void an_assign(const float* x, int64_t n, int D, const float* c, int k, int64_t* out, int nthreads) {
    em_assign(x, n, D, c, k, out, nthreads);
}
void an_emeans_epochs(const float* base, int64_t nb, int D, const int64_t* rows, int64_t nr, const int64_t* perms,
                      int epochs, int batch, float* c, float* N, float* S, int k, int nthreads) {
    const int64_t steps = (int64_t)epochs * std::max<int64_t>(1, nr / batch); int64_t t = 0;
    std::vector<int64_t> ab((size_t)(rows ? nb : std::min<int64_t>(batch, nr)));
    std::vector<float> cnt((size_t)k), sm((size_t)k * D), bx;
    if (!rows) bx.resize((size_t)std::min<int64_t>(batch, nr) * D);
    const int64_t stop = nr >= batch ? nr - batch + 1 : 1;
    for (int ep = 0; ep < epochs; ++ep) {
        const int64_t* perm = perms + (int64_t)ep * nr;
        for (int64_t s = 0; s < stop; s += batch) {
            const int64_t bsz = std::min<int64_t>(batch, nr - s);
            std::fill(cnt.begin(), cnt.end(), 0.f); std::fill(sm.begin(), sm.end(), 0.f);
            if (rows) {
                em_assign(base, nb, D, c, k, ab.data(), nthreads);           // every distinct row once
                for (int64_t q = 0; q < bsz; ++q) {
                    const int64_t r = rows[perm[s + q]]; const int64_t j = ab[r]; cnt[j] += 1.f;
                    for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += base[r * D + u];
                }
            } else {
                for (int64_t q = 0; q < bsz; ++q) std::memcpy(bx.data() + q * D, base + perm[s + q] * D, sizeof(float) * D);
                em_assign(bx.data(), bsz, D, c, k, ab.data(), nthreads);
                for (int64_t q = 0; q < bsz; ++q) {
                    const int64_t j = ab[q]; cnt[j] += 1.f;
                    for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += bx[q * D + u];
                }
            }
            const double alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + std::cos(M_PI * (double)t / (double)steps))); ++t;
            const float al = (float)alpha;
            for (int j = 0; j < k; ++j) {
                N[j] = (1 - al) * N[j] + al * cnt[j];
                for (int u = 0; u < D; ++u) {
                    S[(size_t)j * D + u] = (1 - al) * S[(size_t)j * D + u] + al * sm[(size_t)j * D + u];
                    c[(size_t)j * D + u] = S[(size_t)j * D + u] / std::max(N[j], 1e-10f);
                }
            }
        }
    }
}
void an_group_sums(const float* x, int64_t n, int D, const int64_t* rows, const int64_t* lab, int k, double* sm, double* cnt) {
    std::memset(sm, 0, sizeof(double) * (size_t)k * D); std::memset(cnt, 0, sizeof(double) * (size_t)k);
    for (int64_t q = 0; q < n; ++q) {
        const int64_t r = rows ? rows[q] : q; const int64_t j = lab[q]; cnt[j] += 1.0;
        for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += x[r * D + u];
    }
}
}

