// Original AnchorMap kernel excerpts, Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke.
// BSD-3-Clause; see ../../LICENSE-ANCHORMAP. Exact upstream rev 3739f4a4a420c603f40defa75b276526e3e6fa11.
// Minimal Ctx and C ABI wrappers solely for matched reference-stage qualification.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <functional>
struct Ctx{int64_t n,m;int L,kc=0;float alpha=1,mix=0;int fast_rcp=0,coherent=0,far_own=0,last_nout=0;double last_r=0,tl[4]={};const int64_t* rowptr;const int32_t* col;const float* P;const int32_t* assign=nullptr;const double* cntc=nullptr;std::vector<float>Bbuf,Abuf,ylm,gq;std::vector<double>gl;std::vector<int64_t>pts;};
void attraction(const Ctx& c, const float* y, float* out) {
    const float inv_dof = 1.0f / c.alpha;
#pragma omp parallel for schedule(dynamic, 2048)
    for (int64_t i = 0; i < c.n; ++i) {
        float a0 = 0.f, a1 = 0.f; const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) {
            const int32_t j = c.col[e];
            const float d0 = yi0 - y[2 * j], d1 = yi1 - y[2 * j + 1];
            const float f = c.P[e] / (1.f + (d0 * d0 + d1 * d1) * inv_dof);
            a0 += f * d0; a1 += f * d1;
        }
        out[2 * i] = a0; out[2 * i + 1] = a1;
    }
}
inline void kern_pair(double d2, double a, float& k, float& kk) {
    if (a == 1.0) { k = (float)(1.0 / (1.0 + d2)); kk = k * k; }
    else { const double w = std::pow(1.0 + d2 / a, -a); k = (float)w; kk = (float)std::pow(w, 1.0 + 1.0 / a); }
}
double repulsion2_exact(Ctx& c, const float* y, float* rep) {
    const int64_t n = c.n; const double a = c.alpha;
    std::vector<float> y0((size_t)n), y1((size_t)n);
    for (int64_t i = 0; i < n; ++i) { y0[i] = y[2 * i]; y1[i] = y[2 * i + 1]; }
    std::vector<float> f((size_t)2 * n);
    double zs = 0.0;
    const bool cauchy = a == 1.0;
#pragma omp parallel for reduction(+ : zs) schedule(dynamic, 64)
    for (int64_t i = 0; i < n; ++i) {
        const float a0 = y0[i], a1 = y1[i];
        float z = 0.f, f0 = 0.f, f1 = 0.f;
#if defined(__AVX2__) && defined(__FMA__)
        if (cauchy && c.fast_rcp) {
            cauchy_run(y0.data(), y1.data(), 0, n, a0, a1, z, f0, f1);
            z -= 1.f;                        // the self pair (k = 1, no force)
        } else
#endif
        if (cauchy) {
#pragma omp simd reduction(+ : z, f0, f1)
            for (int64_t j = 0; j < n; ++j) {
                const float d0 = a0 - y0[j], d1 = a1 - y1[j];
                const float k = j == i ? 0.f : 1.f / (1.f + d0 * d0 + d1 * d1), k2 = k * k;
                z += k; f0 += k2 * d0; f1 += k2 * d1;
            }
        } else {
            for (int64_t j = 0; j < n; ++j) {
                if (j == i) continue;
                const float d0 = a0 - y0[j], d1 = a1 - y1[j];
                float k_, kk_; kern_pair((double)d0 * d0 + (double)d1 * d1, a, k_, kk_);
                z += k_; f0 += kk_ * d0; f1 += kk_ * d1;
            }
        }
        f[2 * i] = f0; f[2 * i + 1] = f1; zs += z;
    }
    const double Z = std::max(zs, 1e-12); const float iz = (float)(1.0 / Z);
#pragma omp parallel for
    for (int64_t i = 0; i < 2 * n; ++i) rep[i] = f[i] * iz;
    c.last_nout = 0;
    return Z;
}
double inv_mean_r2(const float* y, int64_t n, int dim) {
    double s = 0;
#pragma omp parallel for reduction(+ : s)
    for (int64_t i = 0; i < n * dim; ++i) s += (double)y[i] * y[i];
    return (double)n / std::max(s, 1e-12);
}
inline double bulk(const float* yi, int dim, double far) {
    double r2 = 0; for (int d = 0; d < dim; ++d) r2 += (double)yi[d] * yi[d];
    return std::min(1.0, std::max(0.0, (4.0 - std::sqrt(r2 * far)) / 1.5));
}
void lmc_finish(Ctx& c, const float* y, double sa, double sb, double saa, double sbb, double sab, double tp1) {
    const int64_t m = c.m; const int L = c.L;
    const float* B = c.Bbuf.data(); const float* Ab = c.Abuf.data(); const float* yl = c.ylm.data();
    const double N_ = (double)m * L, ma = sa / N_, mb = sb / N_;
    const double na = std::sqrt(std::max(saa - sa * ma, 0.0)) + 1e-12, nb = std::sqrt(std::max(sbb - sb * mb, 0.0)) + 1e-12;
    const double r = (sab - sa * mb) / (na * nb);
    c.last_r = r;
    const float fma_ = (float)ma, fmb = (float)mb, fna = (float)na, fnb = (float)nb, fr = (float)r;
    float* gq = c.gq.data();
#if defined(__AVX2__) && defined(__FMA__)
    if (c.fast_rcp && L % 8 == 0 && L <= 256) {
        alignas(32) float lx[256], ly[256];
        for (int l = 0; l < L; ++l) { lx[l] = yl[2 * l]; ly[l] = yl[2 * l + 1]; }
        const __m256 C1 = _mm256_set1_ps(1.f / fnb), C2 = _mm256_set1_ps(fr / fna), C3 = _mm256_set1_ps(-0.5f / fna);
        const __m256 MB = _mm256_set1_ps(fmb), MA = _mm256_set1_ps(fma_), EPS = _mm256_set1_ps(1e-6f), TINY = _mm256_set1_ps(1e-9f);
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < m; ++q) {
            const int64_t i = c.pts[q];
            const __m256 Y0 = _mm256_set1_ps(y[2 * i]), Y1 = _mm256_set1_ps(y[2 * i + 1]);
            const float* Bq = B + q * L; const float* Aq = Ab + q * L;
            __m256 g0 = _mm256_setzero_ps(), g1 = g0;
            for (int l = 0; l < L; l += 8) {
                const __m256 d0 = _mm256_sub_ps(Y0, _mm256_load_ps(lx + l)), d1 = _mm256_sub_ps(Y1, _mm256_load_ps(ly + l));
                const __m256 av = _mm256_loadu_ps(Aq + l);
                const __m256 rr = _mm256_fmsub_ps(av, av, EPS);
                const __m256 ga = _mm256_mul_ps(C3, _mm256_fnmadd_ps(C2, _mm256_sub_ps(av, MA), _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(Bq + l), MB), C1)));
                __m256 cf = _mm256_mul_ps(ga, rcp_nr(_mm256_max_ps(_mm256_mul_ps(av, rr), _mm256_set1_ps(1e-30f))));
                cf = _mm256_and_ps(cf, _mm256_cmp_ps(rr, TINY, _CMP_GE_OQ));
                g0 = _mm256_fmadd_ps(cf, d0, g0); g1 = _mm256_fmadd_ps(cf, d1, g1);
            }
            gq[2 * q] = hsum8(g0); gq[2 * q + 1] = hsum8(g1);
        }
    } else
#endif
#pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q]; const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
        const float* Bq = B + q * L; const float* Aq = Ab + q * L;
        float g0 = 0.f, g1 = 0.f;
        const float c1 = 1.f / fnb, c2 = fr / fna, c3 = -0.5f / fna;
#pragma omp simd reduction(+ : g0, g1)
        for (int l = 0; l < L; ++l) {
            const float d0 = yi0 - yl[2 * l], d1 = yi1 - yl[2 * l + 1];
            const float av = Aq[l];
            const float rr = av * av - 1e-6f;                       // map distance (av = sqrt(rr + 1e-6))
            const float ga = c3 * ((Bq[l] - fmb) * c1 - c2 * (av - fma_));   // d(1 - corr)/dA / 2
            const float cf = rr < 1e-9f ? 0.f : ga / (av * rr);
            g0 += cf * d0; g1 += cf * d1;
        }
        gq[2 * q] = g0; gq[2 * q + 1] = g1;
    }
    const double tp2 = omp_get_wtime(); c.tl[2] += tp2 - tp1;
    // scatter (serial: duplicates add; m ~ 65k, cheap) + coherence
    double* g = c.gl.data();
    std::fill(c.gl.begin(), c.gl.end(), 0.0);
    std::vector<double> gm;
    if (c.coherent) gm.assign((size_t)2 * c.kc, 0.0);
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q];
        g[2 * i] += gq[2 * q]; g[2 * i + 1] += gq[2 * q + 1];
        if (c.coherent) { const int a = c.assign[i]; gm[2 * a] += gq[2 * q]; gm[2 * a + 1] += gq[2 * q + 1]; }
    }
    if (c.coherent) {
        const double far = c.far_own ? inv_mean_r2(y, c.n, 2) : 0.0;
#pragma omp parallel for
        for (int64_t i = 0; i < c.n; ++i) {
            const int a = c.assign[i];
            const double mix = c.mix * bulk(y + 2 * i, 2, far);
            g[2 * i] = (1 - mix) * g[2 * i] + mix * gm[2 * a] / c.cntc[a];
            g[2 * i + 1] = (1 - mix) * g[2 * i + 1] + mix * gm[2 * a + 1] / c.cntc[a];
        }
    }
    c.tl[3] += omp_get_wtime() - tp2;
}
void step(Ctx& c, float* y, float* upd, float* gains, const float* attr, const float* rep, const float* extra,
          bool has_extra, float exag, float mom, float lr) {
    const int64_t n = c.n;
    double s0 = 0, s1 = 0;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        for (int d = 0; d < 2; ++d) {
            float g = 4.f * (exag * attr[2 * i + d] - rep[2 * i + d]);
            if (has_extra) g += extra[2 * i + d];
            const float u = upd[2 * i + d];
            const bool same = ((g > 0) == (u > 0)) && g != 0 && u != 0;
            const float gn = same ? gains[2 * i + d] * 0.8f : gains[2 * i + d] + 0.2f;
            gains[2 * i + d] = std::max(gn, 0.01f);
            upd[2 * i + d] = mom * u - lr * gains[2 * i + d] * g;
        }
        const float nr = std::sqrt(upd[2 * i] * upd[2 * i] + upd[2 * i + 1] * upd[2 * i + 1]);
        if (nr > 5.f) { upd[2 * i] *= 5.f / nr; upd[2 * i + 1] *= 5.f / nr; }
        y[2 * i] += upd[2 * i]; y[2 * i + 1] += upd[2 * i + 1];
        s0 += y[2 * i]; s1 += y[2 * i + 1];
    }
    const float m0 = (float)(s0 / n), m1 = (float)(s1 / n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) { y[2 * i] -= m0; y[2 * i + 1] -= m1; }
}
extern "C" {
static inline float expn_(float x) {
    float t = -1.4426950409f * x; t = t < -126.0f ? -126.0f : t;
    const int32_t e = (int32_t)(t - 0.5f); const float f = t - (float)e;
    const float p = 1.0f + f * (0.6931471806f + f * (0.2402265070f + f * (0.0555041087f + f * (0.0096181291f + f * (0.0013333558f + f * 0.0001540353f)))));
    union { int32_t i; float f; } u{(e + 127) << 23};
    return p * u.f;
}
void an_perplexity_rows(int64_t n, int k, const float* dist, double perplexity, float* out, int nthreads) {
    const float target = (float)std::log(perplexity);
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> D((size_t)k);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* d = dist + i * k; float* dj = D.data(); float* o = out + i * k;
            const double d0 = (double)d[0] * d[0]; double mean = 0.0;
            for (int j = 0; j < k; ++j) mean += (double)d[j] * d[j] - d0;
            mean /= k;
            if (!(mean > 0)) { for (int j = 0; j < k; ++j) o[j] = 1.0f; continue; }      // all neighbours equally far
            for (int j = 0; j < k; ++j) dj[j] = (float)std::max(((double)d[j] * d[j] - d0) / mean, 0.0);
            float lo = 0.0f, hi = -1.0f, beta = 1.0f;                // hi < 0: no upper bound yet
            for (int it = 0; it < 48; ++it) {
                float z = 0.0f, hs = 0.0f;
#pragma omp simd reduction(+ : z, hs)
                for (int j = 0; j < k; ++j) { const float e = expn_(dj[j] * beta); z += e; hs += e * dj[j]; }
                const float h = std::log(z) + beta * hs / z;         // entropy of p = e / z
                if (std::fabs(h - target) < 1e-5f) break;
                if (h > target) lo = beta; else hi = beta;
                if (hi < 0 && beta > 1e12f) break;                   // ties: more nearest points than the perplexity
                beta = hi < 0 ? beta * 2 : (lo + hi) / 2;
            }
            float z = 0.0f;
#pragma omp simd reduction(+ : z)
            for (int j = 0; j < k; ++j) { o[j] = expn_(dj[j] * beta); z += o[j]; }
            const float sc = (float)k / z;
            for (int j = 0; j < k; ++j) o[j] *= sc;
        }
    }
}
void an_fuzzy_rows(int64_t n, int k, const float* dist, int kk, float* out, int nthreads) {
    const float target = std::log2((float)kk);
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> D((size_t)kk);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* d = dist + i * k; float* r = D.data(); double mean = 0.0;
            for (int j = 0; j < kk; ++j) mean += std::max((double)d[j] - d[0], 0.0);
            mean = mean > 0 ? mean / kk : 1.0;
            for (int j = 0; j < kk; ++j) r[j] = (float)(std::max((double)d[j] - d[0], 0.0) / mean);
            float lo = 0.0f, hi = -1.0f, beta = 1.0f;                // beta = mean / sigma
            for (int it = 0; it < 48; ++it) {
                float s = 0.0f;
#pragma omp simd reduction(+ : s)
                for (int j = 0; j < kk; ++j) s += expn_(r[j] * beta);
                if (std::fabs(s - target) < 1e-5f) break;
                if (s > target) lo = beta; else hi = beta;
                if (hi < 0 && beta > 1e12f) break;
                beta = hi < 0 ? beta * 2 : (lo + hi) / 2;
            }
            float* o = out + i * k;
            for (int j = 0; j < k; ++j) o[j] = j < kk ? expn_(r[j] * beta) : 0.f;
        }
    }
}
int64_t an_sym_blend(int64_t n, int k, const int64_t* idx, const double* w, double b, int64_t* rowptr_out,
                     int32_t* col_out, float* val_out, int32_t* ei_out, int nthreads) {
    std::vector<int64_t> deg((size_t)n, k);
    for (int64_t e = 0; e < n * k; ++e) deg[(size_t)idx[e]] += 1;
    std::vector<int64_t> rp((size_t)n + 1, 0);
    for (int64_t i = 0; i < n; ++i) rp[i + 1] = rp[i] + deg[i];
    const int64_t tot = rp[n];
    std::vector<int32_t> col((size_t)tot); std::vector<double> val((size_t)tot), sq((size_t)tot);      // int32: n < 2^31
    std::vector<int64_t> pos(rp.begin(), rp.end() - 1);
    for (int64_t i = 0; i < n; ++i)
        for (int t = 0; t < k; ++t) {
            const int64_t j = idx[i * k + t]; const double v = w[i * k + t];
            col[pos[i]] = (int32_t)j; val[pos[i]] = v; sq[pos[i]] = v * v; pos[i]++;
            col[pos[j]] = (int32_t)i; val[pos[j]] = v; sq[pos[j]] = v * v; pos[j]++;
        }
    std::vector<int64_t> cnt((size_t)n);
    double vsum = 0.0;
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<int64_t> ord; std::vector<int32_t> c2; std::vector<double> v2, q2;
#pragma omp for schedule(dynamic, 256) reduction(+ : vsum)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t a = rp[i], m0 = rp[i + 1] - a;
            ord.resize((size_t)m0);
            for (int64_t t = 0; t < m0; ++t) ord[t] = t;
            std::stable_sort(ord.begin(), ord.end(), [&](int64_t u, int64_t v) { return col[a + u] < col[a + v]; });
            c2.resize((size_t)m0); v2.resize((size_t)m0); q2.resize((size_t)m0);
            for (int64_t t = 0; t < m0; ++t) { c2[t] = col[a + ord[t]]; v2[t] = val[a + ord[t]]; q2[t] = sq[a + ord[t]]; }
            int64_t m = 0;
            for (int64_t t = 0; t < m0; ++t) {
                if (m > 0 && c2[t] == col[a + m - 1]) { val[a + m - 1] += v2[t]; sq[a + m - 1] += q2[t]; }
                else { col[a + m] = c2[t]; val[a + m] = v2[t]; sq[a + m] = q2[t]; ++m; }
            }
            for (int64_t t = 0; t < m; ++t) {
                const double s_ = val[a + t]; const double g = std::sqrt(std::max((s_ * s_ - sq[a + t]) * 0.5, 0.0));
                const double v = (1.0 - b) * s_ * 0.5 + b * g;
                val[a + t] = v; vsum += v;
            }
            cnt[i] = m;
        }
    }
    int64_t ce = 0; for (int64_t i = 0; i < n; ++i) ce += cnt[i];
    const double thr = 1e-3 * (vsum / (double)std::max<int64_t>(ce, 1));
    rowptr_out[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        int64_t kept = 0;
        for (int64_t t = 0; t < cnt[i]; ++t) kept += val[rp[i] + t] > thr;
        rowptr_out[i + 1] = rowptr_out[i] + kept;
    }
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t i = 0; i < n; ++i) {
        int64_t p = rowptr_out[i];
        for (int64_t t = 0; t < cnt[i]; ++t) {
            const double v = val[rp[i] + t];
            if (v > thr) { col_out[p] = col[rp[i] + t]; val_out[p] = (float)v; ei_out[p] = (int32_t)i; ++p; }
        }
    }
    return rowptr_out[n];
}
double oracle_rep(int64_t n,const float*y,float alpha,float*r){Ctx c;c.n=n;c.alpha=alpha;return repulsion2_exact(c,y,r);}
void oracle_attr(int64_t n,const float*y,const int64_t*rp,const int32_t*col,const float*P,float alpha,float*r){Ctx c;c.n=n;c.alpha=alpha;c.rowptr=rp;c.col=col;c.P=P;attraction(c,y,r);}
double oracle_lmc(int64_t n,const float*y,int64_t m,int L,const int64_t*pts,const int64_t*lm,const float*b,float*out){
Ctx c;c.n=n;c.m=m;c.L=L;c.pts.assign(pts,pts+m);c.Bbuf.assign(b,b+m*L);c.Abuf.resize(m*L);c.ylm.resize(2*L);c.gq.resize(2*m);c.gl.resize(2*n);
for(int j=0;j<L;j++){c.ylm[2*j]=y[2*lm[j]];c.ylm[2*j+1]=y[2*lm[j]+1];}
double sa=0,sb=0,saa=0,sbb=0,sab=0;
for(int64_t q=0;q<m;q++){float ta=0,tb=0,taa=0,tbb=0,tab=0;for(int j=0;j<L;j++){float dx=y[2*pts[q]]-c.ylm[2*j],dy=y[2*pts[q]+1]-c.ylm[2*j+1];float av=std::sqrt(std::sqrt(dx*dx+dy*dy)+1e-6f),bv=b[q*L+j];c.Abuf[q*L+j]=av;ta+=av;tb+=bv;taa+=av*av;tbb+=bv*bv;tab+=av*bv;}sa+=ta;sb+=tb;saa+=taa;sbb+=tbb;sab+=tab;}
lmc_finish(c,y,sa,sb,saa,sbb,sab,omp_get_wtime());for(int64_t i=0;i<2*n;i++)out[i]=(float)c.gl[i];return c.last_r;}
void oracle_step(int64_t n,float*y,float*u,float*g,const float*a,const float*r,const float*extra,float exag,float mom,float lr){Ctx c;c.n=n;step(c,y,u,g,a,r,extra,true,exag,mom,lr);}
}

