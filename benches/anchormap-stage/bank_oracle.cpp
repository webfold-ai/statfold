// Original AnchorMap build_bank and RNG excerpts, Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke.
// BSD-3-Clause; see ../../LICENSE-ANCHORMAP; upstream rev 3739f4a4a420c603f40defa75b276526e3e6fa11.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
struct Rng {                  // xoshiro128+ style splitmix64 stream
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    inline uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                             z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
    inline int64_t below(int64_t n) { return (int64_t)((unsigned __int128)next() * (uint64_t)n >> 64); }
};
struct Ctx{int64_t n; int D,bank_L,bank_ranked=0,rank_global=1,gk=0;float geo_w=0;const float*x;const float*G=nullptr;const int32_t*ga=nullptr;Rng rng;std::vector<int32_t>bank_lm;std::vector<float>bank,xsq,lut;float lut_lo,lut_inv;Ctx(uint64_t seed):rng(seed){}};
static void build_bank(Ctx& c) {
    const int64_t n = c.n; const int D = c.D, BL = c.bank_L;
    c.bank_lm.resize(BL);
    for (int b = 0; b < BL; ++b) c.bank_lm[b] = (int32_t)c.rng.below(n);
    std::vector<float> LT((size_t)D * BL), lsq(BL);
    for (int b = 0; b < BL; ++b) {
        const float* xl = c.x + (int64_t)c.bank_lm[b] * D; float s_ = 0.f;
        for (int t = 0; t < D; ++t) { LT[(size_t)t * BL + b] = xl[t]; s_ += xl[t] * xl[t]; }
        lsq[b] = s_;
    }
    c.bank.resize((size_t)n * BL);
    const float* lt = LT.data(); const float* xsq = c.xsq.data();
#pragma omp parallel
    {
        std::vector<float> acc(BL);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            std::fill(acc.begin(), acc.end(), 0.f);
            const float* xi = c.x + i * D; float* a = acc.data();
            for (int t = 0; t < D; ++t) {
                const float xv = xi[t]; const float* r = lt + (size_t)t * BL;
#pragma omp simd
                for (int b = 0; b < BL; ++b) a[b] += xv * r[b];
            }
            float* out = c.bank.data() + (size_t)i * BL;
            for (int b = 0; b < BL; ++b) {
                const float ss = xsq[i] + lsq[b];
                float d2 = ss - 2.f * a[b];
                if (d2 < 1e-3f * ss) {
                    float e2 = 0.f; const float* xl = c.x + (int64_t)c.bank_lm[b] * D;
                    for (int t = 0; t < D; ++t) { const float e = xi[t] - xl[t]; e2 += e * e; }
                    d2 = e2;
                }
                out[b] = std::max(d2, 0.f);
            }
        }
    }
    c.bank_ranked = 0;
    if (c.rank_global) {
        // store the data side as its global rank (the same transform as the point-LMC pass: v = sqrt(sqrt(d2) + 1e-6),
        // rank = empirical CDF over point / landmark pairs, here from the whole bank, so every step is a fresh sample
        // at the cost of a reused one)
        const int NL = 16385; const size_t NB = c.bank.size();
        float* bk = c.bank.data();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            float* r = bk + (size_t)i * BL;
            if (c.geo_w > 0.f) {            // a share of the distances along the data (never below the straight line)
                const float* gr = c.G + (int64_t)c.ga[i] * c.gk; const float gw = c.geo_w;
                for (int b = 0; b < BL; ++b) {
                    const float dh = std::sqrt(r[b]) + 1e-6f;
                    r[b] = std::sqrt((1.f - gw) * dh + gw * std::max(dh, gr[c.ga[c.bank_lm[b]]]));
                }
            } else
                for (int b = 0; b < BL; ++b) r[b] = std::sqrt(std::sqrt(r[b]) + 1e-6f);
        }
        // empirical CDF from a fine histogram (linear time; the sort of the bank cost ~0.3 s)
        float lo = bk[0], hmax = bk[0];
#pragma omp parallel for reduction(min : lo) reduction(max : hmax)
        for (int64_t e = 0; e < (int64_t)NB; ++e) { lo = std::min(lo, bk[e]); hmax = std::max(hmax, bk[e]); }
        const int H = 1 << 18; std::vector<double> cum(H + 1, 0.0);
        const double hs = hmax > lo ? (double)H / ((double)hmax - lo) : 0.0;
        {
            std::vector<uint32_t> hist(H, 0);
            for (size_t e = 0; e < NB; ++e) hist[std::min(H - 1, (int)(((double)bk[e] - lo) * hs))]++;
            for (int h = 0; h < H; ++h) cum[h + 1] = cum[h] + hist[h];
            for (double& v : cum) v /= (double)NB;
        }
        auto cdf = [&](double v) {      // fraction of bank values <= v (linear within a histogram bin)
            const double u = std::min(std::max((v - lo) * hs, 0.0), (double)H);
            const int h = std::min(H - 1, (int)u);
            return cum[h] + (u - h) * (cum[h + 1] - cum[h]);
        };
        int hq = 0; while (hq < H && cum[hq + 1] < 0.9999) ++hq;
        const float hi = (float)(lo + (hq + 1) / hs);
        c.lut.resize(NL); c.lut_lo = lo; c.lut_inv = hi > lo ? (float)(NL - 1) / (hi - lo) : 0.f;
        for (int j = 0; j < NL; ++j) c.lut[j] = (float)cdf(lo + ((double)hi - lo) * j / (NL - 1));
        const float* lt = c.lut.data(); const float inv = c.lut_inv;
#pragma omp parallel for schedule(static)
        for (int64_t e = 0; e < (int64_t)NB; ++e) {
            const float u = std::min(std::max((bk[e] - lo) * inv, 0.f), (float)(NL - 1) - 1e-3f);
            const int j = (int)u; const float f = u - (float)j;
            bk[e] = lt[j] + f * (lt[j + 1] - lt[j]);
        }
        c.bank_ranked = 1;
    }
}
extern "C" void bank_ref(int64_t n,int d,int bl,const float*x,uint64_t seed,const int32_t*ga,int gk,const float*G,float geo,int32_t*lm,float*out){Ctx c(seed);c.n=n;c.D=d;c.bank_L=bl;c.x=x;c.ga=ga;c.gk=gk;c.G=G;c.geo_w=geo;c.xsq.resize(n);for(int i=0;i<n;i++){float s=0;for(int h=0;h<d;h++)s+=x[i*d+h]*x[i*d+h];c.xsq[i]=s;}build_bank(c);memcpy(lm,c.bank_lm.data(),sizeof(int32_t)*bl);memcpy(out,c.bank.data(),sizeof(float)*n*bl);}

