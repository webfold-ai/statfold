// Original AnchorMap excerpts, Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke.
// BSD-3-Clause; see ../../LICENSE-ANCHORMAP; upstream rev 3739f4a4a420c603f40defa75b276526e3e6fa11.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <omp.h>
struct Ctx{int64_t n; int nthreads=1,far_own=0; float gmics_w=0.5f,gscale=1.f;double last_rg=0;std::vector<float>lut;float lut_lo,lut_inv;};
struct Pool{std::vector<int32_t>lab,ok,iu0,iu1;int kl;std::vector<float>cntl;std::vector<double>dh;};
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
void cluster_lmc(Ctx& c, const float* y, const Pool& p, float* extra, bool has_extra) {
    const int kl = p.kl; const int nok = (int)p.ok.size(); const int64_t np_ = (int64_t)p.iu0.size();
    std::vector<double> mu((size_t)2 * kl, 0.0);
    const int T = c.nthreads;
    std::vector<double> part((size_t)T * 2 * kl, 0.0);
#pragma omp parallel num_threads(T)
    {
        double* pm = part.data() + (int64_t)omp_get_thread_num() * 2 * kl;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < c.n; ++i) { const int a = p.lab[i]; pm[2 * a] += y[2 * i]; pm[2 * a + 1] += y[2 * i + 1]; }
    }
    for (int t = 0; t < T; ++t) for (int k = 0; k < 2 * kl; ++k) mu[k] += part[(int64_t)t * 2 * kl + k];
    std::vector<double> g2((size_t)2 * nok);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        g2[2 * u] = mu[2 * a] / w; g2[2 * u + 1] = mu[2 * a + 1] / w; }
    std::vector<double> s2(np_), av(np_);
    double sa = 0, sb = 0;
    for (int64_t e = 0; e < np_; ++e) {
        const double d0 = g2[2 * p.iu0[e]] - g2[2 * p.iu1[e]], d1 = g2[2 * p.iu0[e] + 1] - g2[2 * p.iu1[e] + 1];
        s2[e] = d0 * d0 + d1 * d1 + 1e-8; av[e] = std::pow(s2[e], 0.25); sa += av[e]; sb += p.dh[e];
    }
    const double ma = sa / np_, mb = sb / np_;
    double saa = 0, sbb = 0, sab = 0;
    for (int64_t e = 0; e < np_; ++e) { const double ac = av[e] - ma, bc = p.dh[e] - mb; saa += ac * ac; sbb += bc * bc; sab += ac * bc; }
    const double na = std::sqrt(saa) + 1e-12, nb = std::sqrt(sbb) + 1e-12, r = sab / (na * nb);
    c.last_rg = r;
    std::vector<double> gk((size_t)2 * nok, 0.0);
    for (int64_t e = 0; e < np_; ++e) {
        const double gdl = -((p.dh[e] - mb) / nb - r * (av[e] - ma) / na) / na;
        const double coef = gdl * 0.5 * std::pow(s2[e], -0.75);
        const int u = p.iu0[e], v = p.iu1[e];
        const double d0 = g2[2 * u] - g2[2 * v], d1 = g2[2 * u + 1] - g2[2 * v + 1];
        gk[2 * u] += coef * d0; gk[2 * u + 1] += coef * d1; gk[2 * v] -= coef * d0; gk[2 * v + 1] -= coef * d1;
    }
    std::vector<float> gc((size_t)2 * kl, 0.f);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        gc[2 * a] = (float)(c.gmics_w * c.gscale * gk[2 * u] / w); gc[2 * a + 1] = (float)(c.gmics_w * c.gscale * gk[2 * u + 1] / w); }
    const double far = c.far_own ? inv_mean_r2(y, c.n, 2) : 0.0;
#pragma omp parallel for
    for (int64_t i = 0; i < c.n; ++i) {
        const int a = p.lab[i]; const float w = (float)bulk(y + 2 * i, 2, far);
        if (has_extra) { extra[2 * i] += w * gc[2 * a]; extra[2 * i + 1] += w * gc[2 * a + 1]; }
        else { extra[2 * i] = w * gc[2 * a]; extra[2 * i + 1] = w * gc[2 * a + 1]; }
    }
}
extern "C" {
void rank_ref(float* bk,size_t NB){const int NL=16385;Ctx c;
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

}
double cluster_ref(int64_t n,int k,const float*y,const int32_t*lab,const float*cnt,const int32_t*ok,int nok,const int32_t*iu0,const int32_t*iu1,int pairs,const double*dh,float*out){
Ctx c;c.n=n;Pool p;p.kl=k;p.lab.assign(lab,lab+n);p.cntl.assign(cnt,cnt+k);p.ok.assign(ok,ok+nok);p.iu0.assign(iu0,iu0+pairs);p.iu1.assign(iu1,iu1+pairs);p.dh.assign(dh,dh+pairs);cluster_lmc(c,y,p,out,false);return c.last_rg;
}
}

