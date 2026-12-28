} // anonymous namespace
#include <chrono>
extern "C" double selector_oracle(int64_t n,const float* y,float cell,int max_n,int exact_n,float r0,float r1,float coarse,int robust,float alpha,float* out,int reps,int* modes,double* times) {
    Ctx c(0);c.n=n;c.alpha=alpha;c.cell=cell;c.max_n=max_n;c.nthreads=1;c.robust=robust;c.exact2=exact_n;
    c.p3m_r0=r0;c.p3m_r1=r1;c.p3m_cell=coarse;
    for (int a=1;a<12;++a)for(int b=0;b<3;++b)for(int d=0;d<2;++d){
        int v=1<<a;for(int t=0;t<b;++t)v*=3;for(int t=0;t<d;++t)v*=5;if(v>=64&&v<=4096)c.fastN.push_back(v);
    }std::sort(c.fastN.begin(),c.fastN.end());c.fastN.erase(std::unique(c.fastN.begin(),c.fastN.end()),c.fastN.end());
    c.interp.resize(5*n);omp_set_num_threads(1);
    double Z=0;for(int i=0;i<reps;++i){
        auto t=std::chrono::steady_clock::now();Z=repulsion(c,y,out);times[i]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        modes[4*i]=oracle_N;modes[4*i+1]=c.p3m_on;modes[4*i+2]=(int)c.last_nout;modes[4*i+3]=c.p3m_skip;
    }
    for(auto& it:c.plans){auto& p=it.second;fftwf_free(p.grid);fftwf_free(p.F);fftwf_free(p.kgrid);fftwf_free(p.KF);fftwf_free(p.phi);fftwf_free(p.T);}
    for(auto& k:c.kcache)fftwf_free(k.KF);return Z;
}
