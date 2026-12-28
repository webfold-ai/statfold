} // anonymous namespace closed immediately after upstream repulsion()
#include <chrono>
extern "C" double grid_oracle_timed(int64_t n,const float* y,int N,float alpha,float* out,int reps,double* timings) {
    Ctx c(0); c.n=n;c.alpha=alpha;c.cell=1.0f;c.max_n=N;c.nthreads=1;c.robust=0;c.fastN={N};
    c.interp.resize(5*n); omp_set_num_threads(1);
    double Z=0;
    for(int i=0;i<reps;++i){
        const auto t=std::chrono::steady_clock::now(); Z=repulsion(c,y,out);
        timings[i]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
    }
    for(auto& it:c.plans){auto& p=it.second;fftwf_free(p.grid);fftwf_free(p.F);fftwf_free(p.kgrid);fftwf_free(p.KF);fftwf_free(p.phi);fftwf_free(p.T);}
    for(auto& k:c.kcache)fftwf_free(k.KF);
    return Z;
}
