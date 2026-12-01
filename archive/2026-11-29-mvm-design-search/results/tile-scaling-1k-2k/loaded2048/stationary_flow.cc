// Homogeneous stationary DFG optical field propagation for the long holdout.
// Each physical guide evolves independently until the finite output combiner.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>
#include <omp.h>
using Z=std::complex<float>;
extern "C" {
  typedef void *Plan;
  Plan fftwf_plan_dft_1d(int,void*,void*,int,unsigned);
  void fftwf_execute_dft(Plan,void*,void*);
  void fftwf_destroy_plan(Plan);
}
static inline Z cis(float x){return Z(std::cos(x),std::sin(x));}
struct NormalPair {
  uint64_t state;
  float uniform() {
    state^=state>>12;state^=state<<25;state^=state>>27;
    return (0.5f+((state*2685821657736338717ULL)>>40))*(1.0f/16777216.f);
  }
  Z operator()(){return std::sqrt(-2*std::log(uniform()))*cis(6.28318530718f*uniform());}
};
struct Params{
  int sites,samples,tours,walk,threads,cold,quiet;
  float diag,facet_offset,facet_jitter,ret_phase,lap_phase,ramp,vac,lapvac,
        ds,di,last_ds,last_di,return_scale;
  uint64_t seed;
};
static inline void rk(Z& s,Z& i,Z& p){
  // One RK4 step over one third of a guide's physical interaction length.
  const float h=1.f/3;
  Z a=p*std::conj(i),b=p*std::conj(s),c=-s*i;
  Z xs=s+(h/2)*a,xi=i+(h/2)*b,xp=p+(h/2)*c;
  Z d=xp*std::conj(xi),e=xp*std::conj(xs),f=-xs*xi;
  xs=s+(h/2)*d;xi=i+(h/2)*e;xp=p+(h/2)*f;
  Z g=xp*std::conj(xi),j=xp*std::conj(xs),k=-xs*xi;
  xs=s+h*g;xi=i+h*j;xp=p+h*k;
  s+=(h/6)*(a+2.f*(d+g)+xp*std::conj(xi));
  i+=(h/6)*(b+2.f*(e+j)+xp*std::conj(xs));
  p+=(h/6)*(c+2.f*(f+k)-xs*xi);
}
extern "C" void advance(Params a,const Z* mask,Z* resident,Z* sf,Z* id,const Z* facet,
                        const Z* outer,const Z* middle,const float* omega,double* totals) {
  int N=a.samples,S=a.sites;
  std::vector<Z> tmp(N);
  Plan fwd=fftwf_plan_dft_1d(N,tmp.data(),tmp.data(),-1,66);
  Plan rev=fftwf_plan_dft_1d(N,tmp.data(),tmp.data(),1,66);
  double before=0,after=0;
#pragma omp parallel num_threads(a.threads) reduction(+:before,after)
  {
    std::vector<Z> p(N),sftrans(N),itrans(N);
    auto shift=[&](Z* v,const Z* k){
      fftwf_execute_dft(fwd,v,v);
      for(int t=0;t<N;t++)v[t]*=k[t];
      fftwf_execute_dft(rev,v,v);
    };
#pragma omp for schedule(static)
    for(int site=0;site<S;site++){
      Z* s=sf+site*N;Z* i=id+site*N;
      Z z=facet[site];
      NormalPair normals{(a.seed+0x9e3779b97f4a7c15ULL*(site+1))|1ULL};
      for(int t=0;t<N;t++)if(a.vac)s[t]+=a.vac*normals();
      for(int visit=0;visit<a.tours;visit++){
        size_t base=(static_cast<size_t>(visit)*S+site)*N;
        const Z* desire=mask+base;Z* old=resident+base;
        Z ramp=a.ramp*cis(a.ret_phase*normals().real());
        double ein=0,eout=0;
        for(int t=0;t<N;t++){
          p[t]=a.cold?desire[t]:(1-a.ramp)*desire[t]+ramp*old[t];
          ein+=std::norm(p[t]);
          Z x=s[t],y=i[t];s[t]=a.diag*x-std::conj(z)*y;i[t]=z*x+a.diag*y;
        }
        shift(p.data(),outer);
        for(int j=0;j<3;j++) {
          if(j)shift(p.data(),middle);
          for(int t=0;t<N;t++)rk(s[t],i[t],p[t]);
        }
        shift(p.data(),outer);
        Z z2=-z*cis(a.facet_offset+a.facet_jitter*normals().real());
        for(int t=0;t<N;t++){
          Z x=s[t],y=i[t];s[t]=a.diag*x-std::conj(z2)*y;i[t]=z2*x+a.diag*y;
          eout+=std::norm(p[t]);old[t]=p[t];
        }
        before+=ein;after+=eout;
        std::rotate(s,s+N-a.walk,s+N);
        bool final=visit+1==a.tours;
        Z sl=(final?a.last_ds:a.ds)*cis(a.lap_phase*normals().real());
        Z il=(final?a.last_di:a.di)*cis(a.lap_phase*normals().real());
        if(!final && a.return_scale) {
          float sj=normals().real()*a.return_scale,ij=normals().real()*a.return_scale;
          for(int t=0;t<N;t++){sftrans[t]=cis(omega[t]*sj)/float(N);itrans[t]=cis(omega[t]*ij)/float(N);}
          shift(s,sftrans.data());shift(i,itrans.data());
        }
        for(int t=0;t<N;t++){s[t]*=sl;i[t]*=il;}
        if(!final && a.lapvac)for(int t=0;t<N;t++)s[t]+=a.lapvac*normals();
      }
    }
  }
  totals[0]=before;totals[1]=after;
  fftwf_destroy_plan(fwd);fftwf_destroy_plan(rev);
}
