/* Depleted, complex BS-FWM with optional mode-symmetric Kerr phase shifts. */
#include <complex.h>
#include <math.h>
struct four {double complex s,i,p,r;};
static inline struct four rhs(struct four v,double k) {
  const double ss=creal(v.s*conj(v.s)), ii=creal(v.i*conj(v.i));
  const double pp=creal(v.p*conj(v.p)), rr=creal(v.r*conj(v.r));
  const double total=2*(ss+ii+pp+rr); const double complex c=I*.5*k;
  return (struct four){-v.i*conj(v.p)*v.r+c*(total-ss)*v.s,
    v.s*v.p*conj(v.r)+c*(total-ii)*v.i, -v.i*conj(v.s)*v.r+c*(total-pp)*v.p,
    v.s*conj(v.i)*v.p+c*(total-rr)*v.r};
}
static inline struct four adding(struct four a, struct four d, double z) {
  return (struct four){a.s+z*d.s,a.i+z*d.i,a.p+z*d.p,a.r+z*d.r};
}
void fourwave(long n,double complex *s,double complex *i,double complex *p,double complex *r,
              double gamma,double kerr,int steps) {
  double h=gamma/steps;
  for(long a=0;a<n;a++) {
    struct four v={s[a],i[a],p[a],r[a]};
    for(int j=0;j<steps;j++) {
      struct four b=rhs(v,kerr),c=rhs(adding(v,b,.5*h),kerr);
      struct four d=rhs(adding(v,c,.5*h),kerr),e=rhs(adding(v,d,h),kerr);
      v.s+=h*(b.s+2*c.s+2*d.s+e.s)/6;v.i+=h*(b.i+2*c.i+2*d.i+e.i)/6;
      v.p+=h*(b.p+2*c.p+2*d.p+e.p)/6;v.r+=h*(b.r+2*c.r+2*d.r+e.r)/6;
    }
    s[a]=v.s;i[a]=v.i;p[a]=v.p;r[a]=v.r;
  }
}
