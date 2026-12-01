#include <math.h>
// Two recovery components after stimulated emission. State variables are
// deficits of log(power gain) relative to the pumped small-signal value.
void soa(long rows,long samples,const double *input,double *gain,double *fast,double *slow,
         double gmax,double esat,double ffrac,double recf,double recs,double *delta){
 for(long r=0;r<rows;r++){
  double gf=fast[r],gs=slow[r],d=0.;
  for(long t=0;t<samples;t++){
   long n=r*samples+t;double e=input[n],G0=exp(fmax(0.,gmax-gf-gs)),o=esat*log1p(G0*expm1(e/esat));
   gain[n]=e>1e-20?fmax(1.,o/e):G0;double dd=fmax(0.,o-e);d+=dd;
   gf=(gf+ffrac*dd/esat)*recf;gs=(gs+(1.-ffrac)*dd/esat)*recs;
  }
  fast[r]=gf;slow[r]=gs;delta[r]=d;
 }
}
