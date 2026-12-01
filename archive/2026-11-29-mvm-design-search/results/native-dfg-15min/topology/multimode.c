/* Dimensionless six-mode trilinear DFG. Matched parity pairs drive the even
   idler; epsilon is the effective undesired coupling to a circulating odd
   idler. Photon-weighted invariants are checked by the Python driver. */
#include <complex.h>
#include <stddef.h>

static void rates(const double complex x[6], double complex dx[6], double leakage,
                  double depletion, double odd) {
    const double complex a=x[0], d=x[1], b=x[2], o=x[3], p=x[4], q=x[5];
    dx[0]=p*conj(b)+leakage*q*conj(o);
    dx[1]=odd*q*conj(b)+leakage*p*conj(o);
    dx[2]=p*conj(a)+odd*q*conj(d);
    dx[3]=leakage*(q*conj(a)+p*conj(d));
    dx[4]=-depletion*(a*b+leakage*d*o);
    dx[5]=-depletion*(odd*d*b+leakage*a*o);
}

void integrate(long count, double complex *state, double leakage,
               double depletion, double odd, int steps) {
    const double h=1./steps;
    for (long t=0;t<count;t++) {
        double complex x[6], tmp[6], k1[6], k2[6], k3[6], k4[6];
        for(int j=0;j<6;j++) x[j]=state[j*count+t];
        for(int s=0;s<steps;s++){
            rates(x,k1,leakage,depletion,odd);
            for(int j=0;j<6;j++) tmp[j]=x[j]+.5*h*k1[j];
            rates(tmp,k2,leakage,depletion,odd);
            for(int j=0;j<6;j++) tmp[j]=x[j]+.5*h*k2[j];
            rates(tmp,k3,leakage,depletion,odd);
            for(int j=0;j<6;j++) tmp[j]=x[j]+h*k3[j];
            rates(tmp,k4,leakage,depletion,odd);
            for(int j=0;j<6;j++) x[j]+=h*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6.;
        }
        for(int j=0;j<6;j++) state[j*count+t]=x[j];
    }
}
