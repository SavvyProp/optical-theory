#include <complex.h>
#include <stddef.h>
/* Photon-normalized three-wave mixing with BOTH self-SHG bands on one low mode.
   d|E|^2 + 2 d|P|^2 = 0. Constant high P gives cosh(P) and sinh(P) quadratures. */
void shg(size_t count, double complex *low, double complex *high, int steps) {
    double dz=1./steps;
    for (size_t i=0;i<count;i++) {
        double complex e=low[i],p=high[i];
        for(int j=0;j<steps;j++) {
            double complex k1=p*conj(e),l1=-.5*e*e;
            double complex a=e+.5*dz*k1,b=p+.5*dz*l1;
            double complex k2=b*conj(a),l2=-.5*a*a;
            a=e+.5*dz*k2;b=p+.5*dz*l2;
            double complex k3=b*conj(a),l3=-.5*a*a;
            a=e+dz*k3;b=p+dz*l3;
            double complex k4=b*conj(a),l4=-.5*a*a;
            e+=dz/6.*(k1+2.*k2+2.*k3+k4);p+=dz/6.*(l1+2.*l2+2.*l3+l4);
        }
        low[i]=e;high[i]=p;
    }
}
