/* Two signal and two idler transverse modes coupled to independent high modes.
   Low fields have energy |z|^2/2 in the normalization of the high field. */
#include <complex.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static void derivative(size_t f, size_t h, const double complex *g,
                       const double complex *z, double complex *dz) {
    const size_t sums = 2*f-1;
    const size_t all = 4*f+h*sums;
    memset(dz, 0, all*sizeof(*dz));
    for (size_t i=0; i<f; ++i) {
        for (size_t j=0; j<f; ++j) {
            for (size_t b=0; b<2; ++b) {
                const size_t idler=(2+b)*f+i;
                for (size_t a=0; a<2; ++a) {
                    const size_t signal=a*f+j;
                    const size_t first=(((i*f+j)*2+b)*2+a)*h;
                    const double complex down=z[signal]*z[idler];
                    double complex value=0;
                    for (size_t v=0; v<h; ++v) {
                        const size_t high=4*f+v*sums+i+j;
                        const double complex k=g[first+v];
                        value+=k*z[high];
                        dz[high]-=conj(k)*down;
                    }
                    dz[signal]+=value*conj(z[idler]);
                    dz[idler]+=value*conj(z[signal]);
                }
            }
        }
    }
}

int march(size_t f, size_t h, int steps, const double complex *g,
          double complex *z) {
    const size_t n=4*f+h*(2*f-1);
    double complex *mem=malloc(n*5*sizeof(*mem));
    if (!mem) return 1;
    double complex *k1=mem, *k2=mem+n, *k3=mem+2*n, *k4=mem+3*n, *tmp=mem+4*n;
    const double dt=1./steps;
    for (int r=0; r<steps; ++r) {
        derivative(f,h,g,z,k1);
        for(size_t i=0;i<n;++i)tmp[i]=z[i]+.5*dt*k1[i];
        derivative(f,h,g,tmp,k2);
        for(size_t i=0;i<n;++i)tmp[i]=z[i]+.5*dt*k2[i];
        derivative(f,h,g,tmp,k3);
        for(size_t i=0;i<n;++i)tmp[i]=z[i]+dt*k3[i];
        derivative(f,h,g,tmp,k4);
        for(size_t i=0;i<n;++i)z[i]+=dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);
    }
    free(mem);
    return 0;
}
