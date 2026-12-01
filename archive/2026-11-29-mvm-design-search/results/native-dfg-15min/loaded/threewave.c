/* Three-wave propagation in dimensionless photon-normalized envelopes.
   The real step coordinate is z/L; P is the high-frequency pump. */
#include <complex.h>
#include <math.h>
#define SLOPES(s,i,p,a,b,c) do { a=(p)*conj(i); b=(p)*conj(s); c=-(s)*(i); } while(0)
void propagate(long count, double complex *s,double complex *i,double complex *p,int steps){
    double h=1./steps;
    for(long t=0;t<count;t++){
        double complex x=s[t],y=i[t],z=p[t],a,b,c,d,e,f,g,j,k,l,m,n;
        for(int q=0;q<steps;q++){
            SLOPES(x,y,z,a,b,c);
            SLOPES(x+.5*h*a,y+.5*h*b,z+.5*h*c,d,e,f);
            SLOPES(x+.5*h*d,y+.5*h*e,z+.5*h*f,g,j,k);
            SLOPES(x+h*g,y+h*j,z+h*k,l,m,n);
            x+=h*(a+2*d+2*g+l)/6.; y+=h*(b+2*e+2*j+m)/6.; z+=h*(c+2*f+2*k+n)/6.;
        }
        s[t]=x;i[t]=y;p[t]=z;
    }
}
