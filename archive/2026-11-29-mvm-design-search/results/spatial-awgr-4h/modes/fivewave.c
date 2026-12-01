/* Common idler, two independently encoded high modes, two low signals.
   The sixth field models a removable parasitic idler in sensitivity panels. */
#include <complex.h>
#include <math.h>
typedef double complex field;
typedef struct {field a,b,i,p,q,z;} waves;
static inline waves add(waves x,waves y,double h){return (waves){x.a+h*y.a,x.b+h*y.b,x.i+h*y.i,x.p+h*y.p,x.q+h*y.q,x.z+h*y.z};}
static inline waves slope(waves v,field ga,field gb,field cross,field loss){
    field ca=ga*v.p+cross*v.q,cb=gb*v.q+conj(cross)*v.p;
    field da=ca*conj(v.i)+loss*v.p*conj(v.z);
    field db=cb*conj(v.i)+loss*v.q*conj(v.z);
    field di=ca*conj(v.a)+cb*conj(v.b);
    field dp=-(conj(ga)*v.a+cross*v.b)*v.i-conj(loss)*v.a*v.z;
    field dq=-(conj(cross)*v.a+conj(gb)*v.b)*v.i-conj(loss)*v.b*v.z;
    field dz=loss*(v.p*conj(v.a)+v.q*conj(v.b));
    return (waves){da,db,di,dp,dq,dz};
}
void joint(long count,field *a,field *b,field *i,field *p,field *q,field *z,int n,double ar,double ai,double br,double bi,double cr,double ci,double loss,double mismatch,double start,double length){
    double h=length/n;
    for(long j=0;j<count;j++){
        waves v={a[j],b[j],i[j],p[j],q[j],z[j]};
        for(int s=0;s<n;s++){
            double zz=start+(s+.5)*h;field mid=loss*cexp(I*mismatch*zz);field cross=cr+I*ci,ga=ar+I*ai,gb=br+I*bi;
            waves k1=slope(v,ga,gb,cross,mid*cexp(-I*mismatch*h/2));
            waves k2=slope(add(v,k1,h/2),ga,gb,cross,mid);
            waves k3=slope(add(v,k2,h/2),ga,gb,cross,mid);
            waves k4=slope(add(v,k3,h),ga,gb,cross,mid*cexp(I*mismatch*h/2));
            v=add(add(add(add(v,k1,h/6),k2,h/3),k3,h/3),k4,h/6);
        }
        a[j]=v.a;b[j]=v.b;i[j]=v.i;p[j]=v.p;q[j]=v.q;z[j]=v.z;
    }
}
