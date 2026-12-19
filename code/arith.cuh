#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
using U=unsigned int;
using L=unsigned long long;
using F=double;
__device__ F up(F a,F b){return __dadd_ru(a,b);}
__device__ F dn(F a,F b){return __dadd_rd(a,b);}
__device__ F mul(F a,F b){return __dmul_ru(a,b);}
__device__ F low(F a,F b){return __dmul_rd(a,b);}
struct I{
 F l,h;
 __device__ I operator-()const{return {-h,-l};}
 __device__ I operator+(I b)const{return {dn(l,b.l),up(h,b.h)};}
 __device__ I operator*(I b)const{
 return {fmin(fmin(low(l,b.l),low(l,b.h)),fmin(low(h,b.l),low(h,b.h))),
         fmax(fmax(mul(l,b.l),mul(l,b.h)),fmax(mul(h,b.l),mul(h,b.h)))};
 }
 __device__ F mag()const{return fmax(-l,h);}
 __device__ F amin()const{return fmax(0.,fmax(l,-h));}
};
struct Pt{
 I a,b,c;
 __device__ Pt operator+(Pt t)const{return {a+t.a,b+t.b,c+t.c};}
 __device__ Pt operator*(I t)const{return {a*t,b*t,c*t};}
 __device__ I dot(Pt t)const{return a*t.a+b*t.b+c*t.c;}
 __device__ F norm()const{return __dsqrt_ru(dot(*this).h);}
};
