// Check hand bounds using outward binary64 on positive rational expressions.
// The small-m test uses the unsymmetrized Hessian and no arith.cuh.
#include <cstdio>
#include <cuda_runtime.h>
struct B{double l,h;};
#define D __device__
D unsigned bad;
D B n(double a){return {a,a};}
D B operator+(B a,B b){return {__dadd_rd(a.l,b.l),__dadd_ru(a.h,b.h)};}
D B operator-(B a,B b){return {__dsub_rd(a.l,b.h),__dsub_ru(a.h,b.l)};}
D B operator*(B a,B b){
 if(a.l<0||b.l<0)bad++;
 return {__dmul_rd(a.l,b.l),__dmul_ru(a.h,b.h)};
}
D B operator/(B a,B b){
 if(a.l<0||b.l<=0)bad++;
 return {__ddiv_rd(a.l,b.h),__ddiv_ru(a.h,b.l)};
}
D B times(B b,B x){return x.l>=0?b*x:(x.h<=0?n(0)-b*(n(0)-x):B{__dmul_rd(b.h,x.l),__dmul_ru(b.h,x.h)});}
D B pw(B a,int k){B r=n(1);while(k--)r=r*a;return r;}
D B ex(B a,int k){B t=n(1),s=t;for(int i=1;i<=k;i++){t=t*a/n(i);s=i%2?s-t:s+t;}return s;}
D B r(int x,int b=1000){return x<0?n(0)-n(-x)/n(b):n(x)/n(b);}
D void req(bool q){if(!q)bad++;}
D B range(int a,int b,int d){return {r(a,d).l,r(b,d).h};}
D void box(const char* s,B a,B l,B h){printf("%s %.14g %.14g\n",s,a.l,a.h);req(a.l>l.h&&a.h<h.l);}
__global__ void audit(){
 B pi=range(31415,31416,10000),a=pi/n(4),one=n(1);
 req(ex(n(a.h),9).l>r(4559,10000).h&&ex(n(a.l),10).h<r(4561,10000).l);
 B x=range(4559,4561,10000),q=pw(x,4),A=q*(one+pi)/pw(pi,2),C=n(9)/pw(pi,2);
 box("A",A,r(18),r(183,10000));
 B tail=(one+n(2)*pi)/pw(n(2)*pi,2)*(pw(one+n(2)*q/(one-pw(q,3)),3)-one-n(6)*q);
 box("tail",tail,n(0),r(5));
 B direct=range(180,183,10000),err=range(-5,5,1000);
 for(int j=0;j<=3;j++){
  B L=n(2),U=n(20);
  if(j){
   B y=n(j)*a,w=pw(n(2)*x,j);
   L=w/(y+n(1.5)-n(1.5)/(y+n(3.5)));
   U=w*(one+y)/(y*(y+n(2.5)))/pw(one-q*q,j)*pw(one+n(2)*q/(one-pw(q,3)),3-j);
   printf("J%d %.14g %.14g\n",j,L.l,U.h);
   if(j==1){req(L.l>r(460).h);L=r(460);}
   if(j==2){req(L.l>r(294).h&&U.h<r(380).l);L=r(294);U=r(380);}
   if(j==3){req(L.l>r(205).h&&U.h<r(226).l);L=r(205);U=r(226);}
  }
  B top=n(.5)-times(direct,n(6-4*j))-err-L;
  B b=times(C,top);
  printf("R%d upper %.14g\n",j,b.h);
  int highs[]={-1000,10,230,400};req(b.h<r(highs[j]).l);
  if(j>=2){B low=times(C,n(.5)-times(direct,n(6-4*j))-err-U);printf("R%d lower %.14g\n",j,low.l);req(low.l>r(j==2?0:330).h);}
 }
 // Split Hessian by conditioning on the first two signs, summing over the rest.
 for(int m=3;m<=15;m+=2){
  int w[16]={1},t[16]={1};
  for(int i=1;i<=m;i++)for(int j=i;j;j--){w[j]+=w[j-1];if(i<=m-2)t[j]+=t[j-1];}
  B sum={};
  for(int i=0;i<=m-2;i++)for(int j=0;j<=m;j++)for(int k=0;k<=m;k++)
  for(int p=-1;p<=1;p+=2)for(int q=-1;q<=1;q+=2){
   int x=m-2-2*i+p+q,y=m-2*j,z=m-2*k,Q=x*x+y*y+z*z;
   B len={__dsqrt_rd(Q),__dsqrt_ru(Q)};
   // velocity (p-q)e_y/sqrt(2), acceleration -(p+q)e_x/2
   int val=(p-q)*(p-q)*(x*x+z*z)-x*(p+q)*Q;
   B term=times(n(double(t[i])*w[j]*w[k])/(n(2*Q)*len),n(val));
   sum=sum+term;
  }
  B loss=times(n(ldexp(1.,-3*m)),n(0)-sum);
  printf("m=%d -lambda_s [%.15g,%.15g]\n",m,loss.l,loss.h);req(loss.l>0);
 }
 printf("errors=%u\n",bad);
}
int main(){audit<<<1,1>>>();unsigned e;if(cudaDeviceSynchronize()||cudaMemcpyFromSymbol(&e,bad,4))return 2;return !!e;}
