// Standalone CUDA directed intervals. No shared arithmetic headers.
// Use only the device for mathematical operations. Host reads the comparison log.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
using U=unsigned __int128;
#define D __device__
struct Box {double a,b;};
D Box num(double x){return {x,x};}
D Box operator+(Box x,Box y){return {__dadd_rd(x.a,y.a),__dadd_ru(x.b,y.b)};}
D Box operator-(Box x,Box y){return {__dsub_rd(x.a,y.b),__dsub_ru(x.b,y.a)};}
D Box prod(Box x,Box y){return {__dmul_rd(x.a,y.a),__dmul_ru(x.b,y.b)};} // nonnegative
D Box ratio(Box x,Box y){return {__ddiv_rd(x.a,y.b),__ddiv_ru(x.b,y.a)};}
D Box root(Box x){return {__dsqrt_rd(fmax(0.,x.a)),__dsqrt_ru(x.b)};}
D Box scale(Box x,double y){return y<0?num(0)-prod(x,num(-y)):prod(x,num(y));}
D Box integer(U u){
 unsigned long long a=u>>64,b=u;
 return scale({__ull2double_rd(a),__ull2double_ru(a)},0x1p64)+Box{__ull2double_rd(b),__ull2double_ru(b)};
}
D unsigned errors;
D Box prob[126][64],tri[126][126],quad[126][126];
D void check(bool ok){if(!ok)atomicAdd(&errors,1);}
__global__ void init(){
 U w[126]={1};
 for(int m=0;m<=125;m++){
  if(m)for(int k=m;k>0;--k)w[k]+=w[k-1];
  U mass=0;
  for(int k=0;k<=m/2;k++){
   U a=w[k]<<(m!=2*k);mass+=a;
   prob[m][k]=scale(integer(a),ldexp(1.,-m));
  }
  check(mass==(U(1)<<m));
 }
}
// Fold each walk independently to its nonnegative support.
// Four planar sign choices remain after quotienting a simultaneous flip.
template<bool planar> __global__ void point(int n){
 int a=blockIdx.x,b=blockIdx.y,z=planar?2*(n/6)+1:0,l=n-z,c=l-a-b;
 if(a>b||b>c||(planar&&(a==0||2*c>=l)))return;
 int A=a/2+1,B=b/2+1,C=c/2+1,Z=z/2+1;
 Box ab={},bc={},ca={};
 if(planar){
  ab=root(ratio(num((l-2*a)*(l-2*b)),num(a*b)));
  bc=root(ratio(num((l-2*b)*(l-2*c)),num(b*c)));
  ca=root(ratio(num((l-2*c)*(l-2*a)),num(c*a)));
 }
 int t=threadIdx.x;Box acc={};
 for(int i=t;i<A*B*C*Z;i+=128){
  int k=i%A,j=i/A%B,r=i/A/B%C,h=i/A/B/C;
  int x=a-2*k,y=b-2*j,w=c-2*r,v=z-2*h;
  Box q=num(x*x+y*y+w*w+v*v), val;
  if(planar){
   Box f=scale(ab,x*y),g=scale(bc,y*w),p=scale(ca,w*x);
   Box q0=q-f-g-p,q1=q-f+g+p,q2=q+f-g+p,q3=q+f+g-p;
   check(q0.b>=0&&q1.b>=0&&q2.b>=0&&q3.b>=0);
   val=scale(root(q0)+root(q1)+root(q2)+root(q3),.25);
  }else val=root(q);
  acc=acc+prod(val,prod(prod(prob[a][k],prob[b][j]),prod(prob[c][r],prob[z][h])));
 }
 __shared__ Box block[128];block[t]=acc;
 for(int s=64;s;s/=2){__syncthreads();if(t<s)block[t]=block[t]+block[t+s];}
 if(!t){if(planar)quad[a][b]=block[0];else tri[a][b]=block[0];}
}
D Box Bn(Box m,int n){
 Box pi={0x1.921fb54442d18p+1,0x1.921fb54442d19p+1};
 return scale(prod(m,root(ratio(scale(pi,3.),num(8*n))))-num(1.)-ratio(num(3),num(20*n)),n*n);
}
D double mid(Box x){return x.a+(x.b-x.a)/2;}
D int wins,losses;
__global__ void compare(int n,int olda,int oldb,int oldc,int oldz,int oa,int ob,int oc,double lo,double hi){
 Box top={},four={},balanced=tri[n/3][(n+1)/3];
 int bestA=-1,bestB=-1,p=-1,r=-1,z=2*(n/6)+1,l=n-z;
 for(int a=0;a<=n/3;a++)for(int b=a;2*b<=n-a;b++){
  Box x=tri[a][b];check(x.a>0&&x.b>=x.a&&isfinite(x.b));
  if(x.a>top.a){top=x;bestA=a;bestB=b;}
 }
 for(int a=0;a<=n/3;a++)for(int b=a;2*b<=n-a;b++)
  if(a!=bestA||b!=bestB)check(tri[a][b].b<top.a);
 double envelope=0;
 for(int a=1;a<=l/3;a++)for(int b=a;2*b<=l-a;b++)if(2*(l-a-b)<l){
  Box x=quad[a][b];check(x.a>0&&x.b>=x.a&&isfinite(x.b));
  envelope=fmax(envelope,x.b);if(x.a>four.a){four=x;p=a;r=b;}
 }
 check(olda==bestA&&oldb==bestB&&oldc==n-bestA-bestB);
 if(!(z==oldz&&oa>0&&oa<=ob&&ob<=oc&&oa+ob+oc==l&&2*oc<l)){check(false);return;}
 Box old=ratio(quad[oa][ob]-top,num(2*n));
 check(old.a<=hi&&old.b>=lo);
 Box diff=Box{__ddiv_rd(__dsub_rd(four.a,top.b),2*n),__ddiv_ru(__dsub_ru(envelope,top.a),2*n)};
 check(diff.b>=diff.a&&isfinite(diff.a)&&isfinite(diff.b));
 if(n%6==3){check(diff.b<0);++losses;}else{check(diff.a>0);++wins;}
 Box m=scale(root(num(n)),n*n);
 Box gap={__dmul_rd(diff.a,diff.a<0?m.b:m.a),__dmul_ru(diff.b,diff.b<0?m.a:m.b)};
 Box g=Bn(balanced,n),t=Bn(top,n);
 check(g.b-g.a<1e-6&&t.b-t.a<1e-6&&gap.b-gap.a<1e-6);
 printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",n,n%6,bestA,bestB,n-bestA-bestB,z,p,r,l-p-r,mid(g),g.a,g.b,mid(t),t.a,t.b,mid(gap),gap.a,gap.b,diff.a,diff.b);
}
__global__ void done(){check(wins==95&&losses==19);printf("# wins=%d losses=%d errors=%u\n",wins,losses,errors);}
int main(){
 FILE *file=fopen("third_verify.log","r");if(!file)return 2;
 init<<<1,1>>>();
 puts("n,residue,a,b,c,z,m1,m2,m3,Bround,Bround_lo,Bround_hi,Bbest,Bbest_lo,Bbest_hi,gap,gap_lo,gap_hi,dP_lo,dP_hi");
 char line[512];int expected=12;
 while(fgets(line,sizeof line,file)){
  if(line[0]!='n')continue;
  int n,a,b,c,z,x,y,w;double lo,hi;
  if(sscanf(line,"n=%d mod=%*d triples=%*d best=%d,%d,%d axes=%d,%d,%d,%d dP=[%lf,%lf]",&n,&a,&b,&c,&z,&x,&y,&w,&lo,&hi)!=10||n!=expected++||n>125)return 3;
  point<false><<<dim3(43,64),128>>>(n);
  point<true><<<dim3(43,64),128>>>(n);
  compare<<<1,1>>>(n,a,b,c,z,x,y,w,lo,hi);
  if(cudaGetLastError()||cudaDeviceSynchronize())return 4;
 }
 done<<<1,1>>>();unsigned e;
 if(cudaDeviceSynchronize()||cudaMemcpyFromSymbol(&e,errors,4))return 5;
 return e||expected!=126;
}
