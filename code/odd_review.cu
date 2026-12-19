#include "arith.cuh"
#include <initializer_list>
using Z=__int128;
constexpr long long D=1000000000000LL;
__device__ int bad;
__device__ Z divz(Z a,Z b,int upper){return (a+(upper?b-1:0))/b;}
__device__ Z integr(int a,int upper){
 Z num=1,den=1;
 for(int k=1;k<=12;k++){num=4*k*num+(k%2?-1:1);den*=4*k;}
 // e^(-1/4) lies between sums 11 and 12
 Z e=divz((num-1+upper)*D,den,upper);
 Z w=D;
 for(int j=0;j<a;j++)w=divz(w*e,D,upper);
 return divz(w*(16*a+64),a*a,upper);
}
__global__ void integer(){
 Z j=2*(integr(8,0)-integr(9,1)-integr(32,1)-4*integr(16,1)+4*integr(17,0));
 Z loss=j*9*2401/234256;
 Z margin=loss-divz(D,70,1);
 if(!(j>219800000000LL&&margin>5993000000LL))bad++;
 printf("scale=%lld J_floor_bound=%lld loss_floor_bound=%lld margin_floor_bound=%lld errors=%d\n",D,(long long)j,(long long)loss,(long long)margin,bad);
}
__device__ I num(double x){return {x,x};}
__device__ I rat(double a,double b){return {__ddiv_rd(a,b),__ddiv_ru(a,b)};}
__device__ I root(I a){return {__dsqrt_rd(fmax(0.,a.l)),__dsqrt_ru(a.h)};}
__device__ I sqr(I a){return {low(a.amin(),a.amin()),mul(a.mag(),a.mag())};}
constexpr int blocks=8192;
__device__ I parts[blocks],mass[blocks],p[64][64],cosine,curv;
__device__ I reduce(I x){
 __shared__ I a[256];int i=threadIdx.x;
 __syncthreads();a[i]=x;__syncthreads();
 for(int k=128;k;k/=2){if(i<k)a[i]=a[i]+a[i+k];__syncthreads();}
 I r=a[0];__syncthreads();return r;
}
__global__ void prep(int m){
 p[0][0]=num(1);
 for(int i=1;i<=m;i++)for(int j=0;j<=i;j++)
  p[i][j]=(p[i-1][j]+(j?p[i-1][j-1]:num(0)))*num(.5);
 int d=m-1;
 cosine=root(rat(d*d-1,d*d));
 I c={};
 for(int i=0;i<=m;i++)for(int j=0;j<=m;j++)for(int k=0;k<=m;k++){
   int x=m-2*i,y=m-2*j,z=m-2*k;
   x*=x;y*=y;z*=z;int q=x+y+z;
   I a=rat(x,m)+-rat((m*m-x)*(x+z),1.*m*(m-1)*q);
   I w=p[m][i]*p[m][j]*p[m][k];
   c=c+w*a*root(rat(1,q));
 }
 curv=c;
}
__global__ void stress(int m){
 int d=(m-1)/2;L end=4;for(int i=0;i<6;i++)end*=d+1;
 I s={},total={};
 for(L id=blockIdx.x*256+threadIdx.x;id<end;id+=blocks*256){
  L t=id/4;int x[3],y[3];I w=num(.25);
  for(int i=0;i<3;i++){
   int a=t%(d+1);t/=d+1;int b=t%(d+1);t/=d+1;
   x[i]=2*(d-a-b);y[i]=2*(b-a);
   w=w*p[d][a]*p[d][b];
  }
  I q={};int q0=0;
  for(int i=0;i<3;i++){
   int e=i==2?1:((id>>i)&1?-1:1);
   q0+=(x[i]+e)*(x[i]+e);
   I r=cosine*num(x[i])+rat(e*(m-1)+y[(i+2)%3],m-1);
   q=q+sqr(r);
  }
  s=s+w*(root(num(q0))+-root(q));total=total+w;
 }
 I r=reduce(s),a=reduce(total);
 if(!threadIdx.x){parts[blockIdx.x]=r;mass[blockIdx.x]=a;}
}
__global__ void report(int m){
 I s={},t={};
 for(int j=threadIdx.x;j<blocks;j+=256){s=s+parts[j];t=t+mass[j];}
 I z=reduce(s),a=reduce(t);if(threadIdx.x)return;
 int d=m-1;
 I delta2={__ddiv_rd(3.,d),__ddiv_ru(3.*d,d*d-1)};
 I pred=num(.5)*delta2*curv;
 I r=z*I{__ddiv_rd(1.,pred.h),__ddiv_ru(1.,pred.l)};
 if(!(a.l<=1&&a.h>=1&&a.h-a.l<1.e-8&&z.l>0&&pred.l>0&&r.h>=r.l))bad++;
 printf("n=%d dM=[%.15g,%.15g] loss_over_quadratic=[%.12g,%.12g] errors=%d\n",3*m,z.l,z.h,r.l,r.h,bad);
}
int main(){
 integer<<<1,1>>>();
 for(int m:{5,9,13,17,25,33,41,49}){
  prep<<<1,1>>>(m);stress<<<blocks,256>>>(m);report<<<1,256>>>(m);
  if(cudaGetLastError()||cudaDeviceSynchronize())return 2;
 }
 int e;if(cudaMemcpyFromSymbol(&e,bad,4))return 2;return e!=0;
}
