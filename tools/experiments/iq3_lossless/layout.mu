#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <algorithm>
#define CK(x) do {auto z=(x);if(z!=musaSuccess){fprintf(stderr,"runtime %s:%d %s\n",__FILE__,__LINE__,musaGetErrorString(z));exit(2);}}while(0)
__device__ unsigned grid[512];
__device__ unsigned ld32(const unsigned char*p){return unsigned(p[0])|unsigned(p[1])<<8|unsigned(p[2])<<16|unsigned(p[3])<<24;}
// Same four-element signed integer dot in all formats; no scale is folded into bytes.
__device__ int dot4(unsigned a,unsigned b,int s){return __dp4a((int)a,(int)b,s);}
template<int B,bool DEBUG> __global__ void calc(const unsigned char*w,const signed char*x,float*y,int*groups,int rows){
 int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(row>=rows)return;
 float acc=0;
 for(int g=lane;g<128;g+=32){
 int sb=g/8,ib=g%8;const unsigned char*p=w+((size_t)row*16+sb)*B;int sum=0;
 for(int k=0;k<8;k++){
 unsigned q;
 if(B==262)q=ld32(p+2+ib*32+k*4);
 else{
 int idx=B==110?(p[2+ib*8+k]|(((p[66+ib]>>k)&1)<<8)):(p[2+(ib*8+k)*2]|p[3+(ib*8+k)*2]<<8);
 q=grid[idx];unsigned sg=p[(B==110?74:130)+ib*4+k/2]>>(4*(k%2));unsigned v=0;
 for(int j=0;j<4;j++){int a=(q>>(8*j))&255;if(sg&(1<<j))a=-a;v|=unsigned(a&255)<<(8*j);}q=v;
 }
 sum=dot4(q,ld32((const unsigned char*)x+g*32+k*4),sum);
 }
 int scaleoff=B==110?106:B==166?162:258;
 sum*=1+2*((p[scaleoff+ib/2]>>(4*(ib%2)))&15);
 if(DEBUG)groups[(size_t)row*128+g]=sum;
 unsigned short bits=p[0]|p[1]<<8;half d;memcpy(&d,&bits,2);
 // Exact shared ordering: block d times fixed activation d, then integer sum.
 acc+=__half2float(d)*0.00390625f*sum;
 }
 for(int off=16;off;off/=2)acc+=__shfl_down_sync(0xffffffff,acc,off);
 if(lane==0)y[row]=acc;
}
static std::vector<unsigned char> load(const char*path){std::ifstream f(path,std::ios::binary);if(!f){fprintf(stderr,"open %s failed\n",path);exit(2);}return {std::istreambuf_iterator<char>(f),{}};}
int main(int argc,char**argv){
 if(argc!=3){fprintf(stderr,"usage: layout raw110 grid512uint32\n");return 2;}CK(musaSetDevice(0));
 auto raw=load(argv[1]),tab=load(argv[2]);if(tab.size()!=2048||raw.size()%1760)return 2;
 int rows=raw.size()/1760;std::vector<unsigned char>h[3];h[0]=raw;h[1].resize(raw.size()/110*166);h[2].resize(raw.size()/110*262);
 auto start=std::chrono::steady_clock::now();
 for(size_t i=0;i<raw.size()/110;i++){
 auto*p=raw.data()+110*i;auto*a=h[1].data()+166*i;auto*b=h[2].data()+262*i;memcpy(a,p,2);memcpy(b,p,2);memcpy(a+130,p+74,36);memcpy(b+258,p+106,4);
 for(int k=0;k<64;k++){int idx=p[2+k]|(((p[66+k/8]>>(k%8))&1)<<8);a[2+2*k]=idx&255;a[3+2*k]=idx>>8;
 for(int j=0;j<4;j++){int pos=4*k+j;int val=tab[4*idx+j];b[2+pos]=(p[74+pos/8]&(1<<(pos%8)))?-val:val;}}
 }
 printf("cpu_conversion_both_ms %.9g\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
 CK(musaMemcpyToSymbol(grid,tab.data(),2048));signed char*x;CK(musaMalloc(&x,4096));signed char act[4096];for(int i=0;i<4096;i++)act[i]=(i*73+19)%256-128;CK(musaMemcpy(x,act,4096,musaMemcpyHostToDevice));
 unsigned char*d[3];float*y;int*ints;CK(musaMalloc(&y,rows*4));CK(musaMalloc(&ints,(size_t)rows*128*4));
 std::vector<float>out[3];std::vector<int>ref((size_t)rows*128),cur(ref.size());musaEvent_t a,b;CK(musaEventCreate(&a));CK(musaEventCreate(&b));
 for(int t=0;t<3;t++){CK(musaMalloc(&d[t],h[t].size()));CK(musaEventRecord(a));CK(musaMemcpy(d[t],h[t].data(),h[t].size(),musaMemcpyHostToDevice));CK(musaEventRecord(b));CK(musaEventSynchronize(b));float ms;CK(musaEventElapsedTime(&ms,a,b));printf("h2d format=%d bytes=%zu ms=%.9g allocation_payload=%zu\n",t,h[t].size(),ms,h[t].size());}
 auto launch=[&](int t,bool debug){if(debug){if(t==0)calc<110,true><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);if(t==1)calc<166,true><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);if(t==2)calc<262,true><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);}else{if(t==0)calc<110,false><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);if(t==1)calc<166,false><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);if(t==2)calc<262,false><<<(rows+3)/4,128>>>(d[t],x,y,ints,rows);}CK(musaGetLastError());};
 for(int t=0;t<3;t++){launch(t,true);CK(musaDeviceSynchronize());out[t].resize(rows);CK(musaMemcpy(out[t].data(),y,rows*4,musaMemcpyDeviceToHost));CK(musaMemcpy(cur.data(),ints,cur.size()*4,musaMemcpyDeviceToHost));if(t==0)ref=cur;size_t ni=0,nf=0;for(size_t i=0;i<ref.size();i++)ni+=ref[i]!=cur[i];for(int i=0;i<rows;i++){nf+=memcmp(&out[0][i],&out[t][i],4)!=0;if(!std::isfinite(out[t][i]))return 3;}printf("check format=%d rows=%d groups=%zu int_mismatch=%zu float_bit_mismatch=%zu\n",t,rows,ref.size(),ni,nf);if(ni||nf)return 3;}
 // Host deterministic SwiGLU plus q8_1 comparison, outside timed compute.
 std::vector<unsigned char> qref;
 for(int t=0;t<3;t++){std::vector<unsigned char> q;
 if(rows%4096==0){int n=rows/2;for(int base=0;base<n;base+=32){float v[32],am=0;for(int j=0;j<32;j++){float g=fminf(10.f,fmaxf(-10.f,out[t][base+j]));float u=fminf(10.f,fmaxf(-10.f,out[t][n+base+j]));v[j]=g/(1.f+expf(-g))*u;am=fmaxf(am,fabsf(v[j]));}float dscale=am/127.f;half dh=__float2half(dscale);unsigned short bits;memcpy(&bits,&dh,2);q.push_back(bits&255);q.push_back(bits>>8);int sum=0;signed char codes[32];for(int j=0;j<32;j++){codes[j]=dscale?int(nearbyintf(v[j]/dscale)):0;sum+=codes[j];}half sh=__float2half(dscale*sum);memcpy(&bits,&sh,2);q.push_back(bits&255);q.push_back(bits>>8);for(auto c:codes)q.push_back((unsigned char)c);}}
 if(t==0)qref=q;size_t nq=0;for(size_t i=0;i<q.size();i++)nq+=q[i]!=qref[i];printf("host_post format=%d q8_bytes=%zu mismatch=%zu production_post_tested=0\n",t,q.size(),nq);if(nq)return 4;
 }
 // Pairwise ABBA against original; raw timing samples retained.
 for(int candidate:{1,2})for(int round=0;round<5;round++)for(int t:{0,candidate,candidate,0}){for(int i=0;i<3;i++)launch(t,false);CK(musaDeviceSynchronize());for(int rep=0;rep<10;rep++){CK(musaEventRecord(a));launch(t,false);CK(musaEventRecord(b));CK(musaEventSynchronize(b));float ms;CK(musaEventElapsedTime(&ms,a,b));printf("sample candidate=%d round=%d format=%d rep=%d ms=%.9g\n",candidate,round,t,rep,ms);}}
 for(auto p:d)CK(musaFree(p));CK(musaFree(x));CK(musaFree(y));CK(musaFree(ints));CK(musaEventDestroy(a));CK(musaEventDestroy(b));return 0;
}
