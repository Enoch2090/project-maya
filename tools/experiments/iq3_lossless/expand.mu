#define main prior_layout_main
#include "layout.mu"
#undef main
__global__ void expand262(const unsigned char*src,unsigned char*dst,size_t blocks){
 size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(k>=blocks*64)return;size_t sb=k/64;int c=k%64;
 auto*p=src+sb*110;auto*q=dst+sb*262;int idx=p[2+c]|(((p[66+c/8]>>(c%8))&1)<<8);unsigned word=grid[idx];int sg=p[74+c/2]>>(4*(c%2));
 for(int j=0;j<4;j++){int v=(word>>(8*j))&255;q[2+c*4+j]=(sg&(1<<j))?-v:v;}
 if(c==0){q[0]=p[0];q[1]=p[1];for(int j=0;j<4;j++)q[258+j]=p[106+j];}
}
int main(int argc,char**argv){
 if(argc!=3)return 2;CK(musaSetDevice(0));auto raw=load(argv[1]),tab=load(argv[2]);if(tab.size()!=2048||raw.size()%1760)return 2;CK(musaMemcpyToSymbol(grid,tab.data(),2048));
 size_t blocks=raw.size()/110;int rows=blocks/16;unsigned char*c,*e;CK(musaMalloc(&c,raw.size()));CK(musaMalloc(&e,blocks*262));float*y;int*ints;signed char*x;CK(musaMalloc(&y,rows*4));CK(musaMalloc(&ints,(size_t)rows*128*4));CK(musaMalloc(&x,4096));signed char act[4096];for(int i=0;i<4096;i++)act[i]=(i*73+19)%256-128;CK(musaMemcpy(x,act,4096,musaMemcpyHostToDevice));musaEvent_t a,b;CK(musaEventCreate(&a));CK(musaEventCreate(&b));
 for(int i=0;i<10;i++){CK(musaEventRecord(a));CK(musaMemcpy(c,raw.data(),raw.size(),musaMemcpyHostToDevice));CK(musaEventRecord(b));CK(musaEventSynchronize(b));float ms;CK(musaEventElapsedTime(&ms,a,b));printf("h2d sample=%d bytes=%zu ms=%.9g\n",i,raw.size(),ms);}
 auto expand=[&]{expand262<<<(blocks*64+255)/256,256>>>(c,e,blocks);CK(musaGetLastError());};
 expand();CK(musaDeviceSynchronize());std::vector<unsigned char>host(blocks*262);CK(musaMemcpy(host.data(),e,host.size(),musaMemcpyDeviceToHost));size_t mismatch=0;
 for(size_t sb=0;sb<blocks;sb++){auto*p=raw.data()+110*sb;auto*q=host.data()+262*sb;for(int j=0;j<2;j++)mismatch+=p[j]!=q[j];for(int j=0;j<4;j++)mismatch+=p[106+j]!=q[258+j];for(int k=0;k<64;k++){int idx=p[2+k]|(((p[66+k/8]>>(k%8))&1)<<8);for(int j=0;j<4;j++){int pos=k*4+j;int v=tab[idx*4+j];unsigned char expected=p[74+pos/8]&(1<<(pos%8))?-v:v;mismatch+=expected!=q[2+pos];}}}
 printf("expand_check blocks=%zu byte_mismatch=%zu compressed=%zu expanded=%zu rows=%d\n",blocks,mismatch,raw.size(),host.size(),rows);if(mismatch)return 3;
 for(int i=0;i<30;i++){CK(musaEventRecord(a));expand();CK(musaEventRecord(b));CK(musaEventSynchronize(b));float ms;CK(musaEventElapsedTime(&ms,a,b));printf("expand sample=%d ms=%.9g\n",i,ms);}
 std::vector<int>gi((size_t)rows*128),gj(gi.size());std::vector<float>fi(rows),fj(rows);
 calc<110,true><<<(rows+3)/4,128>>>(c,x,y,ints,rows);CK(musaDeviceSynchronize());CK(musaMemcpy(gi.data(),ints,gi.size()*4,musaMemcpyDeviceToHost));CK(musaMemcpy(fi.data(),y,rows*4,musaMemcpyDeviceToHost));
 calc<262,true><<<(rows+3)/4,128>>>(e,x,y,ints,rows);CK(musaDeviceSynchronize());CK(musaMemcpy(gj.data(),ints,gj.size()*4,musaMemcpyDeviceToHost));CK(musaMemcpy(fj.data(),y,rows*4,musaMemcpyDeviceToHost));size_t ni=0,nf=0;for(size_t i=0;i<gi.size();i++)ni+=gi[i]!=gj[i];for(int i=0;i<rows;i++)nf+=memcmp(&fi[i],&fj[i],4)!=0;printf("compute_check int_mismatch=%zu float_bit_mismatch=%zu\n",ni,nf);if(ni||nf)return 4;
 auto compute=[&](int mode){if(mode==0)calc<110,false><<<(rows+3)/4,128>>>(c,x,y,ints,rows);else calc<262,false><<<(rows+3)/4,128>>>(e,x,y,ints,rows);CK(musaGetLastError());};
 for(int round=0;round<5;round++)for(int mode:{0,1,1,0}){for(int i=0;i<3;i++)compute(mode);CK(musaDeviceSynchronize());for(int rep=0;rep<10;rep++){CK(musaEventRecord(a));compute(mode);CK(musaEventRecord(b));CK(musaEventSynchronize(b));float ms;CK(musaEventElapsedTime(&ms,a,b));printf("compute round=%d mode=%d rep=%d ms=%.9g\n",round,mode,rep,ms);}}
 CK(musaFree(c));CK(musaFree(e));CK(musaFree(y));CK(musaFree(ints));CK(musaFree(x));CK(musaEventDestroy(a));CK(musaEventDestroy(b));return 0;
}
