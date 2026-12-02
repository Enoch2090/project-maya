from pathlib import Path
root=Path('/root/autodl-tmp/project-maya')
s=Path('/root/autodl-tmp/research/r52/r52_probe.cu').read_text()
s=s[:s.index('int main(')]
# Fix q8_1 sum: 32 * 16 * 2^-5 = 16, half 0x4c00, not historical 1.
s=s.replace('h[i + 2] = 0x00; h[i + 3] = 0x3c;', 'h[i + 2] = 0x00; h[i + 3] = 0x4c;')
s += r'''
struct Controlled { MoeCase c; float* gu; void* dense_h; MvJob jobs[8]; };
static void dots(void* p) {
 auto& z=*(Controlled*)p;
 if(!mv(z.jobs,8,nullptr)) {fprintf(stderr,"mv rejected\n");exit(2);}
}
static void post(void* p) {
 auto& z=*(Controlled*)p;
 for(int e=0;e<8;e++) swiglu_q8(z.gu+e*4096,z.gu+e*4096+2048,10.f,2048,(char*)z.dense_h+e*64*36,nullptr);
}
static void dense_full(void* p) {dots(p);post(p);}
static float half_float(unsigned short h) {
 int sign=h>>15, exp=(h>>10)&31, m=h&1023;
 float v=exp?ldexpf(1.f+m/1024.f,exp-15):ldexpf(m/1024.f,-14);
 return sign?-v:v;
}
int main() {
 for(int type: {14,21}) {
 Controlled z{}; z.c=make_case(type,2048);
 cudaMalloc((void**)&z.gu,8*4096*sizeof(float));cudaMalloc(&z.dense_h,8*64*36);
 size_t per=2ull*2048*row_bytes(type,4096);
 for(int e=0;e<8;e++) {auto& j=z.jobs[e];j.w=(char*)z.c.pool+e*per;j.xq=z.c.xq;j.y=z.gu+e*4096;j.type=type;j.n_in=4096;j.n_out=4096;}
 moe_body(&z.c);dense_full(&z);cudaDeviceSynchronize();ck("controlled outputs");
 std::vector<unsigned char>a(8*64*36),b(a.size());
 cudaMemcpy(a.data(),z.c.hq,a.size(),cudaMemcpyDeviceToHost);cudaMemcpy(b.data(),z.dense_h,b.size(),cudaMemcpyDeviceToHost);
 size_t mismatch=0;double maxerr=0,maxval=0;size_t nonzero=0;
 for(size_t i=0;i<a.size();i++)mismatch+=a[i]!=b[i];
 for(size_t i=0;i<a.size();i+=36) {
 float da=half_float(a[i]|(a[i+1]<<8)),db=half_float(b[i]|(b[i+1]<<8));
 for(int j=0;j<32;j++){float va=da*(signed char)a[i+4+j],vb=db*(signed char)b[i+4+j];nonzero+=va!=0;maxerr=std::max(maxerr,(double)fabsf(va-vb));maxval=std::max(maxval,(double)fabsf(va));}
 }
 printf("check type=%d byte_mismatch=%zu max_abs=%g max_value=%g nonzero=%zu\n",type,mismatch,maxerr,maxval,nonzero);
 if(!nonzero || !std::isfinite(maxerr) || maxerr>0.02*(1+maxval))return 3;
 for(int mode=0;mode<4;mode++) {
 auto fn=mode==0?moe_body:mode==1?dense_full:mode==2?dots:post;
 void* arg=mode==0?(void*)&z.c:(void*)&z;
 Stat t=timeit(fn,arg,30,5,false,nullptr,0,nullptr);
 printf("controlled type=%d mode=%s med_ms=%.6f min_ms=%.6f Gval_s=%.3f weight_MB=%.6f\n",type,mode==0?"moe_full":mode==1?"dense_full":mode==2?"dense_dot":"post_only",t.med,t.mn,mode==3?0:134217728./(t.med*1e6),z.c.bytes/1e6);
 }
 cudaFree(z.gu);cudaFree(z.dense_h);free_case(z.c);
 }
 printf("launch_errors=%d\n",launch_errors());return launch_errors()!=0;
}
'''
p=root/'tools/experiments/dense_moe_controlled/controlled.mu'
assert not p.exists()
p.write_text(s)
