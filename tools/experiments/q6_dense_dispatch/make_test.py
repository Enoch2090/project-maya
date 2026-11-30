from pathlib import Path
r=Path('/root/autodl-tmp/project-maya');d=r/'tools/experiments/q6_dense_dispatch'
s=(r/'tools/experiments/dense_moe_controlled/controlled.mu').read_text();s=s[:s.index('struct Controlled')]
s+=r'''
int main(){
 auto c=make_case(14,2048);float* scratch;cudaMalloc((void**)&scratch,8*4096*4);
 std::vector<unsigned char>w(c.bytes);unsigned seed=173;
 auto rnd=[&](){seed=1664525*seed+1013904223;return seed;};
 // All Q6 code bytes and signed per-group scales are legal. Finite positive superblock scales.
 for(auto& b:w)b=rnd()>>24;
 for(size_t off=0;off<w.size();off+=210){w[off+208]=0;w[off+209]=0x18;}
 cudaMemcpy(c.pool,w.data(),w.size(),cudaMemcpyHostToDevice);
 std::vector<float>x(4096);float* xf;cudaMalloc((void**)&xf,4096*4);
 void *a,*b;cudaMalloc(&a,8*64*36);cudaMalloc(&b,8*64*36);
 unsigned long long plans[8];size_t per=c.bytes/8;
 std::vector<unsigned char>ha(8*64*36),hb(ha.size());
 int* skip;cudaMalloc((void**)&skip,4);
 for(float amp:{0.f,0.001f,0.1f,10.f})for(float limit:{0.1f,1.f,10.f})for(int mask:{0,85,255}) {
 for(int i=0;i<4096;i++)x[i]=amp*(int(rnd()%2001)-1000)/1000.f;
 cudaMemcpy(xf,x.data(),4096*4,cudaMemcpyHostToDevice);quantize_q8_1(xf,c.xq,4096,nullptr);
 for(int e=0;e<8;e++)plans[e]=(mask&(1<<e))?0:(unsigned long long)((char*)c.pool+e*per);
 cudaMemcpy(c.plan_ptr,plans,sizeof(plans),cudaMemcpyHostToDevice);
 for(int sk:{0,1}){
 cudaMemcpy(skip,&sk,4,cudaMemcpyHostToDevice);set_skip(skip);
 MoeDev md{};md.plan_ptr=(unsigned long long*)c.plan_ptr;md.q6_gu=scratch;
 cudaMemset(a,0x5a,ha.size());cudaMemset(b,0x5a,hb.size());
 setenv("MAYA_GLM_Q6_DENSE_GU","0",1);moe_gate_up(14,md,8,4096,2048,limit,c.xq,a,nullptr,0,nullptr,0,nullptr,nullptr);
 setenv("MAYA_GLM_Q6_DENSE_GU","1",1);moe_gate_up(14,md,8,4096,2048,limit,c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);
 cudaDeviceSynchronize();ck("random compare");cudaMemcpy(ha.data(),a,ha.size(),cudaMemcpyDeviceToHost);cudaMemcpy(hb.data(),b,hb.size(),cudaMemcpyDeviceToHost);
 size_t mismatch=0;for(size_t i=0;i<ha.size();i++)mismatch+=ha[i]!=hb[i];
 printf("amp=%g limit=%g null_mask=%d skip=%d mismatch=%zu\n",amp,limit,mask,sk,mismatch);fflush(stdout);if(mismatch)return 3;
 }}
 set_skip(nullptr);printf("launch_errors=%d\n",launch_errors());return launch_errors()!=0;
}
'''
(d/'random_test.mu').write_text(s)
