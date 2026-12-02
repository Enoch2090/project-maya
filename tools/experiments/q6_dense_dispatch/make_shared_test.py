from pathlib import Path
r=Path('/root/autodl-tmp/project-maya');d=r/'tools/experiments/q6_dense_dispatch';s=(d/'random_test.mu').read_text()
s=s.replace('int* skip;cudaMalloc((void**)&skip,4);','''int* skip;cudaMalloc((void**)&skip,4);
 void *shq,*sw8;float *sha,*shb;
 cudaMalloc(&shq,64*36);cudaMalloc((void**)&sha,4096*4);cudaMalloc((void**)&shb,4096*4);
 std::vector<unsigned char> ws8(4096*64*34);for(auto& v:ws8)v=rnd()>>24;
 for(size_t i=0;i<ws8.size();i+=34){ws8[i]=0;ws8[i+1]=0x18;}
 cudaMalloc(&sw8,ws8.size());cudaMemcpy(sw8,ws8.data(),ws8.size(),cudaMemcpyHostToDevice);
''')
s=s.replace('for(float amp:', 'for(int shared:{0,8,14})for(int cpu:{0,1})for(float amp:')
s=s.replace('for(int sk:{0,1}){','''quantize_q8_1(xf+2048,shq,2048,nullptr);
 cudaMemcpy(cf,&cpu,4,cudaMemcpyHostToDevice);
 const void* sw=shared==8?sw8:shared==14?(char*)c.pool+2ull*2048*3360:nullptr;
 for(int sk:{0,1}){''')
s=s.replace('md.plan_w=dpw;md.cpu_flag=cf;','md.plan_w=dpw;md.cpu_flag=cf;md.cpu_part=xf;')
s=s.replace('cudaMemset(a,0x5a,ha.size());','cudaMemset(sha,0x5a,4096*4);cudaMemset(shb,0x5a,4096*4);cudaMemset(a,0x5a,ha.size());')
s=s.replace('c.xq,a,nullptr,0,nullptr,0,nullptr,nullptr);','c.xq,a,sw,shared,shq,2048,shared?sha:nullptr,nullptr);')
s=s.replace('c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);','c.xq,b,sw,shared,shq,2048,shared?shb:nullptr,nullptr);',1)
s=s.replace('a,nullptr,oa,nullptr);','a,shared?sha:nullptr,oa,nullptr);').replace('b,nullptr,ob,nullptr);','b,shared?shb:nullptr,ob,nullptr);')
s=s.replace('size_t final_diff=0;', '''if(shared){
 std::vector<unsigned char> sa(4096*4),sb(sa.size());cudaMemcpy(sa.data(),sha,sa.size(),cudaMemcpyDeviceToHost);cudaMemcpy(sb.data(),shb,sb.size(),cudaMemcpyDeviceToHost);
 for(size_t i=0;i<sa.size();i++)if(sa[i]!=sb[i] || (sk && (sa[i]!=0x5a || sb[i]!=0x5a))){printf("shared output mismatch type=%d cpu=%d skip=%d\\n",shared,cpu,sk);return 9;}
 }
 size_t final_diff=0;''')
s=s.replace('printf("amp=%g limit=', 'printf("shared=%d cpu=%d amp=%g limit=').replace('amp,limit,mask,sk,mismatch);','shared,cpu,amp,limit,mask,sk,mismatch);')
# Measure each shared format separately, including extra shared launch.
s=s.replace('for(int mode:{0,1,1,0}){','for(int shared:{0,8,14})for(int mode:{0,1,1,0}){')
s=s.replace('c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);','c.xq,b,shared==8?sw8:shared==14?(char*)c.pool+2ull*2048*3360:nullptr,shared,shq,2048,shared?shb:nullptr,nullptr);')
s=s.replace('printf("timing mode=%d sample=%d ms=%.9g\\n",mode,rep,ms);','printf("timing shared=%d mode=%d sample=%d ms=%.9g\\n",shared,mode,rep,ms);')
s=s.replace('printf("benchmark mode=%d med_ms=%.9g\\n",mode,times[15]);','printf("benchmark shared=%d mode=%d med_ms=%.9g\\n",shared,mode,times[15]);')
s=s.replace('printf("launch_errors=%d\\n",launch_errors());', 'auto st=q6_dense_stats();printf("dispatch requested=%llu taken=%llu shared_fallback=%llu\\n",(unsigned long long)st.requested,(unsigned long long)st.taken,(unsigned long long)st.shared);printf("launch_errors=%d\\n",launch_errors());')
(d/'shared_test.mu').write_text(s)
