from pathlib import Path
p=Path('/root/autodl-tmp/project-maya/tools/experiments/q6_dense_dispatch/random_test.mu');s=p.read_text()
s=s.replace('auto c=make_case(14,2048);float* scratch;','auto c=make_case(14,2048);cudaFree(c.pool);c.bytes=c.bytes*3/2;cudaMalloc(&c.pool,c.bytes);float* scratch;')
s=s.replace('std::vector<unsigned char>ha(8*64*36),hb(ha.size());','''std::vector<unsigned char>ha(8*64*36),hb(ha.size());
 float rw[8]={0.01f,0.04f,0.08f,0.12f,0.15f,0.17f,0.19f,0.24f};float *dpw,*oa,*ob;int *cf;
 cudaMalloc((void**)&dpw,sizeof(rw));cudaMemcpy(dpw,rw,sizeof(rw),cudaMemcpyHostToDevice);
 cudaMalloc((void**)&oa,4096*4);cudaMalloc((void**)&ob,4096*4);cudaMalloc((void**)&cf,4);cudaMemset(cf,0,4);
''')
s=s.replace('md.q6_gu=scratch;','md.q6_gu=scratch;md.plan_w=dpw;md.cpu_flag=cf;')
s=s.replace('if(!sk && !plans[e])mismatch+=(ha[i]!=0x5a || hb[i]!=0);else mismatch+=ha[i]!=hb[i];','mismatch+=ha[i]!=hb[i];')
s=s.replace('printf("amp=%g limit=', '''cudaMemset(oa,0x5a,4096*4);cudaMemset(ob,0x5a,4096*4);
 moe_down(14,md,8,4096,2048,2ull*2048*3360,a,nullptr,oa,nullptr);
 moe_down(14,md,8,4096,2048,2ull*2048*3360,b,nullptr,ob,nullptr);
 cudaDeviceSynchronize();std::vector<float>ya(4096),yb(4096);
 cudaMemcpy(ya.data(),oa,4096*4,cudaMemcpyDeviceToHost);cudaMemcpy(yb.data(),ob,4096*4,cudaMemcpyDeviceToHost);
 size_t final_diff=0;for(int i=0;i<4096;i++)final_diff+=memcmp(&ya[i],&yb[i],4)!=0;
 if(final_diff){printf("ffn_mismatch=%zu\\n",final_diff);return 6;}
 printf("amp=%g limit=''')
p.write_text(s)
