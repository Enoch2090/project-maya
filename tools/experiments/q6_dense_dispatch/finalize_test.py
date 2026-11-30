from pathlib import Path
p=Path('/root/autodl-tmp/project-maya/tools/experiments/q6_dense_dispatch/random_test.mu');s=p.read_text()
s=s.replace('size_t mismatch=0;', 'size_t mismatch=0; if(sk)for(size_t i=0;i<ha.size();i++)if(ha[i]!=0x5a || hb[i]!=0x5a){printf("skip wrote hq\\n");return 7;}')
s=s.replace('size_t final_diff=0;', 'if(sk){const auto* aa=(unsigned char*)ya.data();const auto* bb=(unsigned char*)yb.data();for(int i=0;i<4096*4;i++)if(aa[i]!=0x5a || bb[i]!=0x5a){printf("skip wrote ffn\\n");return 8;}} size_t final_diff=0;')
s=s.replace('set_skip(nullptr);printf(',r'''
 set_skip(nullptr);
 for(int e=0;e<8;e++)plans[e]=(unsigned long long)((char*)c.pool+e*per);
 cudaMemcpy(c.plan_ptr,plans,sizeof(plans),cudaMemcpyHostToDevice);
 MoeDev bench{};bench.plan_ptr=(unsigned long long*)c.plan_ptr;bench.q6_gu=scratch;
 for(int mode:{0,1,1,0}){
 setenv("MAYA_GLM_Q6_DENSE_GU",mode?"1":"0",1);
 std::vector<float> times;cudaEvent_t ev0,ev1;cudaEventCreate(&ev0);cudaEventCreate(&ev1);
 for(int rep=-5;rep<30;rep++){
 cudaEventRecord(ev0);moe_gate_up(14,bench,8,4096,2048,10.f,c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);
 cudaEventRecord(ev1);cudaEventSynchronize(ev1);float ms;cudaEventElapsedTime(&ms,ev0,ev1);if(rep>=0){times.push_back(ms);printf("timing mode=%d sample=%d ms=%.9g\n",mode,rep,ms);}}
 std::sort(times.begin(),times.end());printf("benchmark mode=%d med_ms=%.9g\n",mode,times[15]);cudaEventDestroy(ev0);cudaEventDestroy(ev1);
 }
 printf(''')
p.write_text(s)
