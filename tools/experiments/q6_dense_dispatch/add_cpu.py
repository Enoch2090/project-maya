from pathlib import Path
p=Path('/root/autodl-tmp/project-maya/tools/experiments/q6_dense_dispatch/random_test.mu');s=p.read_text()
s=s.replace('int main(){',r'''
static float hf(unsigned h){int e=(h>>10)&31,m=h&1023;float x=e?ldexpf(1.f+m/1024.f,e-15):ldexpf(m/1024.f,-14);return h&32768?-x:x;}
static float weight(const unsigned char* b,int i){
 int n=i/128,l=i%32,q=(i%128)/32;const unsigned char* lo=b+n*64;const unsigned char* hi=b+128+n*32;
 int low=q==0?(lo[l]&15):q==1?(lo[l+32]&15):q==2?(lo[l]>>4):(lo[l+32]>>4);
 int code=(low|(((hi[l]>>(q*2))&3)<<4))-32;
 int scale=(signed char)b[192+n*8+l/16+q*2];return hf(b[208]|(b[209]<<8))*scale*code;
}
int main(){''')
a='size_t mismatch=0;for(size_t i=0;i<ha.size();i++)mismatch+=ha[i]!=hb[i];'
b=a+r'''
 if(!sk){
 std::vector<unsigned char> xh(128*36);std::vector<float> gh(8*4096);
 cudaMemcpy(xh.data(),c.xq,xh.size(),cudaMemcpyDeviceToHost);cudaMemcpy(gh.data(),scratch,gh.size()*4,cudaMemcpyDeviceToHost);
 for(int e=0;e<8;e++)for(int row:{0,17,2048,4095}) {
 double sum=0;
 if(plans[e])for(int i=0;i<4096;i++){
 const auto* ab=xh.data()+(i/32)*36;float xv=hf(ab[0]|(ab[1]<<8))*(signed char)ab[4+i%32];
 const auto* wb=w.data()+e*per+row*3360+(i/256)*210;
 sum+=weight(wb,i%256)*xv;
 }
 float got=gh[e*4096+row];if(!std::isfinite(got)||fabs(sum-got)>1e-4*(1+fabs(sum))){printf("CPU mismatch e=%d row=%d ref=%g got=%g\n",e,row,sum,got);return 5;}
 }
 }
'''
assert a in s;s=s.replace(a,b);p.write_text(s)
