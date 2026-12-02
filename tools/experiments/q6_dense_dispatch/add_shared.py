from pathlib import Path
r=Path('/root/autodl-tmp/project-maya');p=r/'src/kernels/cuda/glm_fast.cu';s=p.read_text();s=s.replace('d.scratch_never', 'd.scratch_never')
s=s.replace('(!d.plan_ptr)?5:(sh_down || sh_out)?6:1;','''(!d.plan_ptr)?5:
                 ((sh_down || sh_out) && !(sh_down && sh_out && sh_hq && n_ff_sh>0 && n_ff_sh%256==0 &&
                    (sh_type==8 || sh_type==14)))?6:1;''')
a='    if (q6reason==1) {'
b=a+'''
        if (sh_down && sh_out) {
            MvBatch b{};b.n=1;b.skip=d.skip;
            b.j[0].w=sh_down;b.j[0].xq=sh_hq;b.j[0].y=sh_out;b.j[0].type=sh_type;
            b.j[0].n_in=n_ff_sh;b.j[0].n_out=n_embd;
            b.blk_end[0]=(n_embd+MV_ROWS-1)/MV_ROWS;
            if(sh_type==14)mv_kernel_t<14><<<b.blk_end[0],256,0,s>>>(b);
            else mv_kernel_t<8><<<b.blk_end[0],256,0,s>>>(b);
        }'''
assert a in s;s=s.replace(a,b);p.write_text(s)
