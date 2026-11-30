import os, subprocess, sys
from pathlib import Path
r=Path('/root/autodl-tmp/project-maya'); d=r/'tools'/'experiments'/'q6_dense_dispatch'
def run(cmd, log, env=None):
    with open(log,'w') as f: return subprocess.call(cmd,cwd=str(r),env=env,stdout=f,stderr=subprocess.STDOUT)
assert (d/'build.exit').read_text().strip()=='0'
assert (d/'glm_fast.cu.o').stat().st_mtime >= (r/'src/kernels/cuda/glm_fast.cu').stat().st_mtime, 'glm_fast object stale'
cmd=['/usr/local/musa/bin/mcc','-DSTRATA_USE_MUSA=1','-DSTRATA_HAS_WMMA=0',
     '-I'+str(r/'third_party'/'ggml'),'-I'+str(r/'include'),'-I'+str(r/'include'/'strata'/'musa_compat'),
     '-I/usr/local/musa/include','-include',str(r/'include'/'strata'/'musa_compat'/'cuda_runtime.h'),
     '-O3','-DNDEBUG','-std=c++20','--cuda-gpu-arch=mp_22','-c',str(d/'shared_test.mu'),'-o',str(d/'shared_test.o')]
print('compile', flush=True); rc=run(cmd, d/'shared_test-build.log')
print('compile rc',rc,flush=True)
if rc: sys.exit(3)
cmd=['/usr/local/musa/bin/mcc','--cuda-gpu-arch=mp_22',str(d/'shared_test.o'),str(d/'glm_fast.cu.o'),
     str(r/'build-musa'/'libstrata_kernels.a'),'-L/usr/local/musa/lib','-lmusart',
     '-Wl,-Map='+str(d/'shared_link.map'),'-o',str(d/'shared_test')]
print('link',flush=True); rc=run(cmd,d/'shared_link.log'); print('link rc',rc,flush=True)
if rc: sys.exit(4)
env=os.environ.copy(); env['MUSA_VISIBLE_DEVICES']='2'; env['LD_LIBRARY_PATH']='/usr/local/musa/lib:'+env.get('LD_LIBRARY_PATH','')
print('run',flush=True); rc=run([str(d/'shared_test')],d/'shared.log',env=env)
(d/'shared.exit').write_text(str(rc)); print('run rc',rc,flush=True)
