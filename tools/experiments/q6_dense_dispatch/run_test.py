import os,select,subprocess
from pathlib import Path
r=Path('/root/autodl-tmp/project-maya');d=r/'tools/experiments/q6_dense_dispatch'
try:
 fd=os.pidfd_open(138944);select.select([fd],[],[]);os.close(fd)
except ProcessLookupError:pass
assert (d/'build.exit').read_text().strip()=='0'
assert (d/'glm_fast.cu.o').stat().st_mtime >= (r/'src/kernels/cuda/glm_fast.cu').stat().st_mtime
assert (d/'build.exit').stat().st_mtime >= (r/'src/kernels/cuda/glm_fast.cu').stat().st_mtime
cmd=['/usr/local/musa/bin/mcc','--cuda-gpu-arch=mp_22',str(d/'random_test.o'),str(d/'glm_fast.cu.o'),str(r/'build-musa/libstrata_kernels.a'),'-L/usr/local/musa/lib','-lmusart','-Wl,-Map='+str(d/'link.map'),'-o',str(d/'random_test')]
with (d/'link.log').open('w') as f:rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
(d/'link.exit').write_text(str(rc))
if rc:raise SystemExit(rc)
env=os.environ.copy();env['MUSA_VISIBLE_DEVICES']='2';env['LD_LIBRARY_PATH']='/usr/local/musa/lib:'+env.get('LD_LIBRARY_PATH','')
with (d/'random.log').open('w') as f:rc=subprocess.call([str(d/'random_test')],env=env,stdout=f,stderr=subprocess.STDOUT)
(d/'random.exit').write_text(str(rc))
