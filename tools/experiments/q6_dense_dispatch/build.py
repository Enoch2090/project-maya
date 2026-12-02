import subprocess,shlex
from pathlib import Path
r=Path('/root/autodl-tmp/project-maya');d=r/'tools/experiments/q6_dense_dispatch'
line=next(x for x in (d/'original-build-commands.txt').read_text().splitlines() if ' -c ' in x and x.endswith('/glm_fast.cu'))
a=shlex.split(line);out=[];i=0
while i<len(a):
 if a[i] in ['-MT','-MF','-o']:
  if a[i]=='-o':out+=['-o',str(d/'glm_fast.cu.o')]
  i+=2;continue
 if a[i]!='-MD':out.append(a[i])
 i+=1
(d/'compile-command.txt').write_text(shlex.join(out))
with (d/'build.log').open('w') as f:
 rc=subprocess.call(out,cwd=r,stdout=f,stderr=subprocess.STDOUT)
(d/'build.exit').write_text(str(rc))
