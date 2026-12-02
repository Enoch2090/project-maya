#!/usr/bin/env python3
# task-5 shared test driver: independent glm_fast.cu.o (same command random_test used) + shared_test.mu,
# linked against the frozen build-musa kernel archive only for the symbols the test does not recompile.
# Writes shared.log / shared.exit; run with setsid so an SSH timeout cannot kill it.
import os, shlex, subprocess, sys
from pathlib import Path

r = Path('/root/autodl-tmp/project-maya')
d = r / 'tools' / 'experiments' / 'q6_dense_dispatch'

def log(msg):
    print(msg, flush=True)

def run(cmd, logfile, cwd=None, env=None):
    with open(logfile, 'w') as f:
        rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return rc

# 1. the engine's own glm_fast.cu compile command, output into the probe dir (build.py's recipe)
line = next(x for x in (d / 'original-build-commands.txt').read_text().splitlines()
            if ' -c ' in x and x.endswith('/glm_fast.cu'))
a = shlex.split(line)
out, i = [], 0
while i < len(a):
    if a[i] in ['-MT', '-MF', '-o']:
        if a[i] == '-o':
            out += ['-o', str(d / 'glm_fast.cu.o')]
        i += 2
        continue
    if a[i] != '-MD':
        out.append(a[i])
    i += 1
log('compiling glm_fast.cu.o ...')
rc = run(out, d / 'build.log', cwd=str(r))
log(f'glm_fast.cu.o rc={rc}')
if rc:
    sys.exit(2)
(d / 'build.exit').write_text(str(rc))

# 2. the test (host + device; .mu is a MUSA source)
cmd = ['/usr/local/musa/bin/mcc',
       '-DSTRATA_USE_MUSA=1', '-DSTRATA_HAS_WMMA=0',
       '-I' + str(r / 'third_party' / 'ggml'),
       '-I' + str(r / 'include'),
       '-I' + str(r / 'include' / 'strata' / 'musa_compat'),
       '-I/usr/local/musa/include',
       '-include', str(r / 'include' / 'strata' / 'musa_compat' / 'cuda_runtime.h'),
       '-O3', '-DNDEBUG', '-std=c++20', '--cuda-gpu-arch=mp_22',
       '-c', str(d / 'shared_test.mu'), '-o', str(d / 'shared_test.o')]
log('compiling shared_test.mu ...')
rc = run(cmd, d / 'shared_test-build.log', cwd=str(r))
log(f'shared_test.o rc={rc}')
if rc:
    sys.exit(3)

# 3. link
cmd = ['/usr/local/musa/bin/mcc', '--cuda-gpu-arch=mp_22',
       str(d / 'shared_test.o'), str(d / 'glm_fast.cu.o'),
       str(r / 'build-musa' / 'libstrata_kernels.a'),
       '-L/usr/local/musa/lib', '-lmusart',
       '-Wl,-Map=' + str(d / 'shared_link.map'),
       '-o', str(d / 'shared_test')]
log('linking shared_test ...')
rc = run(cmd, d / 'shared_link.log')
log(f'link rc={rc}')
if rc:
    sys.exit(4)

# 4. run on physical GPU 2
env = os.environ.copy()
env['MUSA_VISIBLE_DEVICES'] = '2'
env['LD_LIBRARY_PATH'] = '/usr/local/musa/lib:' + env.get('LD_LIBRARY_PATH', '')
log('running shared_test on MUSA_VISIBLE_DEVICES=2 ...')
rc = run([str(d / 'shared_test')], d / 'shared.log', env=env)
(d / 'shared.exit').write_text(str(rc))
log(f'shared_test rc={rc}')
