import struct
p='/root/autodl-tmp/models/GLM53-Q6K/GLM-5.3-Flash-UD-Q6_K_XL-00001-of-00007.gguf'
import sys
f=open(sys.argv[1] if len(sys.argv)>1 else p,'rb')
def u(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
def st():return f.read(u('Q')).decode()
sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def skip(t):
 if t==8:st()
 elif t==9:
  tt=u('I');n=u('Q')
  if tt in sizes:f.seek(sizes[tt]*n,1)
  else:
   for _ in range(n):skip(tt)
 else:f.seek(sizes[t],1)
assert f.read(4)==b'GGUF';version=u('I');nt=u('Q');nk=u('Q')
for _ in range(nk):name=st();t=u('I');skip(t)
for _ in range(nt):
 name=st();nd=u('I');dims=[u('Q') for _ in range(nd)];t=u('I');off=u('Q')
 if 'shexp' in name or 'shared' in name:print(name,t,dims)
