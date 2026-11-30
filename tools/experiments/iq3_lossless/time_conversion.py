"""CPU-only vectorized conversion timing; separate from C++ paired conversion."""
from pathlib import Path
import time,json
import numpy as np
p=Path(__file__).resolve().parent
raw=np.frombuffer((p/'real110.bin').read_bytes(),dtype=np.uint8).reshape(-1,110)
grid=np.frombuffer((p/'grid.bin').read_bytes(),dtype=np.uint8).reshape(512,4)
for mode in [166,262]:
 samples=[]
 for repeat in range(5):
  t=time.perf_counter()
  idx=raw[:,2:66].astype(np.uint16)|(((raw[:,66:74,None]>>np.arange(8))&1).reshape(-1,64).astype(np.uint16)<<8)
  output=np.empty((len(raw),mode),dtype=np.uint8);output[:,:2]=raw[:,:2]
  if mode==166:
   output[:,2:130]=idx.astype('<u2').view(np.uint8);output[:,130:]=raw[:,74:]
  else:
   signs=((raw[:,74:106,None]>>np.arange(8))&1).reshape(-1,256)
   output[:,2:258]=(grid[idx].reshape(-1,256).astype(np.int16)*(1-2*signs.astype(np.int16))).astype(np.int8).view(np.uint8)
   output[:,258:]=raw[:,106:]
  samples.append((time.perf_counter()-t)*1000)
 print(json.dumps({'format':mode,'cpu_numpy_conversion_ms':samples,'bytes':int(output.nbytes)}))
