"""Extract metadata-selected true blocks; never guess GGUF offsets."""
from pathlib import Path
import hashlib,json,random,struct
from gguf import GGUFReader
from validate import codebook
root=Path(__file__).resolve().parent
source=Path('/root/autodl-tmp/models/Maya-L/GLM-5.3-Flash-Maya-L-IQ3_S-00001-of-00004.gguf')
grid=codebook('/root/autodl-tmp/llama.cpp/ggml/src/ggml-common.h')
(root/'grid.bin').write_bytes(bytes(v for row in grid for v in row))
r=GGUFReader(str(source));chunks=[];metadata=[]
for name in ['blk.3.ffn_gate_exps.weight','blk.3.ffn_up_exps.weight']:
 t=next(t for t in r.tensors if t.name==name)
 assert list(t.shape)==[4096,2048,288] and t.tensor_type.name=='IQ3_S'
 data=t.data[:8].tobytes();chunks.append(data)
 metadata.append({'name':name,'shape':[int(x) for x in t.shape],'type':t.tensor_type.name,'data_offset':int(t.data_offset),'expert_ids':list(range(8)),'sha256':hashlib.sha256(data).hexdigest()})
# Gate rows then up rows; both launch all 8 experts with identical geometry.
raw=b''.join(chunks);(root/'real110.bin').write_bytes(raw)
rng=random.Random(20261128)
blocks=[]
for i in range(1024):
 b=bytearray(rng.randrange(256) for _ in range(110));b[:2]=struct.pack('<e',rng.uniform(-0.01,0.01));blocks.append(b)
(root/'random110.bin').write_bytes(b''.join(blocks))
(root/'source.json').write_text(json.dumps({'source':str(source),'tensors':metadata,'real_bytes':len(raw),'real_sha256':hashlib.sha256(raw).hexdigest()},indent=2))
print(json.dumps(metadata,indent=2))
