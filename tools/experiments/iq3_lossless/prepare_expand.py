from pathlib import Path
p=Path(__file__).resolve().parent
raw=(p/'real110.bin').read_bytes()
per=2048*1760
(p/'expert0-110.bin').write_bytes(raw[:per]+raw[8*per:9*per])
# Every boundary layout byte is zero or 255, but d is finite 1.0.
blocks=[]
for pattern in [0,255]:
 b=b'\x00\x3c'+bytes([pattern])*108
 blocks.append(b*16)
(p/'boundary110.bin').write_bytes(b''.join(blocks))
