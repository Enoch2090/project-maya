import copy
import json
from pathlib import Path
import struct
import unittest
from replay import run, legacy_records, align


def manifest():
    return {'gpu_budget_bytes':{'1':600,'2':600}, 'metadata_bytes_per_slot':32, 'admit_after_accesses':4,
            'layers':{'3':{'gpu':1,'experts':16,'blocks':1,'alignment':16,'cost_ms':{'compressed_compute':0.150628582,'expanded_compute':0.08712000025,'gpu_expand':0.2034628615,'h2d_compressed':0.7092913985}},
                      '4':{'gpu':2,'experts':16,'blocks':1,'alignment':16,'cost_ms':{'compressed_compute':0.150628582,'expanded_compute':0.08712000025,'gpu_expand':0.2034628615,'h2d_compressed':0.7092913985}}}}


def records(ids,layer=3,gpu=1):
    return [{'seq':i,'request':'synthetic','token':i,'phase':'decode','layer':layer,'gpu':gpu,'experts':[e],'weights':[1.0]} for i,e in enumerate(ids)]


class ReplayTests(unittest.TestCase):
    def test_align(self):
        self.assertEqual(align(110,16),112)
        self.assertEqual(align(262,16),272)
    def test_repeat(self):
        r=records([0]*20);m=manifest();base=run(r,m,False);hot=run(r,m,True)
        self.assertEqual(hot['stats']['builds'],1)
        self.assertEqual(hot['stats']['expanded_hits'],16)
        self.assertLess(hot['per_gpu']['1']['serial_ms'],base['per_gpu']['1']['serial_ms'])
    def test_cold(self):
        s=run(records(range(16)),manifest(),True)['stats']
        self.assertEqual(s.get('builds',0),0)
        self.assertEqual(s['misses'],16)
    def test_capacity_eviction(self):
        m=manifest();m['gpu_budget_bytes']['1']=144
        s=run(records([0,1,0]),m,False)['stats']
        self.assertEqual(s['misses'],3)
        self.assertLessEqual(s['peak_bytes_gpu_1'],144)
    def test_build_transient_capacity(self):
        m=manifest();m['gpu_budget_bytes']['1']=304
        s=run(records([0]*20),m,True)['stats']
        self.assertEqual(s.get('builds',0),0)
    def test_mixed_hot_cold(self):
        s=run(records([0]*8+list(range(1,16))+[0]*8),manifest(),True)['stats']
        self.assertGreater(s['builds'],1)
        self.assertGreater(s['evictions'],0)
    def test_gpu_isolation(self):
        m=manifest();r=records([0]*8)+records([0]*8,4,2)
        for i,row in enumerate(r):row['seq']=i
        s=run(r,m,True)
        self.assertEqual(s['stats']['builds'],2)
        self.assertEqual(set(s['per_gpu']),{'1','2'})
    def test_bad_owner(self):
        with self.assertRaises(ValueError):run(records([0],3,2),manifest(),True)
    def test_bad_sequence(self):
        r=records([0,0]);r[1]['seq']=0
        with self.assertRaises(ValueError):run(r,manifest(),True)
    def test_legacy(self):
        b=struct.pack('<iiii2f',3,2,1,2,0.25,0.75)
        self.assertEqual(list(legacy_records(b))[0]['experts'],[1,2])
        with self.assertRaises(ValueError):list(legacy_records(b[:-1]))


if __name__=='__main__':
    p=Path(__file__).resolve().parent
    # Synthetic layout uses actual full gate/up sizes; test geometry above is tiny for eviction cases.
    m=manifest()
    for l in m['layers'].values():l['blocks']=65536;l['alignment']=256
    m['gpu_budget_bytes']={'1':64*1024*1024,'2':64*1024*1024}
    (p/'synthetic-manifest.json').write_text(json.dumps(m,indent=2))
    (p/'synthetic-trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records([0]*20+list(range(1,16))+[0]*20)))
    unittest.main()
