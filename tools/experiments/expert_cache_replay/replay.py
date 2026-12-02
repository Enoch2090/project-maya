#!/usr/bin/env python3
"""CPU-only causal byte-budget replay; predictions are not model timings."""
import argparse
from collections import Counter, OrderedDict
import json
import math
from pathlib import Path
import struct


def align(n, a):
    if n < 0 or a <= 0:
        raise ValueError('invalid allocation')
    return (n+a-1)//a*a


def legacy_records(data):
    """Legacy dump lacks token/device/phase; return ordinal routes only."""
    offset = 0
    while offset < len(data):
        if len(data)-offset < 8:
            raise ValueError('truncated legacy header')
        layer, k = struct.unpack_from('<ii', data, offset)
        offset += 8
        if layer < 0 or not 1 <= k <= 64 or len(data)-offset < 8*k:
            raise ValueError('invalid/truncated legacy route')
        ids = list(struct.unpack_from(f'<{k}i', data, offset))
        weights = list(struct.unpack_from(f'<{k}f', data, offset+4*k))
        offset += 8*k
        if min(ids) < 0 or len(set(ids)) != k or not all(math.isfinite(w) for w in weights):
            raise ValueError('invalid legacy IDs/weights')
        yield {'layer':layer, 'experts':ids, 'weights':weights}


def validate(records, manifest):
    if manifest['admit_after_accesses'] < 1 or manifest['metadata_bytes_per_slot'] < 0:
        raise ValueError('invalid admission or metadata size')
    if any(v < 0 for v in manifest['gpu_budget_bytes'].values()):
        raise ValueError('negative GPU budget')
    for layer in manifest['layers'].values():
        if layer['blocks'] <= 0 or layer['alignment'] <= 0 or str(layer['gpu']) not in manifest['gpu_budget_bytes']:
            raise ValueError('invalid geometry or ownership')
        if not all(math.isfinite(v) and v >= 0 for v in layer['cost_ms'].values()):
            raise ValueError('invalid cost')
    prev = -1
    for r in records:
        if not isinstance(r['seq'], int) or r['seq'] <= prev:
            raise ValueError('seq must strictly increase')
        prev = r['seq']
        if not isinstance(r['token'], int) or r['token'] < 0 or not r['request'] or not r['phase']:
            raise ValueError('token/request/phase required, never infer from old dumps')
        layer = manifest['layers'][str(r['layer'])]
        if r['gpu'] != layer['gpu']:
            raise ValueError('route GPU differs from layer ownership')
        ids = r['experts']
        if not ids or len(ids) != len(r['weights']) or len(set(ids)) != len(ids):
            raise ValueError('invalid topk')
        if any(not isinstance(e,int) or not 0 <= e < layer['experts'] for e in ids):
            raise ValueError('expert ID outside layer')
        if not all(math.isfinite(w) for w in r['weights']):
            raise ValueError('nonfinite route weight')


def run(records, manifest, expand):
    validate(records, manifest)
    pools = {str(g):OrderedDict() for g in manifest['gpu_budget_bytes']}
    used = Counter(); freq = Counter(); stats = Counter(); per_gpu = {}
    def drop(g, key, eviction=True):
        entry = pools[g].pop(key)
        used[g] -= entry[1]
        if eviction:
            stats['evictions'] += 1
    def admit(g, key, kind, size):
        budget = manifest['gpu_budget_bytes'][g]
        if size > budget:
            return False
        if key in pools[g]:
            drop(g, key, eviction=False)
        while used[g]+size > budget:
            drop(g, next(iter(pools[g])))
        pools[g][key] = (kind,size)
        used[g] += size
        stats['peak_bytes_gpu_'+g] = max(stats['peak_bytes_gpu_'+g],used[g])
        return True
    for r in records:
        g = str(r['gpu']); layer = manifest['layers'][str(r['layer'])]
        c = align(layer['blocks']*110, layer['alignment']) + manifest['metadata_bytes_per_slot']
        e = align(layer['blocks']*262, layer['alignment']) + manifest['metadata_bytes_per_slot']
        costs = layer['cost_ms']
        route_compute = route_transfer = route_build = 0.0
        for expert in r['experts']:
            key = (r['layer'],expert)
            freq[(g,key)] += 1
            stats['accesses'] += 1
            current = pools[g].get(key)
            if current:
                pools[g].move_to_end(key)
                kind = current[0]
                stats[kind+'_hits'] += 1
            else:
                kind = 'compressed'
                stats['misses'] += 1
                route_transfer += costs['h2d_compressed']
                stats['h2d_bytes'] += layer['blocks']*110
                admit(g,key,kind,c)
            route_compute += costs['expanded_compute' if kind == 'expanded' else 'compressed_compute']
            # Current miss always computes compressed. Build after this access.
            if expand and kind != 'expanded' and freq[(g,key)] >= manifest['admit_after_accesses']:
                if e+c <= manifest['gpu_budget_bytes'][g]:
                    route_build += costs['gpu_expand']
                    stats['builds'] += 1
                    stats['expand_read_bytes'] += layer['blocks']*110
                    stats['expand_write_bytes'] += layer['blocks']*262
                    admit(g,key,'expanded',e+c)  # Source and destination coexist while building.
                    pools[g][key] = ('expanded',e)
                    used[g] -= c
        x = per_gpu.setdefault(g,Counter())
        x['compute_ms'] += route_compute; x['h2d_ms'] += route_transfer; x['expand_ms'] += route_build
        x['serial_ms'] += route_compute+route_transfer+route_build
        # Lower bound only: ignores dependencies and cross-route resource contention.
        x['perfect_overlap_lower_bound_ms'] += max(route_compute,route_transfer+route_build)
    return {'condition_only':True, 'policy':'selective_expanded' if expand else 'compressed_only', 'stats':dict(stats), 'per_gpu':{g:dict(v) for g,v in per_gpu.items()}, 'model_limits':['RAM compressed copy always available; no disk', 'synchronous build publication after each expert; no real asynchronous timing', 'shared byte-budget LRU with causal cumulative-count admission', 'costs are standalone expert measurements, not production kernel measurements', 'overlap figure is optimistic bound, not a schedulable timeline']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', required=True)
    p.add_argument('--manifest')
    p.add_argument('--inspect-legacy', action='store_true')
    a = p.parse_args()
    if a.inspect_legacy:
        rows = list(legacy_records(Path(a.trace).read_bytes()))
        print(json.dumps({'routes':len(rows),'topk_counts':dict(Counter(len(r['experts']) for r in rows)), 'token_device_phase_known':False}))
        return
    if not a.manifest:
        p.error('--manifest required for replay')
    m = json.loads(Path(a.manifest).read_text())
    records = [json.loads(line) for line in Path(a.trace).read_text().splitlines() if line.strip()]
    print(json.dumps([run(records,m,False),run(records,m,True)],indent=2))


if __name__ == '__main__':
    main()
