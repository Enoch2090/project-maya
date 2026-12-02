#!/usr/bin/env python3
"""CPU-only IQ3_S layout conversion and integer arithmetic validation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import struct


def codebook(path):
    text = Path(path).read_text()
    match = re.search(r'GGML_TABLE_BEGIN\(uint32_t,\s*iq3s_grid,\s*512\)(.*?)GGML_TABLE_END', text, re.S)
    if not match:
        raise ValueError('expected complete 512-entry iq3s_grid table')
    words = [int(x, 16) for x in re.findall(r'0x([0-9a-fA-F]+)', match[1])]
    if len(words) != 512:
        raise ValueError('wrong codebook length')
    grid = [tuple(w.to_bytes(4, 'little')) for w in words]
    assert all(0 < v <= 127 for row in grid for v in row)
    return grid


def convert(raw, grid):
    if len(raw) != 110:
        raise ValueError('expected exactly one 110-byte IQ3_S block')
    indexes = [raw[2+i] | (((raw[66+i//8] >> (i%8)) & 1) << 8) for i in range(64)]
    # Original signs are eight bits per eight consecutive output weights.
    signed = []
    for i, idx in enumerate(indexes):
        for j, magnitude in enumerate(grid[idx]):
            pos = i*4+j
            signed.append(-magnitude if raw[74+pos//8] & (1 << (pos%8)) else magnitude)
    merged = raw[:2] + struct.pack('<64H', *indexes) + raw[74:]
    expanded = raw[:2] + struct.pack('<256b', *signed) + raw[106:]
    assert len(merged) == 166 and len(expanded) == 262
    return merged, expanded


def reference(raw, grid):
    # Independent scalar transcription of dq_iq3_s's ib/il/j mapping.
    result = [0]*256
    for ib in range(8):
        for il in range(4):
            signs = raw[74+4*ib+il]
            for half in range(2):
                low = raw[2+8*ib+2*il+half]
                high = (raw[66+ib] >> (2*il+half)) & 1
                word = grid[low+256*high]
                for j in range(4):
                    result[32*ib+8*il+4*half+j] = word[j]*(-1 if signs & (1 << (4*half+j)) else 1)
    return result


def decode_merged(data, grid):
    indexes = struct.unpack('<64H', data[2:130])
    if any(i > 511 for i in indexes):
        raise ValueError('invalid index')
    return [grid[indexes[p//4]][p%4]*(-1 if data[130+p//8] & (1 << (p%8)) else 1) for p in range(256)]


def multipliers(scales):
    return [1+2*((scales[i//2] >> (4*(i%2))) & 15) for i in range(8)]


def grouped_dot(values, act, scales):
    # Keep each 32-value integer sum and scale multiplication separate.
    out = []
    for ib, m in enumerate(multipliers(scales)):
        s = 0
        for k in range(8):
            p = ib*32+k*4
            s += sum(values[p+j]*act[p+j] for j in range(4))
        out.append(s*m)
    assert all(-(1 << 31) <= x < (1 << 31) for x in out)
    return out


def check(raw, grid, act):
    merged, expanded = convert(raw, grid)
    expected = reference(raw, grid)
    a = decode_merged(merged, grid)
    b = list(struct.unpack('<256b', expanded[2:258]))
    assert expected == a == b
    assert merged[:2] == expanded[:2] == raw[:2]
    assert merged[-4:] == expanded[-4:] == raw[-4:]
    # Exact integer coefficients establish equal mathematical weights,
    # including d bit preservation, without hiding NaN/Inf behind comparisons.
    scales = multipliers(raw[-4:])
    coefficients = [expected[p]*scales[p//32] for p in range(256)]
    assert coefficients == [a[p]*scales[p//32] for p in range(256)]
    assert coefficients == [b[p]*scales[p//32] for p in range(256)]
    original_dot = [sum(expected[ib*32+j]*act[ib*32+j] for j in range(32))*scales[ib] for ib in range(8)]
    assert original_dot == grouped_dot(a, act, merged[-4:]) == grouped_dot(b, act, expanded[-4:])


def run(grid):
    rng = random.Random(20261128)
    act = [-128, 127, -1, 0, 1, 126, -127, 64]*32
    # Full-block conversion: every index and every four-dimensional sign mask,
    # duplicated into both halves of each sign byte, covers both qh values.
    for idx in range(512):
        for mask in range(16):
            raw = b'\x00\x3c' + bytes([idx & 255])*64 + bytes([255 if idx & 256 else 0])*8 + bytes([mask | (mask << 4)])*32 + b'\x10\x32\x54\x76'
            check(raw, grid, act)
    # All local scale values in every group and all FP16 d bit patterns.
    for bits in range(65536):
        raw = struct.pack('<H', bits) + bytes([255])*64 + bytes([255])*8 + bytes([0xa5])*32 + bytes([bits & 255])*4
        # Byte preservation covers finite, subnormal, signed zero, infinities, NaNs.
        merged, expanded = convert(raw, grid)
        assert merged[:2] == expanded[:2] == raw[:2]
    for scale in range(256):
        raw = bytes(106)+bytes([scale])*4
        check(raw, grid, act)
    for case in range(1000):
        raw = bytes(rng.randrange(256) for _ in range(110))
        check(raw, grid, [rng.randrange(-128,128) for _ in range(256)])
    for value in [0,255]:
        check(bytes([value])*110, grid, [127]*256)
        check(bytes([value])*110, grid, [-128]*256)
    for n in [0,109,111]:
        try:
            convert(bytes(n), grid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid length accepted')
    return {'status':'PASS', 'codebook_entries':512, 'magnitudes':sorted(set(v for row in grid for v in row)), 'index_sign_cases':8192, 'compared_dimensions_in_exhaustive_cases':8192*256, 'd_bit_patterns':65536, 'scale_byte_cases':256, 'random_blocks':1000, 'boundary_cases':4, 'block_bytes':[110,166,262], 'seed':20261128, 'float_gpu_parity_tested':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codebook', required=True)
    parser.add_argument('--input', help='raw concatenated IQ3_S blocks; never a GGUF file')
    parser.add_argument('--output', help='new output file; exclusive creation')
    parser.add_argument('--format', choices=['merged166','signed262'], default='signed262')
    args = parser.parse_args()
    grid = codebook(args.codebook)
    if args.input:
        if not args.output:
            parser.error('--input requires --output')
        raw = Path(args.input).read_bytes()
        if len(raw) % 110:
            raise ValueError('input length must be a multiple of 110')
        which = 0 if args.format == 'merged166' else 1
        output = b''.join(convert(raw[i:i+110], grid)[which] for i in range(0,len(raw),110))
        with open(args.output, 'xb') as f:
            f.write(output)
        print(json.dumps({'format':args.format, 'blocks':len(raw)//110, 'input_sha256':hashlib.sha256(raw).hexdigest(), 'output_sha256':hashlib.sha256(output).hexdigest()}))
    else:
        result = run(grid)
        result['codebook_source_sha256'] = hashlib.sha256(Path(args.codebook).read_bytes()).hexdigest()
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
