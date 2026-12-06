# The 136-byte 4-bit IQ3_S expansion: verified, and why it is not in the engine

`MAYA_GLM_IQ3_EXPAND_FMT` and the 4-bit path were built and measured on 2026-12-06. The format and the
dot are **bit-identical to the packed 110-byte path**, and the format is **2.7x faster in isolation** -
but **it is not in the delivered engine**, because inside `moe_gate_up_kernel` it makes decoding 5x
slower. This directory keeps the receipts.

## What was verified

    verify_exp4.mu   the engine's expander + dot against the packed 110 B path on the FLOAT BITS
    dumpexp4.mu      the device expander against the probe's host formula, byte for byte
    dbgdot.mu        the 110 B and 136 B integer sums of one group, side by side

    $ ./verify_exp4 ../iq3_lossless/real110.bin ../iq3_lossless/grid.bin
    verify_exp4 rows=32768 bit_mismatch=0 worst_rel=0.000e+00 first=-1

32768 rows of `blk.3` gate/up (real weights, 4194304 groups): **every float identical.**
`dumpexp4` prints `host-vs-device byte_diff=0` for the blocks it dumps, so the expander's nibble layout
matches the probe's `convert()` exactly.

## The format

136 bytes a 256-value block: `d(2)` + pad(2) + `scales(4)` + 4 bits a value (128 B). IQ3_S's values are
+-{1,3,5,7,9,11,13,15} - exactly sixteen - so `u = (v + 15) / 2` in [0, 15] holds them with no loss and
no table. A row is 2176 B against the packed 1760 and the 262 B form's 4192, which is what makes it the
only expansion that fits four cards: **20.6 GB against 22.8 GB free**, where 262 B needs 120.5.

## What it measures

Standalone, `expand8.mu` (same card, same weights, one row a warp, 128 threads a block):

| format | 32768 rows | GB/s |
|---|---:|---:|
| 110 packed | 0.766 ms | **75.2** |
| **136 (4-bit)** | **0.348 ms** | **204.7** |

**2.7x.** The dot is four 32-bit loads, eight AND/shift and eight `dp4a` a 32-value group against the
packed form's ~190 instructions.

## Why it is not in the engine

| config | decode | `moe_gate_up` |
|---|---:|---:|
| packed, nothing expanded | **19.87** tok/s | 7.97 ms |
| 136 B, 180 experts a card | **7.73** | **39.92 ms** |
| 262 B, 101 experts a card | 6.19 | 49.53 ms |

Both expansions are 5-6x slower inside the engine and both are **exact**, so the format is not what
collapses - a run-time format test inside `moe_gate_up_kernel` is. With it, every weight load in the
kernel loses its address space (the same trap R6 recorded for the staged activation at 15%, and this
page records at 5x under "the code-generation trap"). The control that isolates it: expanding **zero**
experts leaves decode at 19.89, so the branch costs nothing until some expert takes it.

The fix that is left is a separate kernel for the expanded experts, launched beside the packed one and
carrying no format test (the packed kernel skips them by a zero `plan_ptr`). That was started and did
not converge in the session - the first attempt produced NaN, and the follow-ups could not get a
four-card run to finish loading. **It is a real piece of kernel work, not a switch**, and it needs the
separate-kernel shape before anything is claimed.

## Reproducing the probe numbers

    /usr/local/musa/bin/mcc -x musa --cuda-gpu-arch=mp_22 -O3 -I/usr/local/musa/include \
        expand8.mu -o /tmp/e8
    /tmp/e8 bench ../iq3_lossless/real110.bin ../iq3_lossless/grid.bin 6

`fmt=0` is the packed form, `fmt=2` the 136 B one.
