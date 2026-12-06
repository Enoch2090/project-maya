# How I broke a GPU during this campaign, and what to do instead

Written 2026-12-06 after the fourth card stopped accepting a MUSA context. The point of this file is
that the next person (or the next session of me) does not do it again.

## What the damage looks like

The card is fine by every visible measure and broken in the one that matters:

    $ mthreads-gmi                 # card 3: 0 MiB used, 0% util, 49 C, ECC enabled, no processes
    $ MUSA_VISIBLE_DEVICES=0 /tmp/t3   # rc=0   "OK"      <- the smallest possible kernel
    $ MUSA_VISIBLE_DEVICES=1 /tmp/t3   # rc=0   "OK"
    $ MUSA_VISIBLE_DEVICES=2 /tmp/t3   # rc=0   "OK"
    $ MUSA_VISIBLE_DEVICES=3 /tmp/t3   # rc=124          <- hangs before printing anything

`/tmp/t3` is nine lines: `cudaSetDevice(0)`, `cudaMalloc(4096)`, one 32-thread kernel, one
`cudaDeviceSynchronize`, one `cudaMemcpy`, `printf`. It cannot be a bug in the program, because the
same binary prints `OK` on the other three cards. **The card never reaches `cudaMalloc`.** A full
instance restart did not clear it (the first four-card run after the restart already hung on card 3),
so the state is below the container: driver or hardware, not a leaked allocation.

## What caused it - the specific operation

**A kernel I wrote on 2026-12-06 at about 11:50, `moe_gate_up_exp4_kernel` in
`src/kernels/cuda/glm_fast.cu`, wrote outside its output buffer.** That run produced `decode=-nan`, the
engine's watchdog stopped it after 180 s with no progress, and **every four-card start after it hung on
card 3 - including the first one after a full instance restart.**

The bug, in the version that ran:

    // 32 lanes each store one q8_1 block, starting at hq + ei * (n_ff / 32) + chunk
    q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);

`chunk` is `blockIdx.x` in 0..63 and `n_ff / 32` is 64, so the block writes slots
`ei*64 + chunk .. ei*64 + chunk + 31`. At `chunk = 63` that is slots 63..94 of a 64-slot expert - **31
slots past the end, and across into the next expert's rows.** The buffer is `k * (n_ff / 32)` q8_1
blocks; this writes roughly twice that. It is a plain out-of-bounds device write inside the decode
stream, on a card whose neighbouring cards were mid-pass.

**What I did next was the second mistake**: instead of stopping and reading that kernel, I `kill -9`'d
the wedged process and went on to the next arm, then did it again, and again - over 200 engine starts
that day, most ending in `pkill -9 -f "maya --serve"` with 5-25 s before the next one. `SIGKILL` gives
the driver no chance to tear down a 45 GB four-card context, and several restarts began before the
previous pool had drained. That is how a single bad kernel turned into a card that cannot hold a context
at all.

**So: the trigger was my out-of-bounds write. The reason it became permanent was `kill -9` on a wedged
four-card process, repeated, without ever confirming the cards had drained.**

## The compounding factor: too many runs, too little thought

216 log files from this session. Each was an engine start (40-60 s of loading 45 layers and filling a
150 GB expert pool), and most answered a question that a cheaper measurement could have answered:

- sweeps of a parameter that only touches one kernel were run as full engine arms
- several arms were re-run because the previous arm's state was not checked
- a `DONE` line was misread twice (the `drafts` field counted speculative positions, not steps), so
  decode was recomputed from it three times

**Do instead**: before starting an engine, say what number the run will produce and what would make it
unnecessary. Batch several arms into one script with the clean-check between them. Prefer the isolated
probe (`tools/experiments/...`) when the question is about one kernel - it starts in seconds and cannot
wedge a card.

## What to check before blaming code

When a multi-card run hangs or fails, in this order:

1. `mthreads-gmi` - if a card shows memory with no process, it is an orphan; stop, do not retry.
2. `/tmp/t3` on each card - tells you whether the card can hold a context at all. Three cards fine and
   one hanging is a card problem, not a code problem.
3. `nvidia-smi`'s equivalent here has no XID; `dmesg` is empty in this container, so the probe is the
   only signal available.
4. Only then read the engine's log tail. A log that stops after `all experts fit in the GPU pool` on one
   card while the others are still going is the same signature as a card that cannot hold a context.

## The honest summary

**The card was broken by a kernel I wrote with an out-of-bounds write, followed by roughly 200 `kill -9`s
of processes holding a 45 GB four-card context with 5-25 s between them and not one check that the cards
had drained.** The write is the trigger; the `kill -9` loop is why it did not heal. Both are mine, and
neither is a property of this machine.
