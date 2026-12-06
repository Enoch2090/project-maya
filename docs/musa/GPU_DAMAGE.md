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

## What caused it

Two things, both mine, both repeated far too often.

### 1. `pkill -9` on a process that had a live MUSA context

Every experiment in the 2026-12-05/06 session ended with `pkill -9 -f "maya --serve"`. That session ran
**more than 200 engine starts**. `SIGKILL` gives the driver no chance to tear the context down, and the
engine's own teardown path (which does `cudaStreamSynchronize` on two streams and frees the expert pool)
never ran. A `kill -9` on a process holding 45 GB of expert pool across four cards is not a clean exit;
it is leaving the driver to notice on its own.

**Do instead**: stop the engine the way it wants to be stopped. `--serve` exits on the line `QUIT`, and
anything else gets a `SIGTERM` first:

    kill -TERM <pid>        # let it run its teardown
    sleep 20                # the pool takes seconds to free
    mthreads-gmi            # confirm every card reads 0 MiB before the next run
    # only if it is still alive after that: kill -9, and then STOP using the cards for a while

### 2. Starting the next run without confirming the cards were clean

The loop was: crash or interrupt, `pkill -9`, `sleep 5..25`, start again. 5-25 s is not enough for a
45 GB expert pool across four cards to come back, and several runs began with the previous one's memory
still resident. That is how the earlier `pack: out of memory` at startup happened, and it is also the
condition that leaves an orphaned context.

**Do instead**: after any abnormal end, poll until all four cards read `0MiB(49152MiB)` and no
`maya`/`probe` process exists (30 s is a normal wait, 60 s is not unusual), and only then start again.
If a card never returns to 0 MiB, stop and report it - do not "try one more arm" on top of it.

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

**The card was broken by roughly 200 `kill -9`s of processes holding a large multi-GPU context, with
5-25 s between them, without once confirming the cards had drained.** The engine's own restart path was
used instead of its shutdown path. That is a procedural fault, not a code fault, and it cost the fourth
card on this machine - and it would have cost the fourth card on any machine.
