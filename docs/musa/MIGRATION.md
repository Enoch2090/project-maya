# Moving this work to another machine

Written 2026-12-06 for a migration. The data disk is at **150 GB used of 900 GB** after the cleanup
below; it was 578 GB.

## First thing on the new machine: prove the cards can run a kernel

**Do not start the engine first.** Three of the six cards on `p5m4fn65fq` accept `cudaSetDevice` and
`cudaMalloc` and then hang on the first kernel launch, while looking perfect to `mthreads-gmi`. A minute
of engine loading cannot tell you that; nine lines can:

    /usr/local/musa/bin/mcc -x musa --cuda-gpu-arch=mp_22 -O2 \
        -I<repo>/include/strata/musa_compat -I/usr/local/musa/include \
        <repo>/tools/probe/card_ctx_test.mu -o /tmp/cardtest

    for i in 0 1 2 3 4 5; do          # or however many the machine has
        /tmp/cardtest $i; echo "  card $i rc=$?"
    done

`rc=0` and `OK (h[0]=0 h[31]=62)` on every card, or fix the machine before doing anything else.
`rc=124` with `kernel launched` as the last line means that card cannot execute and no arm will change
it.

## What to copy

| path | size | why |
|---|---:|---|
| `models/Maya-L/` | 147 GB | the model under test: four IQ3_S GGUF shards plus `pack/` (908 MB, the tokeniser and metadata) |
| `models/dflash/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf` | 0.7 GB | optional drafter, only if the DFlash arms are revisited |
| `project-maya/` | 2.0 GB | the engine, its git history, `build-musa/maya`, and every document |

**`project-maya/.git` matters**: the delivery is submodule-free and self-contained, and the campaign's
findings are in `docs/musa/` inside it, not on the data disk.

## What was deleted, and why it is safe

| deleted | size | why |
|---|---:|---|
| `q6-dl/` | **335 GB** | a `Q6_K_XL` download (six 45 GB shards plus a 67 GB aria2 log), last touched 2026-11-30, no downloader running. The Q6 experiments are finished and reported. |
| `models/Maya-S-v2-IQ2_XXS/` | **93 GB** | Maya-S, a different model. The work is on Maya-L. |
| `RALPH_STATE.bak_*` (35 files) | 18 MB | rolling snapshots of a 900 KB log; the log itself is kept |
| `llama.cpp/` | 211 MB | a checkout kept for a comparison that is over |
| `q6-run/{pack,maya-frozen-q6}`, `q6-full-team/`, `q6-ab/`, `musa-probe/` | 1.1 GB | that same Q6 experiment's artefacts |

`q6-run/logs/` and the small `.md` files under `q6-ab/` were **kept** - they are the record of those
experiments, and they are kilobytes.

## Rebuilding

    cd project-maya
    cmake --build build-musa -j32          # or: ninja -C build-musa -j32 maya

`build-musa/` is copied, so this is a no-op unless headers changed. `tools/run_mayal_final.sh` resolves
the repo root from its own path and finds `build-musa/maya`; `MAYA_L_PACK` overrides the pack directory.

## Running the delivered configuration

    tools/run_mayal_final.sh < prompt.txt

The prompt must be **chat-formatted** - `[gMASK]<sop><|system|>...<|user|>...<|assistant|>`. A bare run of
token ids makes the model degenerate into repeating, and every decode number measured that way is an
artefact. `tools/strata_tokenizer.py` encodes text to ids; `pack/tokenizer/chat_template.jinja` is the
format. A normal answer reads 79-90% draft acceptance and 17.8-19.4 tok/s; **acceptance above 95% means
the output is repeating.**

## The delivered numbers, for reference on the new machine

| | value |
|---|---|
| prefill, 32K natural-text prompt | **898 tok/s** |
| prefill, 24K chat context | **805-813 tok/s** |
| decode, real chat answer | **18.2-19.4 tok/s** (length dependent) |
| draft acceptance | 82-87% |

and the configuration they were measured on is the export list inside `tools/run_mayal_final.sh`,
including `MAYA_GLM_SPEC_HEAD=3` and `--layer-split 12,23,34`.
