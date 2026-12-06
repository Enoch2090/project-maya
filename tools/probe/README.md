# `card_ctx_test.mu`: can this card hold a MUSA context at all?

Nine lines: `cudaSetDevice(0)`, `cudaMalloc(4096)`, one 32-thread kernel, `cudaDeviceSynchronize`,
`cudaMemcpy`, `printf`. It exists because the engine cannot answer that question - a full start takes a
minute and 45 GB of loading, and it fails for a dozen unrelated reasons.

    /usr/local/musa/bin/mcc -x musa --cuda-gpu-arch=mp_22 -O2 \
        -I$REPO/include/strata/musa_compat -I/usr/local/musa/include \
        card_ctx_test.mu -o /tmp/t3

    for i in 0 1 2 3; do
        MUSA_VISIBLE_DEVICES=$i timeout 90 /tmp/t3; echo "  card $i rc=$?"
    done

`rc=0` and `OK 0.0 62.0` means the card is fine. **`rc=124` (timeout) with no output means the card
cannot create a context** - see `docs/musa/GPU_DAMAGE.md`. That is not a code problem and running more
arms will not fix it.
