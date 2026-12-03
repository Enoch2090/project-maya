# Development experiments

Working notes from the Maya-L quantisation work: each file is one probe or one A/B, written as it
was done and kept because later decisions rest on it. They are in Chinese; the rest of `docs/` is
in English. Back to the [documentation index](../README.md).

| file | what it measured |
|---|---|
| [iq3-lossless-validation.md](iq3-lossless-validation.md) | that IQ3_S expands to a 262-byte block with no loss (CPU check) |
| [iq3-layout-gpu.md](iq3-layout-gpu.md) | three lossless IQ3_S layouts compared on the GPU |
| [iq3-gpu-expand-cost.md](iq3-gpu-expand-cost.md) | what expanding an IQ3_S block on the GPU costs, and how many reuses pay for it |
| [lossless-repack-cache-plan.md](lossless-repack-cache-plan.md) | the plan for repacking and selectively expanding the expert cache |
| [expert-cache-replay-plan.md](expert-cache-replay-plan.md) | recording expert access and replaying it on the CPU |
| [expert-cache-real-trace.md](expert-cache-real-trace.md) | the same trace from real traffic before the replay |
| [dense-moe-controlled.md](dense-moe-controlled.md) | a same-shape dense vs MoE gate/up comparison |
| [q6-dense-dispatch.md](q6-dense-dispatch.md) | Q6's experts through the dense device path |
| [q6-full.md](q6-full.md) / [q6-full-ab.md](q6-full-ab.md) | Q6 (275 GB, UD-Q6_K_XL) on four cards: the A/B and the real numbers |
| [`sampled-load.md`](sampled-load.md) | sampled decode by answer length: the 32K-prompt arms at T=0.7 / T=1.0, the widest-sampler arm, and why a fixed seed only reproduces when expert residency matches |

The programmes these notes ran live in [`tools/experiments/`](../../tools/experiments/).
