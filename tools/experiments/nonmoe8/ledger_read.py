#!/usr/bin/env python3
"""Read the MAYA_GLM_R63_STAGE per-card table out of an engine log: the two columns the overlap diagnosis needs
(ms/token of the ledger's own intervals, MB/token of weight rows), the stage percentages, and the token stream md5.
Usage: python3 tools/experiments/nonmoe8/ledger_read.py /tmp/nonmoe8/p1_ledger32k.log [decode_ms]"""
import re, sys, hashlib

path = sys.argv[1]
tok_ms = float(sys.argv[2]) if len(sys.argv) > 2 else None
txt = open(path, errors='replace').read()
lines = txt.splitlines()

# the ledger's one-line-per-card summary
pat = re.compile(r"glm fast gemv ledger CUDA(\d+) \((\d+) tokens, ([\d.]+) MB/token of weight rows, "
                 r"([\d.]+) ms/token of the ledger's own intervals, ([\d.]+) GB/s of it\)")
rows = [(int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
        for m in map(pat.search, lines) if m]
print("%-6s %8s %12s %12s %9s" % ("card", "tokens", "MB/token", "ms/token", "GB/s"))
tot_ms = 0.0
for d, n, mb, ms, gbs in sorted(rows):
    print("CUDA%-2d %8d %12.1f %12.2f %9.1f" % (d, n, mb, ms, gbs))
    tot_ms += ms
if rows:
    print("sum over %d cards: %.2f ms/token of ledger intervals" % (len(rows), tot_ms))
    if tok_ms:
        print("round (token) = %.2f ms -> cards busy %.0f%% of the wall clock" % (tok_ms, 100.0 * tot_ms / tok_ms))
        print("  if the two groups overlapped, a card would hold about half of its group's time;"
              " sum/cards = %.2f ms is the per-card average" % (tot_ms / len(rows)))

# DONE / stats
for ln in lines:
    if ln.startswith("DONE ") or ln.startswith("glm stat: decode") or ln.startswith("glm spec: ") and "accepted" in ln:
        print(ln)
toks = [ln for ln in lines if ln.startswith("T ")]
if toks:
    print("token stream md5:", hashlib.md5("\n".join(toks).encode()).hexdigest(), "(%d T lines)" % len(toks))
