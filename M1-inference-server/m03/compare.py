# compare.py - Stage 1 gate: compare the uncached and cached runs of one length
# usage: python compare.py 512      (needs results/uncached_512.json and results/cached_512.json)
import json
import os
import statistics
import sys

from common import RESULTS

n = sys.argv[1]
u = json.load(open(os.path.join(RESULTS, f"uncached_{n}.json")))
c = json.load(open(os.path.join(RESULTS, f"cached_{n}.json")))
ut, ct = u["times"], c["times"]

# 1. Totals
u_total, c_total = sum(ut), sum(ct)
print(f"totals        uncached {u_total:.2f} s   cached {c_total:.2f} s   ratio {u_total / c_total:.2f}x")

# 2. Same text? Find the first generated token where they differ
same = u["ids"] == c["ids"]
if same:
    same_txt = "yes"
else:
    k = next((i for i, (a, b) in enumerate(zip(u["ids"], c["ids"])) if a != b),
             min(len(u["ids"]), len(c["ids"])))
    same_txt = f"no, diverged at generated token {k + 1} of {max(len(u['ids']), len(c['ids']))}"
print("same text    ", same_txt)

# 3. Step shape: early steps vs late steps (median of a window, step 1 excluded)
w = max(1, min(16, (len(ut) - 1) // 4))


def early(t):
    return statistics.median(t[1:1 + w])


def late(t):
    return statistics.median(t[-w:])


u_grow = late(ut) / early(ut)
c_grow = late(ct) / early(ct)
print(f"uncached      early {early(ut) * 1e3:.1f} ms -> late {late(ut) * 1e3:.1f} ms   grows {u_grow:.2f}x")
print(f"cached        prefill {ct[0] * 1e3:.1f} ms, then early {early(ct) * 1e3:.1f} ms -> late {late(ct) * 1e3:.1f} ms   ({c_grow:.2f}x)")

# 4. Side-by-side step table so you can see the triangle vs the flat line
print("\n step   uncached ms   cached ms")
marks = sorted(set([1, 2] + [len(ut) * q // 8 for q in range(1, 9)]))
for i in marks:
    if 1 <= i <= min(len(ut), len(ct)):
        print(f"{i:5d}   {ut[i - 1] * 1e3:11.1f}   {ct[i - 1] * 1e3:9.1f}")

# 5. Lines for memory.md
lines = [
    f"uncached {n}:   {u_total:.2f} s   cached {n}: {c_total:.2f} s   ({u_total / c_total:.1f}x, L4)   same text: {same_txt}",
    f"steps {n}:      uncached grow {u_grow:.1f}x (early {early(ut) * 1e3:.0f} ms -> late {late(ut) * 1e3:.0f} ms)"
    f" | cached flat after the prefill step ({c_grow:.2f}x)",
]
out = os.path.join(RESULTS, f"stage1_{n}.txt")
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nfor memory.md (saved to %s):" % out)
print("\n".join(lines))
