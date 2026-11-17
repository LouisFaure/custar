"""A chain file from chr19 to a shifted chr19new (blocks with gaps on both sides), for --runMode liftOver tests.

Usage: python tests/make_chain.py OUT.chain
"""

import random
import sys


def main(out, seed=4):
    random.seed(seed)
    length = 61420004
    s1 = s2 = 3000000
    lines = [f"chain 1000 chr19 {length} + {s1} {length} chr19new {length + 5000} + {s2} {length + 5000} 1"]
    pos1 = s1
    blocks = []
    while pos1 < 60000000:
        size = random.randint(20000, 3000000)
        d1, d2 = random.randint(0, 3000), random.randint(0, 3000)
        blocks.append((size, d1, d2))
        pos1 += size + d1
    lines += [f"{b[0]}\t{b[1]}\t{b[2]}" for b in blocks[:-1]]
    lines.append(str(blocks[-1][0]))
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main(sys.argv[1])
