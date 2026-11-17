"""Extra sequences for --genomeFastaFiles at the mapping step: copies of busy chr19 regions (the reads there become
multimappers between chr19 and the added sequences), a reverse-complemented copy, random sequences, lowercase,
N runs and IUPAC letters.

Usage: python tests/make_extra_fa.py chr19.fa OUT1.fa OUT2.fa
"""

import random
import sys


def main(fa, out1, out2, seed=7):
    random.seed(seed)
    with open(fa) as fh:
        seq = "".join(x.strip() for x in fh if not x.startswith(">"))
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")

    def wrap(s, w=60):
        return "\n".join(s[i : i + w] for i in range(0, len(s), w)) + "\n"

    a = seq[6095000:6125000]
    a = a[:9000] + a[9000:9200].lower() + "N" * 50 + a[9250:]
    b = seq[6108000:6118000].translate(comp)[::-1]
    r = "".join(random.choice("ACGT") for _ in range(3000))
    with open(out1, "w") as f:
        f.write(">extra1 copy of chr19:6095001-6125000\n" + wrap(a))
        f.write(">extra2\n" + wrap(b))
        f.write(">extra3 random\n" + wrap(r))
    s = "".join(random.choice("ACGTRYN") for _ in range(2000))
    with open(out2, "w") as f:
        f.write(">spike1\n" + wrap(s))


if __name__ == "__main__":
    main(*sys.argv[1:4])
