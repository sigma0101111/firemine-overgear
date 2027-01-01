"""KL(ref || test) per position and top-1 agreement between two sets of --dump-ref files (same prompts, same V).

    STRATA_PYTHON kl_compare.py REF_PREFIX TEST_PREFIX N_PROMPTS      (files REF_PREFIX.0 .. .N-1; needs numpy)

Reports, over all positions and for the LAST position of each prompt (= the distribution of the first generated token):
mean/median/max KL (nats), top-1 agreement, and the positions above KL 0.002. A dump file is: int32 n_tokens, int32 V, then n int32
token ids, then n x V float32 logits (what strata-inkling --dump-ref writes). Reads files only; no GPU."""
import argparse
import struct

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("ref_prefix", help="the reference dump's --dump-ref prefix (files REF_PREFIX.0 .. REF_PREFIX.N-1)")
ap.add_argument("test_prefix", help="the dump under test, same prompts and the same vocabulary")
ap.add_argument("n_prompts", type=int, help="how many prompts (files) each set has")
args = ap.parse_args()

import numpy as np  # noqa: E402  (after the arguments, so --help works without numpy)

def load(path):
    with open(path, "rb") as f:
        n, v = struct.unpack("<ii", f.read(8))
        ids = np.frombuffer(f.read(4 * n), dtype=np.int32)
        lg = np.frombuffer(f.read(4 * n * v), dtype=np.float32).reshape(n, v)
    return ids, lg


def logsm(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


ref_p, test_p, n = args.ref_prefix, args.test_prefix, args.n_prompts
kl_all, kl_last, top_all, top_last, rows = [], [], [], [], []
worst = []
for i in range(n):
    ids_a, a = load("%s.%d" % (ref_p, i))
    ids_b, b = load("%s.%d" % (test_p, i))
    assert (ids_a == ids_b).all()
    la, lb = logsm(a), logsm(b)
    kl = (np.exp(la) * (la - lb)).sum(axis=1)
    t1 = a.argmax(axis=1) == b.argmax(axis=1)
    kl_all.extend(kl.tolist()); top_all.extend(t1.tolist())
    kl_last.append(float(kl[-1])); top_last.append(bool(t1[-1]))
    worst.append((float(kl.max()), i, int(kl.argmax())))
    rows.append("prompt %2d: %3d positions, mean KL %.6f, max KL %.6f at pos %d, last-position KL %.6f, top-1 %d/%d, last top-1 %s"
                % (i, len(kl), kl.mean(), kl.max(), kl.argmax(), kl[-1], int(t1.sum()), len(t1), "same" if t1[-1] else "DIFFERENT"))
kl_all = np.array(kl_all); kl_last = np.array(kl_last)
print("\n".join(rows))
print("ALL POSITIONS (%d): mean KL %.6f, median %.6f, p99 %.6f, max %.6f; top-1 agreement %.2f%% (%d of %d); positions above 0.002: %d"
      % (len(kl_all), kl_all.mean(), np.median(kl_all), np.percentile(kl_all, 99), kl_all.max(), 100.0 * np.mean(top_all), sum(top_all), len(top_all), int((kl_all > 0.002).sum())))
print("FIRST-TOKEN (last position of each of %d prompts): mean KL %.6f, median %.6f, max %.6f; top-1 agreement %.2f%% (%d of %d)"
      % (n, kl_last.mean(), np.median(kl_last), kl_last.max(), 100.0 * np.mean(top_last), sum(top_last), n))
