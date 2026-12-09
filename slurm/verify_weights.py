"""Check downloaded weights against the Hub's own record for the pinned revision: every file present, byte size equal,
and (with --sha) the LFS sha256 equal. Login node (needs huggingface.co). `du` on Zaratan scratch can under-report
freshly written files, so this compares apparent sizes and contents, not disk blocks.

  python slurm/verify_weights.py REPO REVISION LOCAL_DIR [--sha] [--exclude PREFIX]
"""
import argparse
import hashlib
import os
import sys
import time

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("revision"); ap.add_argument("local")
    ap.add_argument("--sha", action="store_true", help="also hash every LFS file (minutes per 10 GB)")
    ap.add_argument("--exclude", default=None, help="skip repo paths starting with this (as download.sh did)")
    a = ap.parse_args()
    info = HfApi().model_info(a.repo, revision=a.revision, files_metadata=True)
    files = [s for s in info.siblings if not (a.exclude and s.rfilename.startswith(a.exclude))]
    total = sum(s.size or 0 for s in files)
    print(f"== {a.repo} @ {a.revision}: {len(files)} files, {total / 1e9:.2f} GB expected", flush=True)
    bad, done, t0 = 0, 0, time.time()
    for i, s in enumerate(files, 1):
        p = os.path.join(a.local, s.rfilename)
        if not os.path.exists(p):
            print(f"   MISSING {s.rfilename}", flush=True); bad += 1; continue
        got = os.path.getsize(p)
        if s.size is not None and got != s.size:
            print(f"   SIZE {s.rfilename}: {got} != {s.size}", flush=True); bad += 1; continue
        if a.sha and s.lfs is not None:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            if h.hexdigest() != s.lfs.sha256:
                print(f"   SHA256 {s.rfilename}: mismatch", flush=True); bad += 1; continue
        done += s.size or 0
        el = time.time() - t0
        eta = el * (total - done) / done if done else 0
        print(f"   {i}/{len(files)} ok ({100 * done / total:.0f}% of bytes) | {el:.0f}s elapsed | ETA {eta:.0f}s | {s.rfilename}",
              flush=True)
    print(f"== {'ALL OK' if bad == 0 else f'{bad} PROBLEM(S)'}: {len(files) - bad}/{len(files)} files match", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
