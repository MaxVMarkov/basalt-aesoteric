#!/usr/bin/env python3
"""Offline KLD between two runs or packs over full-vocabulary score rows.

The engine's score=N request (score_top=0, --ppl-out FILE) writes one row per teacher-forced
position: int64 pos, int32 target, float32 log-prob[vocab] (basalt/program/ppl_gate.hpp).  This
tool produces such rows for a corpus of token-id chunks (`score`) and compares two row files
(`compare`) by KL(ref || test), top-1 agreement and PPL, without a llama.cpp KL base.

Usage:
  python3 tools/offline_kld.py score ENGINE --model PACK --chunks CHUNKS.json --out ROWS
      [--first N] [--log FILE] [-- engine args]
  python3 tools/offline_kld.py compare REF.rows TEST.rows --vocab V [--start N] [--count N]

CHUNKS.json is a JSON list of token-id lists.  Each chunk is scored like a wikitext KLD chunk:
its first --first ids (default 256) are the prompt and every later id is teacher-forced through
the decode path; rows cover positions first .. len-2.  The engine needs a context that holds a
chunk and whatever weights fit it (--max-context, --expert-cache, ... after --).  Two runs are
comparable only with the same tokenizer and vocabulary; pin the expert tier with
--diag-tier-frozen when the comparison must repeat bit for bit (docs/precision/offline-kld.md).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def read_ids(line: str) -> list[int]:
    return [int(t) for t in line.replace(",", " ").split()]


def cmd_score(a) -> int:
    chunks = json.loads(Path(a.chunks).read_text())
    if not isinstance(chunks, list) or not chunks or not all(isinstance(c, list) and c for c in chunks):
        print("chunks: expected a non-empty JSON list of token-id lists", file=sys.stderr)
        return 2
    first = a.first
    for k, c in enumerate(chunks):
        if len(c) < first + 2:
            print(f"chunk {k}: {len(c)} tokens, needs at least {first + 2} (first + 2)", file=sys.stderr)
            return 2
    out = Path(a.out)
    if out.exists():
        out.unlink()
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    proc = subprocess.Popen([a.engine, "--serve", "--model", a.model, "--ppl-out", str(out), *a.extra],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            print("engine did not report READY", file=sys.stderr)
            return 1
        expect = 0
        for k, c in enumerate(chunks):
            proc.stdin.write(f"GEN 1 temperature=0 score={first} score_top=0 {','.join(map(str, c))}\n")
            proc.stdin.flush()
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("T "):
                    continue
                if line.startswith("ERR"):
                    print(f"chunk {k}: {line}", file=sys.stderr)
                    return 1
                if line.startswith("DONE"):
                    f = line.split()
                    got, want = int(f[1]), len(c) - 1 - first
                    if got != want:
                        print(f"chunk {k}: {got} rows written, expected {want}", file=sys.stderr)
                        return 1
                    expect += want
                    break
            else:
                print(f"chunk {k}: engine closed stdout", file=sys.stderr)
                return 1
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        proc.kill()
        proc.wait()
        print("engine did not quit cleanly", file=sys.stderr)
        return 1
    finally:
        if log is not subprocess.DEVNULL:
            log.close()
    size = out.stat().st_size if out.exists() else 0
    if size == 0 or size % expect:
        print(f"rows file is {size} bytes, expected {expect} full rows", file=sys.stderr)
        return 1
    per = size // expect
    if (per - 12) % 4:
        print(f"row is {per} bytes, not 12 + 4 * vocab", file=sys.stderr)
        return 1
    print(f"wrote {expect} rows of {per} bytes, vocab {(per - 12) // 4}, chunks {len(chunks)}")
    return 0


def cmd_compare(a) -> int:
    V = a.vocab
    row = 12 + 4 * V
    dt = np.dtype([("pos", "<i8"), ("tgt", "<i4"), ("lp", "<f4", (V,))])
    if dt.itemsize != row:
        print("unsupported row layout", file=sys.stderr)
        return 2
    ref_p, test_p = Path(a.ref), Path(a.test)
    for p in (ref_p, test_p):
        if not p.is_file() or p.stat().st_size % row:
            print(f"{p}: not a score-rows file of vocab {V}", file=sys.stderr)
            return 2
    ref = np.memmap(ref_p, dtype=dt, mode="r")
    test = np.memmap(test_p, dtype=dt, mode="r")
    if len(ref) != len(test):
        print(f"row counts differ: {len(ref)} and {len(test)}", file=sys.stderr)
        return 2
    start = a.start
    count = len(ref) - start if a.count <= 0 else min(a.count, len(ref) - start)
    if start < 0 or count <= 0:
        print(f"empty selection: start {start}, count {count}", file=sys.stderr)
        return 2
    idx = np.arange(start, start + count)
    kld_rt, kld_tr = [], []
    same_top = acc_r = acc_t = 0
    nll_r = nll_t = 0.0
    B = 16
    for s in range(0, count, B):
        i = idx[s:s + B]
        if not np.array_equal(ref["pos"][i], test["pos"][i]):
            print("positions differ between the row files", file=sys.stderr)
            return 2
        lr = np.asarray(ref["lp"][i], dtype=np.float64)
        lt = np.asarray(test["lp"][i], dtype=np.float64)
        tgt = np.asarray(ref["tgt"][i])
        ar = np.arange(len(i))
        pr, pt = np.exp(lr), np.exp(lt)
        kld_rt.append(np.where(lr > -16.0, pr * (lr - lt), 0.0).sum(axis=1))
        kld_tr.append(np.where(lt > -16.0, pt * (lt - lr), 0.0).sum(axis=1))
        ar_r, ar_t = lr.argmax(axis=1), lt.argmax(axis=1)
        same_top += int(np.sum(ar_r == ar_t))
        acc_r += int(np.sum(ar_r == tgt))
        acc_t += int(np.sum(ar_t == tgt))
        nll_r += float(np.sum(-lr[ar, tgt]))
        nll_t += float(np.sum(-lt[ar, tgt]))
    a_rt = np.concatenate(kld_rt)
    a_tr = np.concatenate(kld_tr)
    print(" ".join([
        f"rows={count}",
        f"kld_ref_test_mean={a_rt.mean():.6f}", f"kld_ref_test_median={np.median(a_rt):.6f}",
        f"kld_ref_test_p99={np.percentile(a_rt, 99):.6f}", f"kld_ref_test_max={a_rt.max():.6f}",
        f"kld_test_ref_mean={a_tr.mean():.6f}",
        f"top1_same_pct={100.0 * same_top / count:.4f}",
        f"ppl_ref={np.exp(nll_r / count):.6f}", f"ppl_test={np.exp(nll_t / count):.6f}",
        f"nll_delta={((nll_t - nll_r) / count):.6f}",
        f"target_acc_ref_pct={100.0 * acc_r / count:.4f}", f"target_acc_test_pct={100.0 * acc_t / count:.4f}",
    ]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score token-id chunks into a full-vocabulary rows file")
    s.add_argument("engine", help="basalt engine binary")
    s.add_argument("--model", required=True, help=".basalt pack")
    s.add_argument("--chunks", required=True, help="JSON list of token-id lists")
    s.add_argument("--out", required=True, help="rows file to write")
    s.add_argument("--first", type=int, default=256, help="prompt ids before the scored rows (default 256)")
    s.add_argument("--log", default="", help="engine stderr log file")
    c = sub.add_parser("compare", help="compare two rows files")
    c.add_argument("ref", help="reference rows file")
    c.add_argument("test", help="test rows file")
    c.add_argument("--vocab", type=int, required=True, help="vocabulary size the rows were written with")
    c.add_argument("--start", type=int, default=0, help="first row index (default 0)")
    c.add_argument("--count", type=int, default=0, help="rows to compare (default all)")
    a, extra = ap.parse_known_args()
    a.extra = [x for x in extra if x != "--"]
    if a.cmd == "score":
        return cmd_score(a)
    if a.extra:
        print("compare takes no engine arguments", file=sys.stderr)
        return 2
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
