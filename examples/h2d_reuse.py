"""Regression probe for pinned H2D followed immediately by same-stream reads."""
import argparse

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def read_length(cu, result):
    i = tl.program_id(0)
    start = tl.load(cu)
    end = tl.load(cu + 1)
    tl.store(result + i, 7 + (end - start))


def upload(dst, n, retained, pinned):
    data = np.empty(dst.numel(), dtype=np.int32)
    data[0] = 0
    np.cumsum([n], out=data[1:2])
    data[2:] = n
    t = torch.from_numpy(data)
    stage = torch.empty(t.shape, dtype=t.dtype, pin_memory=pinned).copy_(t)
    if retained is not None:
        retained.append(stage)
    dst.copy_(stage, non_blocking=True)


def run(args, mode):
    retained = [] if mode == "keep" else None
    event = torch.cuda.Event() if mode == "event" and args.device == "cuda" else None
    width = args.blocks if mode == "wide" else 1
    count = 16384 if mode == "bulk" else args.size
    buffers = [torch.empty(count, dtype=torch.int32, device=args.device)
               for _ in range(args.steps if mode == "fresh" else 1)]
    results = torch.full((args.steps, width), -1, dtype=torch.int32, device=args.device)
    expected = np.where(np.arange(args.steps) % 2, 8, 14)
    for i, length in enumerate(expected):
        dst = buffers[i % len(buffers)]
        row = results[i]
        upload(dst, int(length - 7), retained, args.device == "cuda")
        if event is not None:
            event.record()
        if mode == "torch":
            torch.sub(dst[1:2], dst[:1], out=row)
            row.add_(7)
        else:
            read_length[(width,)](dst, row, num_warps=1)
    got = results.cpu().numpy()
    bad = np.flatnonzero((got != expected[:, None]).any(axis=1))
    for i in bad[:4]:
        print(mode, "step", i, "expected", expected[i], "got", np.unique(got[i]))
    print("DIFF" if bad.size else "PASS", mode, bad.size, "/", args.steps,
          "first", got[:8, 0].tolist())
    return bad.size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--size", type=int, default=257)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("modes", nargs="+", choices=[
        "drop", "keep", "torch", "wide", "fresh", "bulk", "event"])
    args = parser.parse_args()
    if min(args.size, args.steps) < 2 or args.blocks < 1:
        parser.error("need size and steps >= 2 and blocks >= 1")
    raise SystemExit(int(sum(run(args, mode) for mode in args.modes) > 0))
