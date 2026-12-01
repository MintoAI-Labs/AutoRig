"""Frozen-feature coefficient regression for single-control rig curves.
SPDX-License-Identifier: AGPL-3.0-only

Standalone mathematical self-test; real evaluation requires the local authorized
WholeBody V2 training environment. No checkpoint promotion or data export.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import torch

BASIS = 13
RIDGES = (0.003, 0.03, 0.3, 3.0)
ARM_WIDTH = 2 * BASIS
METRICS = ("rms", "moving", "static", "direction_cosine", "amplitude",
           "relation_rms", "shape_rms", "max", "zero_moving")


class ProbeError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ProbeError(message)


def helmert(n):
    """Orthonormal contrasts perpendicular to the constant nodal field."""
    q = torch.zeros(n, n-1, dtype=torch.float64)
    for j in range(n-1):
        z = math.sqrt((j+1)*(j+2))
        q[:j+1, j] = 1/z
        q[j+1, j] = -(j+1)/z
    return q


Q = helmert(BASIS+1)


def hats(t, lo, hi):
    require(math.isfinite(lo) and math.isfinite(hi) and hi > lo
            and lo <= 1e-6 and hi >= -1e-6, "Invalid control domain")
    t = torch.as_tensor(t, dtype=torch.float64, device="cpu").reshape(-1)
    require(bool(torch.isfinite(t).all()), "Invalid control values")
    u = (t-lo)/(hi-lo)*BASIS
    require(bool(((u >= -1e-5) & (u <= BASIS+1e-5)).all()),
            "Control outside declared domain")
    u = u.clamp(0, BASIS)
    i = u.floor().long().clamp_max(BASIS-1)
    f = u-i
    h = torch.zeros(len(t), BASIS+1, dtype=torch.float64)
    h.scatter_(1, i[:, None], (1-f)[:, None])
    h.scatter_(1, (i+1)[:, None], f[:, None])
    return h


def basis(t, lo, hi):
    # Same function space as a continuous 13-segment linear spline with
    # a prescribed zero at neutral. The contrasts remove its redundant DOF.
    return (hats(t, lo, hi)-hats([0.0], lo, hi)) @ Q


def coefficient_map(b):
    require(int(torch.linalg.matrix_rank(b, rtol=1e-10)) == BASIS,
            "Practice poses cannot identify all spline coefficients")
    return torch.linalg.pinv(b, rtol=1e-10)


def solve(h, r, ridge):
    h = (h+h.T)*0.5
    require(bool(torch.isfinite(h).all() and torch.isfinite(r).all()),
            "Nonfinite regression statistics")
    floor = max(float(h.diagonal().max())*1e-10, 1e-12)
    d = h.diagonal().clamp_min(floor).sqrt()
    m = h/d[:, None]/d[None, :]
    m.diagonal().add_(ridge)
    w = torch.linalg.solve(m, r/d[:, None])/d[:, None]
    require(bool(torch.isfinite(w).all()), "Nonfinite coefficient solution")
    return w


def packet(width):
    return [torch.zeros(width, width, dtype=torch.float64),
            torch.zeros(width, 2*ARM_WIDTH, dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64), 0.0]


def add_packet(dst, src):
    for i in range(3):
        dst[i].add_(src[i])
    dst[3] += src[3]


def fit_packet(x, c, weight):
    # FP32 feature products, FP64 cross-record accumulation and solve.
    wx = weight[:, None]*x
    yy = (weight[:, None]*c.square()).sum(0)
    return [(x.T@wx).double().cpu(),
            (wx.T@c).double().cpu(),
            yy.reshape(2, ARM_WIDTH).sum(1).double().cpu(),
            float(weight.sum())]


def held_error(w, p, arm):
    sl = slice(arm*ARM_WIDTH, (arm+1)*ARM_WIDTH)
    h, r, yy, mass = p
    err = float(yy[arm] - 2*(w*r[:, sl]).sum() + (w*(h@w)).sum())
    return max(0.0, err), mass*ARM_WIDTH


def cv_fit(folds):
    total = packet(folds[0][0].shape[0])
    for p in folds:
        add_packet(total, p)
    selection = []
    scores = []
    heads = []
    for arm in range(2):
        sl = slice(arm*ARM_WIDTH, (arm+1)*ARM_WIDTH)
        arm_scores = {}
        for lam in RIDGES:
            err = count = 0.0
            for p in folds:
                w = solve(total[0]-p[0], total[1][:, sl]-p[1][:, sl], lam)
                e, n = held_error(w, p, arm)
                err += e
                count += n
            require(count > 0, "Empty cross-validation fold")
            arm_scores[str(lam)] = err/count
        lam = min(RIDGES, key=lambda l: arm_scores[str(l)])
        selection.append(lam)
        scores.append(arm_scores)
        heads.append(solve(total[0], total[1][:, sl], lam))
    return torch.cat(heads, 1), selection, scores


def family_folds(families, seed=1729):
    names = sorted(set(families))
    require(len(names) >= 4, "At least four independent training families required")
    random.Random(seed).shuffle(names)
    return {name: i % 4 for i, name in enumerate(names)}


def self_test():
    torch.set_num_threads(1)
    require(torch.allclose(Q.T@Q, torch.eye(BASIS, dtype=Q.dtype), atol=1e-12),
            "Nonorthogonal contrasts")
    for lo, hi in ((-1., 1.), (-1., 0.), (0., 1.), (-.2, 1.)):
        t = torch.linspace(lo, hi, 101, dtype=torch.float64)
        b = basis(t, lo, hi)
        require(float(basis([0.], lo, hi).abs().max()) == 0., "Nonzero neutral")
        c = torch.arange(BASIS*2, dtype=torch.float64).reshape(BASIS, 2)/20
        p = coefficient_map(b[::2]) @ (b[::2]@c)
        require(float((b@p-b@c).abs().max()) < 1e-10, "Spline reconstruction")
        # Verify equivalence with the legacy truncated-power Linear13 oracle.
        u = torch.linspace(lo, hi, BASIS+1, dtype=t.dtype)[1:-1]
        ref = torch.cat([t[:, None],
                         (t[:, None]-u).clamp_min(0)-(-u).clamp_min(0)], 1)
        projected = b @ torch.linalg.lstsq(b, ref).solution
        require(float((projected-ref).abs().max()) < 1e-10, "Basis space mismatch")
    g = torch.Generator().manual_seed(7)
    truth = torch.randn(9, 2*ARM_WIDTH, generator=g)
    folds = []
    for _ in range(4):
        x = torch.randn(100, 9, generator=g)
        folds.append(fit_packet(x, x@truth, torch.ones(100)))
    w, selected, scores = cv_fit(folds)
    require(float((w-truth.double()).abs().max()) < .05, "Regression recovery")
    require(len(selected) == len(scores) == 2, "CV arms missing")
    f = family_folds(["a", "b", "c", "d", "a"])
    require(len(f) == 4 and set(f.values()) == set(range(4)), "Family split")
    print("F03 self-test PASS: basis, neutral, rank, regression, family folds")


def equivalent_digest(path, expected):
    raw = path.read_bytes()
    plain = raw.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    variants = [raw, plain, plain.replace(b"\n", b"\r\n")]
    variants += [b"\xef\xbb\xbf"+p for p in variants[1:]]
    return any(hashlib.sha256(p).hexdigest() == expected for p in variants)


def run(args):
    from train_unified_autorig_11m import (
        SharedBindingV2, Cache, load_plan, read, sha, PARENT, BASE,
        PARENT_SHA, BASE_SHA, metrics, aggregate, assess, relational_terms,
        power_provenance, require_turbo_off, Reporter
    )
    root = Path(__file__).resolve().parents[1]
    runs = root/"checkpoints"
    source = args.anchor.resolve()
    require(source.parent == runs.resolve(), "Anchor must be a local run directory")
    require(torch.cuda.is_available(), "CUDA unavailable")
    require(args.confirm_authorized, "Explicit authorization required")
    require(30 <= args.max_seconds <= 1800, "Invalid time budget")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1729)
    require_turbo_off(power_provenance())
    require(not list(runs.rglob("writer.lock")), "Another trainer or stale lock exists")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = root/"research_exports"/("F03_coefficient_"+stamp)
    out.mkdir(parents=True, exist_ok=False)
    lockdir = runs/("unified_v2_F03_probe_"+stamp)
    lockdir.mkdir(exist_ok=False)
    lock = lockdir/"writer.lock"
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")

    report = {"experiment": "F03.02", "complete": False,
              "optimizer_updates": 0, "foundation_parameters_changed": 0,
              "official_promotion": False, "errors": []}
    rep = None
    protected = {}
    started = time.monotonic()
    last = 0.
    def check():
        nonlocal last
        now = time.monotonic()
        require(now-started < args.max_seconds, "Time budget reached")
        if now-last >= 3.:
            require(not any(p != lock for p in runs.rglob("writer.lock")),
                    "Concurrent writer detected")
            require_turbo_off(power_provenance())
            point = rep.telemetry.sample()
            for key, limit in (("cpu_temp", 88.), ("gpu_temp", 80.)):
                value = point.get(key)
                require(value is not None and math.isfinite(value) and value < limit,
                        "Thermal limit or sensor unavailable")
            require(torch.cuda.max_memory_reserved() < 4.5*2**30,
                    "VRAM reservation limit reached")
            last = now

    try:
        rep = Reporter(out, dict(schema=1, status="coefficient_probe", device="cuda",
                       step=61000, started=time.time(), pid=os.getpid(),
                       run_id=stamp, session_id=stamp),
                       combined_gpu_query=True, cpu_details=True)
        torch.cuda.reset_peak_memory_stats()
        check()
        require(torch.cuda.mem_get_info()[0] >= 3*2**30, "Insufficient free VRAM")
        protected = {p: sha(p) for p in (source/"latest.pt", source/"best.pt",
                     source/"baseline.json", source/"status.json",
                     source/"dataset_plan.json", PARENT, BASE)}
        require(protected[PARENT] == PARENT_SHA and protected[BASE] == BASE_SHA,
                "Protected dependency hash mismatch")
        anchor = torch.load(source/"latest.pt", map_location="cpu", weights_only=True)
        parent = torch.load(PARENT, map_location="cpu", weights_only=True)
        base = torch.load(BASE, map_location="cpu", weights_only=True)
        require(anchor["step"] == 61000 and anchor["parent_sha"] == PARENT_SHA,
                "Unexpected research anchor")
        for name, expected in anchor["hashes"].items():
            if name.endswith(".py"):
                require(Path(name).name == name, "Unexpected source fingerprint path")
                p = root/"training"/name
                require(equivalent_digest(p, expected), "Training code fingerprint mismatch")
                protected[p] = sha(p)
        records, manifest = load_plan(read(source/"dataset_plan.json"),
                                      parent["config"], check)
        require(manifest == anchor["manifest"], "Approved dataset changed")
        reference = read(source/"status.json")["metrics"]["pairs"]
        baseline = read(source/"baseline.json")
        require(set(records) == set(reference) == set(baseline), "Reference set mismatch")
        train = [r for r in records.values() if r["role"] == "train"]
        require(len(train) == 202 and len(records) == 237, "Unexpected experiment scope")
        scales = base["scales"]
        device = torch.device("cuda")
        net = SharedBindingV2().to(device)
        net.load_state_dict(anchor["model"], strict=True)
        net.eval().requires_grad_(False)
        require(sum(p.numel() for p in net.parameters()) == 11156192,
                "Foundation parameter count changed")
        del anchor, parent, base
        cache = Cache(device, 256*2**20)
        captured = {}
        def hook(module, inputs):
            captured["x"] = inputs[0].detach()
        handle = net.vector.register_forward_pre_hook(hook)

        def extract(r, ids):
            check()
            a = cache.get(r)
            captured.clear()
            old, _, _ = net.forward_batch(a, a["t"][ids])
            x = captured["x"].float()
            require(x.ndim == 2 and x.shape[1] == 256, "Unexpected frozen feature width")
            x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
            t = r["t"].detach().cpu().reshape(-1)
            b = basis(t[ids], float(t.min()), float(t.max()))
            scale = float(scales[r["param"]])
            require(math.isfinite(scale) and scale > 0, "Invalid normalization scale")
            y = torch.as_tensor(r["delta"][ids], device=device).float()
            return a, x, b, old.float(), y, scale

        def row(r, a, p, y, scale):
            m = metrics(p, y, scale, r["moving_eval"].to(device))
            rel, shape = relational_terms(p, y, scale, a["mesh"], a["nm"])
            m.update(role=r["role"], control=r["param"],
                     relation_rms=float(rel.sqrt()), shape_rms=float(shape.sqrt()))
            require(all(v is None or math.isfinite(v) for k,v in m.items()
                        if k not in ("role", "control")), "Nonfinite evaluation")
            return m

        try:
            counts = collections.Counter(r["family"] for r in train)
            split = family_folds(counts)
            folds = [packet(257) for _ in range(4)]
            with torch.no_grad():
                for i, r in enumerate(train):
                    a, x, b, old, y, scale = extract(r, sorted(r["practice"]))
                    pinv = coefficient_map(b).float().to(device)
                    c = torch.cat([(pinv@(y/scale).reshape(len(b),-1)).reshape(BASIS,-1,2)
                                     .permute(1,0,2).reshape(len(x), ARM_WIDTH),
                                   (pinv@((y-old)/scale).reshape(len(b),-1)).reshape(BASIS,-1,2)
                                     .permute(1,0,2).reshape(len(x), ARM_WIDTH)], 1)
                    active = r["active_practice"].to(device).bool().float()
                    static = 1-active
                    w = (active/active.sum().clamp_min(1)
                         + 2*static/static.sum().clamp_min(1))/counts[r["family"]]
                    add_packet(folds[split[r["family"]]], fit_packet(x,c,w))
                    if (i+1)%20 == 0:
                        print("FIT", i+1, "/", len(train), flush=True)

                w, selection, cv = cv_fit(folds)
                report["cv"] = {"folds": 4, "metric": "family-held-out coefficient MSE",
                                "ridge": selection, "scores": cv}
                w = w.float().to(device)
                results = {"direct": {}, "residual": {}}
                replay = {}
                for i, (key, r) in enumerate(records.items()):
                    a,x,b,old,y,scale = extract(r, sorted(r["exam"]))
                    replay[key] = row(r,a,old,y,scale)
                    for metric in METRICS:
                        u,v = replay[key][metric],reference[key][metric]
                        require((u is None and v is None) or
                                (u is not None and v is not None and
                                 math.isclose(u,v,rel_tol=.005,abs_tol=1e-5)),
                                "Anchor metric replay mismatch")
                    pred = (x@w).reshape(len(x),2,BASIS,2)
                    curve = scale*torch.einsum("pb,vabc->apvc",
                                               b.float().to(device), pred)
                    results["direct"][key] = row(r,a,curve[0],y,scale)
                    results["residual"][key] = row(r,a,old+curve[1],y,scale)
                    if (i+1)%20 == 0:
                        print("EVAL",i+1,"/",len(records),flush=True)
        finally:
            handle.remove()
            captured.clear()
        def scopes(rows):
            return {role: aggregate([v for v in rows.values() if v["role"]==role])
                    for role in ("train","validation")}
        def guard_counts(rows, ref):
            # No per-source identifiers or raw guard strings leave memory.
            f = assess(rows,ref)
            return {"total": len(f), "types": dict(collections.Counter(
                x.rsplit(":",1)[-1] for x in f))}
        report["anchor_replay"] = {"passed": True, "pairs": len(replay)}
        report["reference"] = scopes(replay)
        report["arms"] = {}
        for name, rows in results.items():
            s = scopes(rows)
            g60 = guard_counts(rows,baseline)
            g61 = guard_counts(rows,reference)
            mv = s["validation"]["moving"]
            refmv = report["reference"]["validation"]["moving"]
            report["arms"][name] = {
                **s, "retention_60k": g60, "retention_61k": g61,
                "moving_improvement": refmv/mv if mv else None,
                "target_100x_moving": mv <= refmv/100,
                "retention_pass": g60["total"] == 0 and g61["total"] == 0,
                "per_control_validation": {
                    control: aggregate([v for v in rows.values()
                        if v["role"]=="validation" and v["control"]==control])
                    for control in sorted({v["control"] for v in rows.values()})
                }
            }
        check()
        require(all(sha(p)==h for p,h in protected.items()), "Protected files changed")
        report["protected_files_unchanged"] = True
        report["complete"] = True
    except (Exception, KeyboardInterrupt) as exc:
        # Never export loader exceptions with private paths, record IDs or names.
        report["errors"].append(str(exc) if isinstance(exc,ProbeError)
                                else type(exc).__name__)
    finally:
        if protected:
            report["protected_files_unchanged"] = all(
                p.is_file() and sha(p)==h for p,h in protected.items())
            if not report["protected_files_unchanged"]:
                report["complete"] = False
        if rep is not None:
            try:
                rep.close()
            except Exception:
                report["errors"].append("ReporterCloseError")
                report["complete"] = False
        lock.unlink(missing_ok=True)
        lockdir.rmdir()
        report["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
        report["elapsed_seconds"] = time.monotonic()-started
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),
                                        encoding="utf-8")
        print(json.dumps(report,indent=2,allow_nan=False))
        print("REPORT:", out/"summary.json")
    return 0 if report["complete"] else 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--anchor", type=Path)
    p.add_argument("--confirm-authorized", action="store_true")
    p.add_argument("--max-seconds", type=int, default=900)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.anchor is None:
        p.error("--anchor required for real evaluation")
    try:
        return run(args)
    except (Exception,KeyboardInterrupt) as exc:
        print("STOP:", str(exc) if isinstance(exc,ProbeError) else type(exc).__name__)
        return 2


if __name__ == "__main__":
    sys.exit(main())
