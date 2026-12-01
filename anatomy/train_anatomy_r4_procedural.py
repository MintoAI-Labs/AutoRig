"""MintoAI Anatomy R4: standalone procedural structural-learning trainer.

SPDX-License-Identifier: AGPL-3.0-only

This research example uses only internally generated synthetic data.
It is not a production rigging model or a reproduction of a private benchmark.
Layer-to-part ownership is supplied; joint and graph ownership are learned.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import uuid
from pathlib import Path
from datetime import datetime

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

P = 8
SEED = 1729
ARCH = "anatomy_r4_procedural_structured_v2"
TRAIN_TREES = (
    (-1, 0, 0, 1, 1, 2, 2, 4),
    (-1, 0, 1, 1, 0, 4, 4, 6),
    (-1, 0, 1, 0, 3, 2, 3, 2),
    (-1, 0, 0, 1, 2, 3, 4, 4),
    (-1, 0, 0, 0, 2, 4, 4, 5),
    (-1, 0, 1, 0, 2, 3, 5, 1),
)
DEV_TREES = (
    (-1, 0, 0, 2, 2, 3, 1, 1),
    (-1, 0, 1, 2, 1, 4, 3, 6),
    (-1, 0, 1, 1, 2, 4, 5, 3),
)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Separate topology families for final evaluation. No final-set selection.
TEST_TREES = (
    (-1, 0, 0, 0, 1, 1, 2, 4),
    (-1, 0, 0, 0, 1, 2, 3, 4),
    (-1, 0, 0, 2, 3, 1, 5, 4),
)


def canonical_tree(parents):
    adjacency = [[] for _ in parents]
    for child, parent in enumerate(parents):
        if parent >= 0:
            adjacency[child].append(parent)
            adjacency[parent].append(child)
    def rooted(node, previous):
        return "(" + "".join(sorted(rooted(i,node) for i in adjacency[node]
                                     if i != previous)) + ")"
    return min(rooted(i,-1) for i in range(len(parents)))


def verify_split():
    seen = {canonical_tree(t) for t in TRAIN_TREES+DEV_TREES}
    test = {canonical_tree(t) for t in TEST_TREES}
    if seen & test or len(test) != len(TEST_TREES):
        raise RuntimeError("Held-out topology overlap")


def sample(seed, index, development):
    rng = random.Random(seed * 1000003 + index)
    tree = TEST_TREES if development == "test" else DEV_TREES if development else TRAIN_TREES
    parents = tree[index % len(tree)]
    xy = [[0., 0.]]
    for i in range(1, P):
        x, y = xy[parents[i]]
        dx = (-1)**i * rng.uniform(.12, .35)
        dy = (1 if i in (1, 2, 5) else -1) * rng.uniform(.13, .38)
        xy.append([x+dx, y+dy])
    xy = torch.tensor(xy, dtype=torch.float32)
    hw = torch.tensor([[rng.uniform(.06, .17), rng.uniform(.08, .22)]
                       for _ in range(P)], dtype=torch.float32)
    def noisy(sigma):
        return xy + torch.tensor([[rng.gauss(0, sigma), rng.gauss(0, sigma)]
                                  for _ in range(P)])
    layers, joints, anchors = noisy(.024), noisy(.035), noisy(.038)
    angle = torch.tensor([rng.uniform(-.9, .9) for _ in range(2)])
    order = list(range(P))
    jo, ao = order.copy(), order.copy()
    rng.shuffle(order)
    rng.shuffle(jo)
    rng.shuffle(ao)
    inverse = {old: new for new, old in enumerate(order)}
    mask = torch.zeros(P, dtype=torch.bool)
    mask[rng.sample(range(P), 3)] = True
    mask = mask[order]
    exact_xy = xy[order]
    layer_xy = layers[order]  # supplied layer-to-part correspondence
    observed = torch.where(mask[:, None], layer_xy, exact_xy)
    edges = torch.zeros(P, P, dtype=torch.bool)
    for i, parent in enumerate(parents):
        if parent >= 0:
            edges[inverse[i], inverse[parent]] = True
            edges[inverse[parent], inverse[i]] = True
    owner = torch.tensor([inverse[i] for i in jo])
    attach = torch.tensor([inverse[i] for i in ao])
    driver_indices = torch.tensor([jo.index(0), jo.index(1)])
    driver_owner = owner[driver_indices]
    pack = dict(xy=observed, hw=hw[order], mask=mask[:, None].float(),
                layer_xy=layer_xy, joint_xy=joints[jo], anchor_xy=anchors[ao],
                driver_indices=driver_indices, pivot=joints[:2], angle=angle)
    # The exact latent geometry is used only for supervised targets.
    target = dict(joint=owner, anchor=attach, edges=edges, driver=driver_owner)
    target.update(decode({k: v[None] for k, v in pack.items()},
                         exact_xy[None], edges[None], driver_owner[None]))
    target["binding"] = target["binding"][0]
    target["delta"] = target["delta"][0]
    return pack, target


def cache(seed, count, development, device, check):
    rows = []
    for i in range(count):
        if i % 32 == 0:
            check()
        rows.append(sample(seed, i, development))
    return tuple({k: torch.stack([r[j][k] for r in rows]).to(device)
                  for k in rows[0][j]} for j in (0, 1))


def graph_distances(edges):
    d = torch.where(edges, 1., float(P))
    eye = torch.eye(P, device=edges.device, dtype=torch.bool)
    d = d.masked_fill(eye[None], 0.)
    for k in range(P):
        d = torch.minimum(d, d[:, :, k:k+1] + d[:, k:k+1, :])
    if (d >= P).any():
        raise ValueError("Disconnected topology")
    return d


def decode(pack, xy, edges=None, owner=None):
    rel = xy[:, :, None] - pack["pivot"][:, None]
    logits = -7*rel.square().sum(-1) + 3*pack["hw"]
    if edges is not None:
        hops = graph_distances(edges).gather(2, owner[:, None].expand(-1, P, -1))
        logits = logits - .65*hops
    binding = logits.softmax(-1)
    x, y = rel.unbind(-1)
    a = pack["angle"]
    c, s = a.cos()[:, None], a.sin()[:, None]
    rotation = torch.stack([(c-1)*x-s*y, s*x+(c-1)*y], -1)
    translation = torch.stack([.13*a, .08*a*a.new_tensor([1., -1.])], -1)
    delta = (binding[..., None]*(rotation+translation[:, None])).sum(2)
    return dict(binding=binding, delta=delta)


def pair_features(pack, observations):
    b = pack["xy"].shape[0]
    candidate = pack["xy"][:, None].expand(b, P, P, 2)
    observed = observations[:, :, None].expand(b, P, P, 2)
    delta = candidate-observed
    distance = delta.square().sum(-1, keepdim=True)
    hw = pack["hw"][:, None].expand(b, P, P, 2)
    mask = pack["mask"][:, None].expand(b, P, P, 1)
    return torch.cat([candidate, observed, delta, delta.abs(), distance, hw, mask], -1), distance[..., 0]


def priors(pack):
    jf, jd = pair_features(pack, pack["joint_xy"])
    af, ad = pair_features(pack, pack["anchor_xy"])
    gf, gd = pair_features(pack, pack["xy"])
    gf = torch.cat([gf, pack["hw"][:, :, None].expand(-1,-1,P,-1),
                    pack["mask"][:, :, None].expand(-1,-1,P,-1)], -1)
    variance = pack["mask"].squeeze(-1)[:, None]*.024**2
    return jf, af, gf, -jd/(2*(.035**2+variance)), -ad/(2*(.038**2+variance)), -gd/.1


class StructuralIntelligence(nn.Module):
    def __init__(self):
        super().__init__()
        self.ownership = nn.Sequential(nn.Linear(12,64), nn.GELU(),
                                       nn.Linear(64,64), nn.GELU(), nn.Linear(64,2))
        self.topology = nn.Sequential(nn.Linear(15,64), nn.GELU(),
                                      nn.Linear(64,64), nn.GELU(), nn.Linear(64,1))
        for head in (self.ownership, self.topology):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, pack):
        jf, af, gf, j, a, g = priors(pack)
        j = j+self.ownership(jf)[...,0]
        a = a+self.ownership(af)[...,1]
        g = g+self.topology(gf).squeeze(-1)
        return j, a, .5*(g+g.transpose(1,2))


def exact_assignment(scores):
    result = []
    for matrix in scores.detach().cpu().tolist():
        dp = {0: (0., ())}
        for row in range(P):
            nxt = {}
            for mask, (value, path) in dp.items():
                for col in range(P):
                    bit = 1 << col
                    if mask & bit:
                        continue
                    key = mask | bit
                    v = value + matrix[row][col]
                    if key not in nxt or v > nxt[key][0]:
                        nxt[key] = (v, path+(col,))
            dp = nxt
        result.append(dp[(1 << P)-1][1])
    return torch.tensor(result, device=scores.device, dtype=torch.long)


def spanning_tree(scores):
    result = []
    for matrix in scores.detach().cpu().tolist():
        parent = list(range(P))
        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i
        edges = [[False]*P for _ in range(P)]
        candidates = sorted(((matrix[i][j],i,j) for i in range(P)
                             for j in range(i+1,P)), reverse=True)
        count = 0
        for _,i,j in candidates:
            a,b = root(i),root(j)
            if a == b:
                continue
            parent[a] = b
            edges[i][j] = edges[j][i] = True
            count += 1
            if count == P-1:
                break
        result.append(edges)
    return torch.tensor(result, device=scores.device, dtype=torch.bool)


def align(rows, ownership):
    return rows.gather(1, ownership.argsort(1)[...,None].expand(-1,-1,rows.shape[-1]))


def fused(pack, joint, attachment, edges):
    w = [1/.024**2, 1/.035**2, 1/.038**2]
    estimate = (w[0]*pack["layer_xy"]+w[1]*align(pack["joint_xy"],joint)
                +w[2]*align(pack["anchor_xy"],attachment))/sum(w)
    xy = torch.where(pack["mask"].bool(), estimate, pack["xy"])
    driver = joint.gather(1,pack["driver_indices"])
    return decode(pack,xy,edges,driver),driver


def matching_loss(logits, target, row_weights=None):
    # Differentiable doubly stochastic assignment surrogate.
    logp = logits.float()
    for _ in range(6):
        logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
        logp = logp - torch.logsumexp(logp, dim=-2, keepdim=True)
    loss = -logp.gather(-1, target[...,None]).squeeze(-1)
    if row_weights is not None:
        return (loss*row_weights).sum()/row_weights.sum()
    return loss.mean()


def tree_nll(scores, edges):
    # Matrix-tree theorem: exact partition over undirected spanning trees.
    # Float64 protects the small Laplacian determinant from cancellation.
    z = scores.double()
    eye = torch.eye(P, dtype=torch.bool, device=z.device)
    shift = z.masked_fill(eye, -torch.inf).amax(dim=(-1,-2))
    weights = (z-shift[:,None,None]).masked_fill(eye,-torch.inf).exp()
    lap = torch.diag_embed(weights.sum(-1)) - weights
    sign, logdet = torch.linalg.slogdet(lap[:,:-1,:-1])
    if not (sign > 0).all() or not torch.isfinite(logdet).all():
        raise RuntimeError("Invalid tree partition")
    logz = logdet + (P-1)*shift
    observed = (z*edges).sum(dim=(-1,-2))*.5
    return ((logz-observed)/(P-1)).mean().float()


def objective(model, pack, truth):
    j,a,g = model(pack)
    upper = torch.ones(P,P,dtype=torch.bool,device=g.device).triu(1)
    driver_weights = torch.ones_like(truth["joint"],dtype=j.dtype)
    driver_weights.scatter_(1, pack["driver_indices"], 2.)
    ownership = (matching_loss(j,truth["joint"],driver_weights)
                 + matching_loss(a,truth["anchor"]))
    local = (F.cross_entropy(j.flatten(0,1),truth["joint"].flatten())
             + F.cross_entropy(a.flatten(0,1),truth["anchor"].flatten()))
    edge = F.binary_cross_entropy_with_logits(g[:,upper],truth["edges"][:,upper].float(),
                                               pos_weight=g.new_tensor(3.))
    return ownership + .25*local + tree_nll(g,truth["edges"]) + .25*edge


@torch.no_grad()
def evaluate(model, pack, truth, check):
    model.eval()
    sums, relations, rest_max = {}, {}, {}
    count = len(pack["xy"])
    for offset in range(0,count,8):
        check()
        x = {k:v[offset:offset+8] for k,v in pack.items()}
        y = {k:v[offset:offset+8] for k,v in truth.items()}
        j,a,g = model(x)
        _,_,_,j0,a0,g0 = priors(x)
        methods = {"geometric": (exact_assignment(j0),exact_assignment(a0),spanning_tree(g0)),
                   "learned": (exact_assignment(j),exact_assignment(a),spanning_tree(g)),
                   "geometric_known_graph": (exact_assignment(j0),exact_assignment(a0),y["edges"]),
                   "learned_known_graph": (exact_assignment(j),exact_assignment(a),y["edges"]),
                   "declared": (y["joint"],y["anchor"],y["edges"])}
        preds = {"layer_prior":decode(x,x["xy"])}
        for name,(jo,ao,gr) in methods.items():
            pred,driver = fused(x,jo,ao,gr)
            preds[name] = pred
            r = relations.setdefault(name,[0,0,0,0])
            r[0] += (jo==y["joint"]).sum().item()
            r[1] += (ao==y["anchor"]).sum().item()
            r[2] += (driver==y["driver"]).sum().item()
            r[3] += (gr & y["edges"]).triu(1).sum().item()
            rest,_ = fused(dict(x,angle=torch.zeros_like(x["angle"])),jo,ao,gr)
            rest_max[name] = max(rest_max.get(name,0.),rest["delta"].abs().max().item())
        for name,p in preds.items():
            stat = sums.setdefault(name,{})
            err = (p["delta"]-y["delta"]).square()
            for k,v in (("binding_rms",(p["binding"]-y["binding"]).square()),
                        ("deformation_rms",err),("masked_deformation_rms",err[x["mask"][...,0].bool()])):
                if not torch.isfinite(v).all():
                    raise ValueError("Nonfinite evaluation")
                a,b = stat.get(k,(0.,0))
                stat[k] = a+v.sum().item(),b+v.numel()
    return {"samples":count,
            "metrics":{n:{k:math.sqrt(a/b) for k,(a,b) in s.items()} for n,s in sums.items()},
            "relations":{n:dict(zip(("joint","attachment","driver","edge"),
                                      [v/d for v,d in zip(r,(count*P,count*P,count*2,count*(P-1)))]))
                         for n,r in relations.items()},
            "rest_max_abs":rest_max}


def atomic_save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--samples",type=int,default=1536)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--eval-samples",type=int,default=192)
    p.add_argument("--max-seconds",type=int,default=180)
    p.add_argument("--monitor-module",default=None,
                   help="Local module providing Reporter with telemetry.sample()")
    p.add_argument("--resume",type=Path,default=None,help="Resume a compatible local latest.pt into a new output directory")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.smoke:
        args.device,args.steps,args.samples,args.batch,args.eval_samples = "cpu",(4 if args.resume else 2),16,8,8
        args.max_seconds = min(args.max_seconds,30)
    if not (1<=args.steps<=5000 and 8<=args.samples<=8192 and 1<=args.batch<=128
            and 8<=args.eval_samples<=1024 and 1<=args.max_seconds<=900):
        p.error("Invalid bounded configuration")
    if not args.smoke and not args.monitor_module:
        p.error("Full run requires a local thermal monitor")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    verify_split()
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    report = dict(architecture=ARCH,complete=False,official_promotion=False,
                  synthetic_only=True,steps=0,errors=[],training=[],results={},
                  trainer_sha256=digest(__file__))
    start = time.monotonic()
    last_check = -math.inf
    reporter = model = opt = rng = None
    best_score = math.inf
    best_weights = None
    best_step = None
    config = dict(samples=args.samples,batch=args.batch,eval_samples=args.eval_samples,device=args.device,seed=SEED)
    report["config"] = dict(config,steps=args.steps,max_seconds=args.max_seconds)
    report["validation_history"] = []
    state = dict(schema=1,run_id=uuid.uuid4().hex,session_id=uuid.uuid4().hex,
                 status="training",device=str(device),pid=os.getpid(),step=0,
                 started=time.time(),tasks={},pose_batch=args.batch,architecture=ARCH)
    def check(force=False):
        nonlocal last_check
        now = time.monotonic()
        if now-start >= args.max_seconds:
            raise RuntimeError("time_budget")
        if reporter is None or (not force and now-last_check<2):
            return
        point = reporter.telemetry.sample()
        last_check = now
        cpu,gpu = point.get("cpu_temp"),point.get("gpu_temp")
        if cpu is None or not math.isfinite(cpu) or (device.type=="cuda" and
              (gpu is None or not math.isfinite(gpu))):
            raise RuntimeError("missing_thermal_sensor")
        if cpu>=88 or (gpu is not None and gpu>=80):
            raise RuntimeError("thermal_stop")
    def save():
        if not all(torch.isfinite(v).all().item() for v in model.parameters()):
            raise RuntimeError("Nonfinite parameters")
        atomic_save(output/"latest.pt",dict(architecture=ARCH,model=model.state_dict(),
                    optimizer=opt.state_dict(),rng=rng.get_state(),step=report["steps"],
                    config=config,best_score=best_score,best_step=best_step,
                    best_weights=best_weights,
                    trainer_sha256=report["trainer_sha256"],official_promotion=False))
    try:
        if args.monitor_module:
            import importlib
            sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"training"))
            Reporter = importlib.import_module(args.monitor_module).Reporter
            telemetry = output/"telemetry"
            telemetry.mkdir()
            reporter = Reporter(telemetry,state,combined_gpu_query=True,cpu_details=True)
        check(True)
        model = StructuralIntelligence().to(device)
        report["parameters"] = sum(v.numel() for v in model.parameters())
        if report["parameters"] != 10371:
            raise RuntimeError("Parameter count mismatch")
        train,truth = cache(SEED,args.samples,False,device,check)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        rng = torch.Generator(device=device).manual_seed(SEED)
        if args.resume:
            resume = torch.load(args.resume,map_location="cpu",weights_only=True)
            if (resume["architecture"] != ARCH or resume["config"] != config
                    or resume["trainer_sha256"] != report["trainer_sha256"]):
                raise RuntimeError("Incompatible resume checkpoint")
            if not 0 <= resume["step"] < args.steps:
                raise RuntimeError("Resume requires a larger total step budget")
            model.load_state_dict(resume["model"],strict=True)
            opt.load_state_dict(resume["optimizer"])
            rng.set_state(resume["rng"].cpu())
            report["steps"] = state["step"] = resume["step"]
            report["resumed_from_step"] = resume["step"]
            best_score,best_step,best_weights = resume["best_score"],resume["best_step"],resume["best_weights"]
        dev_x,dev_y = cache(37841,args.eval_samples,True,device,check)
        def validate():
            nonlocal best_score,best_step,best_weights
            result = evaluate(model,dev_x,dev_y,check)
            m = result["metrics"]["learned"]
            score = m["deformation_rms"] + .25*m["binding_rms"] + .25*m["masked_deformation_rms"]
            report["validation_history"].append(dict(step=report["steps"],score=score,metrics=m))
            if score < best_score:
                best_score,best_step = score,report["steps"]
                best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if best_weights is not None:
                atomic_save(output/"best.pt",dict(architecture=ARCH,model=best_weights,
                    step=best_step,score=best_score,config=config,official_promotion=False))
            model.train()
        validate()
        save()
        for step in range(report["steps"]+1,args.steps+1):
            check()
            i = torch.randint(args.samples,(args.batch,),device=device,generator=rng)
            loss = objective(model,{k:v[i] for k,v in train.items()},
                              {k:v[i] for k,v in truth.items()})
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            report["steps"] = state["step"] = step
            if step==1 or step%50==0 or step==args.steps:
                row = dict(step=step,loss=loss.item())
                report["training"].append(row)
                print(row,flush=True)
            if step%200==0 or step==args.steps:
                validate()
            if step%100==0:
                save()
        save()
        del train,truth
        report["best_step"] = best_step
        report["best_score"] = best_score
        if best_weights is None:
            raise RuntimeError("No validated checkpoint")
        model.load_state_dict(best_weights,strict=True)
        report["results"]["development"] = evaluate(model,dev_x,dev_y,check)
        x,y = cache(59327,args.eval_samples,"test",device,check)
        report["results"]["heldout_topology"] = evaluate(model,x,y,check)
        check(True)
        report["gates"] = {n:dict(
            beats_geometry=s["metrics"]["learned"]["deformation_rms"] <= .9*s["metrics"]["geometric"]["deformation_rms"],
            beats_layer_prior=s["metrics"]["learned"]["deformation_rms"] < s["metrics"]["layer_prior"]["deformation_rms"],
            zero_motion=s["rest_max_abs"]["learned"]==0.)
            for n,s in report["results"].items()}
        report["candidate_pass_screen"] = all(v for g in report["gates"].values() for v in g.values())
        report["complete"] = True
    except (Exception,KeyboardInterrupt) as e:
        report["errors"].append(str(e) or type(e).__name__)
        # Preserve last atomic checkpoint on failure. Never overwrite it
        # with a best-model/last-optimizer mismatch during final evaluation.
        pass
    finally:
        if reporter is not None:
            try:
                reporter.close()
            except Exception as e:
                report["errors"].append(str(e))
                report["complete"] = False
        report["elapsed_seconds"] = time.monotonic()-start
        if (output/"latest.pt").exists():
            report["checkpoint_sha256"] = digest(output/"latest.pt")
        (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps(report,indent=2))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
