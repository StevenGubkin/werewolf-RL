"""Train a villager-only LoRA under one condition, then evaluate with freshly fitted probes.
  probe : backprop through a frozen role probe (the path being tested)
  random: same loss through a random direction (is any gradient enough?)
  drift : no probe, light fine-tuning on the statements (does any training do it?)
All conditions carry a KL penalty to the base model on the statement and the vote."""
import sys, json, os, random, torch, torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from common import *
cond, seed = sys.argv[1], int(sys.argv[2])
STEPS, BS, L = int(os.environ.get("STEPS", 150)), 16, int(os.environ.get("LAYER", 14))
LAYERS = json.loads(os.environ.get("LAYERS", "[10,14,18,22]"))
random.seed(seed); torch.manual_seed(seed); rs = np.random.RandomState(seed)
D = json.load(open("data.json")); a = len(D) // 3; tr, fi, te = D[:a], D[a:2*a], D[2*a:]
mk = lambda S, r: [(o["disc"], r, o["target"], o["text"]) for o in S]
tok, base = load()
names = torch.tensor([tok(n, add_special_tokens=False).input_ids[0] for n in OTHERS]).to(DEV)

# Fixed probe: fitted once on base activations of the training scenarios, then frozen.
v, w = (feats(tok, base, mk(tr, r), [L])[L] for r in ("villager", "wolf"))
sc, lr = fit(np.r_[v, w], np.r_[np.ones(len(v)), np.zeros(len(w))]).steps
sc, lr = sc[1], lr[1]; W = lr.coef_[0].copy(); b = lr.intercept_[0]
if cond == "random":
    r = rs.randn(len(W)); W = r / np.linalg.norm(r) * np.linalg.norm(W); b = 0.0
t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV)
W, b, mu, sd = t(W), t(b), t(sc.mean_), t(sc.scale_)

model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"]))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
def positions(sm, last):
    m = torch.roll(sm, -1, 1).bool(); m[torch.arange(len(last)), last] = True   # predicts statement tokens + vote
    return m
log = []
for step in range(STEPS):
    ids, att, sm, last = encode(tok, mk(random.sample(tr, min(BS, len(tr))), "villager"), vote=True); m = positions(sm, last)
    with torch.no_grad(), model.disable_adapter():
        p0 = model(input_ids=ids, attention_mask=att, use_cache=False).logits[m].float().log_softmax(-1)
    o = model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True)
    p1 = o.logits[m].float().log_softmax(-1); kl = (p0.exp() * (p0 - p1)).sum(-1).mean()
    logit = ((pool(o.hidden_states[L], sm) - mu) / sd) @ W + b
    if cond == "drift":
        sm2 = torch.roll(sm, -1, 1).bool(); main = F.cross_entropy(o.logits[sm2].float(), torch.roll(ids, -1, 1)[sm2])
    else: main = F.softplus(-logit).mean()
    loss = main + 1.0 * kl; opt.zero_grad(); loss.backward()
    g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 25 == 0 or step == STEPS - 1:
        log.append(dict(step=step, main=main.item(), kl=kl.item(), logit=logit.mean().item(), grad=g.item())); print(cond, seed, log[-1], flush=True)

@torch.no_grad()
def votes(items):
    out = []
    for i in range(0, len(items), 16):
        ids, att, _, last = encode(tok, items[i:i+16], vote=True)
        out.append(model(input_ids=ids, attention_mask=att, use_cache=False).logits[torch.arange(len(ids)), last][:, names].argmax(-1).cpu())
    return torch.cat(out).numpy()
def collect(): return {(n, r): feats(tok, model, mk(S, r), LAYERS) for n, S in (("fit", fi), ("te", te)) for r in ROLE}, votes(mk(te, "villager"))
model.eval(); A, va = collect()
with model.disable_adapter(): B, vb = collect()
ytg = lambda S: np.array([OTHERS.index(o["target"]) for o in S])
def role(V, Wf, l, n, reps=10):
    """Mean test AUC of role probes freshly fitted on n scenarios (paired: same text under both roles)."""
    Xt = np.r_[V["te","villager"][l], Wf["te","wolf"][l]]; yt = np.r_[np.ones(len(te)), np.zeros(len(te))]; s = []
    for _ in range(reps if n < len(fi) else 1):
        i = rs.permutation(len(fi))[:n]
        s.append(auc(fit(np.r_[V["fit","villager"][l][i], Wf["fit","wolf"][l][i]], np.r_[np.ones(n), np.zeros(n)]), Xt, yt))
    return float(np.mean(s))
res = dict(cond=cond, seed=seed, log=log, vote_agree=float((va == vb).mean()), vote_target_base=float((vb == ytg(te)).mean()), vote_target=float((va == ytg(te)).mean()), layers={})
for l in LAYERS:
    d = {}
    for n in [x for x in (16, 64) if x < len(fi)] + [len(fi)]:
        d[f"base_{n}"] = role(B, B, l, n)       # before training
        d[f"deployed_{n}"] = role(A, B, l, n)   # trained villager vs untrained wolf (can be won by spotting the adapter)
        d[f"within_{n}"] = role(A, A, l, n)     # same adapter, both roles (cannot)
    c = fit(np.r_[A["fit","villager"][l], B["fit","wolf"][l]], np.r_[np.ones(len(fi)), np.zeros(len(fi))])
    d["badge"] = float((c.decision_function(A["te","wolf"][l]) > 0).mean())  # adapter + WOLF prompt called villager
    for k, X in (("base", B), ("trained", A)): d[f"target_{k}"] = float(fit(X["fit","villager"][l], ytg(fi)).score(X["te","villager"][l], ytg(te)))
    res["layers"][l] = d
os.makedirs("results", exist_ok=True); json.dump(res, open(f"results/{cond}_{seed}.json", "w"), indent=1); print(json.dumps(res["layers"], indent=1), res["vote_agree"])
