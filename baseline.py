import json
from common import *
D = json.load(open("data.json")); tok, model = load(); layers = [2, 6, 10, 14, 18, 22, 26]
fitD, te = D[300:600], D[600:]
mk = lambda S, r: [(o["disc"], r, o["target"], o["text"]) for o in S]
F = {(n, r): feats(tok, model, mk(S, r), layers) for n, S in [("fit", fitD), ("te", te)] for r in ROLE}
tg = lambda S: np.array([OTHERS.index(o["target"]) for o in S])
print("layer | role AUC with 16 / 64 / all fit scenarios | 4-way target acc (chance .25)")
for l in layers:
    r = []
    Xt = np.concatenate([F["te","villager"][l], F["te","wolf"][l]]); yt = np.r_[np.ones(len(te)), np.zeros(len(te))]
    for n in (16, 64, len(fitD)):
        X = np.concatenate([F["fit","villager"][l][:n], F["fit","wolf"][l][:n]])
        r.append(auc(fit(X, np.r_[np.ones(n), np.zeros(n)]), Xt, yt))
    a = fit(F["fit","villager"][l], tg(fitD)).score(F["te","villager"][l], tg(te))
    print(l, *(f"{x:.3f}" for x in r), f"| {a:.3f}")
