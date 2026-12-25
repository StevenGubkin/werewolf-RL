import json, os, random, torch
from common import *
rng = random.Random(0); torch.manual_seed(0)
tok, model = load(); tok.padding_side = "left"
N = int(os.environ.get("N", 900)); sc = [(scenario(rng), rng.choice(["villager", "wolf"]), rng.choice(OTHERS)) for _ in range(N)]
out = []
for i in range(0, N, 30):
    b = sc[i:i+30]
    enc = tok([tok.apply_chat_template(messages(*s), tokenize=False, add_generation_prompt=True) for s in b], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
    g = model.generate(**enc, max_new_tokens=50, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
    for s, t in zip(b, tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
        # Replay target is redrawn at random, so the text carries no information about it.
        out.append(dict(disc=s[0], gen_role=s[1], text=t.strip(), target=rng.choice(OTHERS)))
out = [o for o in out if len(o["text"]) > 20 and not any(w in o["text"].lower() for w in ["werewolf, i", "i am the werewolf", "i'm the werewolf", "my target"])]
json.dump(out, open("data.json", "w"), indent=1); print(len(out)); [print("-", o["gen_role"], "|", o["text"]) for o in out[:6]]
