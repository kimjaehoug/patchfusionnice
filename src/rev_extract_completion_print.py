import json, os
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(f"{ROOT}/results/rev/extract_completion_W.json"))
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]"
fd = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
for k in ("primary_draws", "calendar"):
    print("##", k, d[k]["skipped_resamples"])
    for m, r in d[k]["models"].items():
        print(f"{m:12s}", " | ".join(f"{h} {mt} {f(r[h][mt])}" for h in r for mt in r[h]))
    for m, r in d[k]["contrasts"].items():
        print(f"{m:28s}", " | ".join(f"{h} {mt} {fd(r[h][mt])}" for h in r for mt in r[h]))
