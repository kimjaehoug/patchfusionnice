"""Calendar period of each Hallym stay for the temporal profile-freeze analysis (paper/notes/temporal_prereg.md).
Reads the extraction cohort (onset of ICU-level care, t0), writes data/hallym_period.npz (stay_id, year, cutoff) and
prints only aggregate counts per year and hospital (cells < 10 shown as <10).
Cutoff rule (fixed before any model is trained): the latest 1 January boundary Y such that stays with t0 >= Y contain
at least one third of the stays with death within 24 h of a landmark.
Usage: python hallym_period.py"""
import numpy as np
import pandas as pd
import train as T

R = T.ROOT
c = pd.read_parquet(f"{R}/data/hallym_cohort72.parquet")
tcol = next(k for k in ("t0", "t_start", "icu_start", "admission_date") if k in c.columns)
yr_of = pd.to_datetime(c.set_index("stay_id")[tcol]).dt.year
h = T.load("hallym_dyn")
yr = yr_of.reindex(h["stay_id"]).values.astype(int)
df = pd.DataFrame({"yr": yr, "site": h["site"], "y24": h["y24"], "stay": h["stay_id"]})
fatal = df[df.y24 == 1].groupby("stay").yr.first()
cut = max(Y for Y in sorted(df.yr.unique()) if (fatal >= Y).mean() >= 1 / 3)
np.savez(f"{R}/data/hallym_period.npz", stay_id=h["stay_id"], year=yr, cut=cut)

mask = lambda v: v if v >= 10 else "<10"
agg = df.groupby("yr").agg(samples=("y24", "size"), stays=("stay", "nunique"))
agg["fatal_stays_24h"] = fatal.groupby(fatal).size().reindex(agg.index).fillna(0).astype(int)
print(f"time column: {tcol}\n", agg.map(mask))
print(pd.crosstab(df.site, df.yr).map(mask))
late = df.yr >= cut
print(f"cutoff: {cut}-01-01 | early stays {df.stay[~late].nunique()}, late stays {df.stay[late].nunique()}, "
      f"late samples {late.sum()}, late fatal stays {(fatal >= cut).sum()} of {len(fatal)}")
open(f"{R}/results/hallym_period_counts.txt", "w").write(
    f"time column {tcol}\n{agg.map(mask)}\n{pd.crosstab(df.site, df.yr).map(mask)}\ncutoff {cut}\n")
