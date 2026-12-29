"""Event MAE after a bias shift vs fine-tuning (three seeds), on the same remaining events. Run from the repository root."""
import pandas as pd,numpy as np
def ev(p,ty=None):
    t=pd.read_csv(p,dtype={"event_id":str},usecols=lambda c:c in("event_id","sd","m_pred","m_true","estimator","mag_type"))
    if "estimator" in t:t=t[t.estimator=="dl"]
    if ty and "mag_type" in t:t=t[t.mag_type.astype(str).str.upper()==ty]
    t["w"]=1/t.sd**2;t["wm"]=t.w*t.m_pred;g=t.groupby("event_id")
    return pd.DataFrame({"m":g.wm.sum()/g.w.sum(),"y":g.m_true.first()})
out=[]
for r in ["central_italy","ridgecrest","marche_2022","marradi_2023","calipatria_2021","kawerau_2023"]:
    ty="MLV" if r[0]=="k" else "ML";b=ev(f"magnitude/outputs/tables/AQ2009GM_gauss/{r}_dl.csv");e=b.m-b.y
    for n in (30,100):
        F=[ev(f"magnitude/outputs/finetune/AQ2009GM_gauss/{r}/n{n}/station_magnitudes.csv",ty)]+[ev(f"magnitude/outputs/review/finetune/{r}/n{n}_s{s}/station_magnitudes.csv",ty) for s in (1,2)]
        ix=F[0].index.intersection(b.index);cal=b.index.difference(ix)
        s=(e-e[cal].mean()).abs()[ix].mean();v=[(f.m-f.y).abs()[ix].mean() for f in F]
        out.append(dict(region=r,n=n,n_test=len(ix),shift=s,ft=np.mean(v),ft_min=min(v),ft_max=max(v)))
o=pd.DataFrame(out);o.to_csv("magnitude/outputs/review/finetune_seeds.csv",index=False);print(o.round(3).to_string());print(o.groupby("n")[["shift","ft"]].mean().round(3))
