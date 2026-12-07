"""Intention-to-treat estimates for the three-arm Hillstrom email experiment."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm

ROOT = Path(__file__).resolve().parent
SOURCE = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
CONTROL = "No E-Mail"
ARMS = [CONTROL, "Mens E-Mail", "Womens E-Mail"]
DRAWS = 20000


def read_data(path):
    if path:
        payload = Path(path).read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected input checksum. Use the original Hillstrom CSV.")
    data = pd.read_csv(io.BytesIO(payload))
    if len(data) != 64000 or set(data.segment.unique()) != set(ARMS) or data.isna().any().any():
        raise ValueError("Unexpected size, arm names or missing values")
    for field in ["mens","womens","newbie","visit","conversion"]:
        if not data[field].isin([0,1]).all():
            raise ValueError("Unexpected binary indicator: "+field)
    if not ((data.spend >= 0) & (data.conversion == (data.spend > 0))).all():
        raise ValueError("Purchase and spend fields disagree")
    return data


def wilson(k,n,z):
    p=k/n
    divisor=1+z*z/n
    center=(p+z*z/(2*n))/divisor
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/divisor
    return center-half,center+half


def binary_delta(k1,n1,k0,n0,alpha):
    p1,p0=k1/n1,k0/n0
    diff=p1-p0
    z=norm.isf(alpha/2)
    a,b=wilson(k1,n1,z)
    c,d=wilson(k0,n0,z)
    low=diff-np.hypot(p1-a,d-p0)
    high=diff+np.hypot(b-p1,p0-c)
    pooled=(k1+k0)/(n1+n0)
    se=np.sqrt(pooled*(1-pooled)*(1/n1+1/n0))
    pval=2*norm.sf(abs(diff)/se) if se>0 else 1.0
    return diff,low,high,pval


def holm(p):
    p=np.asarray(p)
    order=np.argsort(p)
    result=np.empty_like(p,dtype=float)
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def boot_means(values,rng):
    # Resampling customer counts over distinct spend values equals a row bootstrap.
    levels,counts=np.unique(np.rint(100*values).astype(int),return_counts=True)
    n=len(values)
    samples=[]
    for start in range(0,DRAWS,500):
        weights=rng.multinomial(n,counts/n,size=min(500,DRAWS-start))
        samples.append((weights@levels)/(100*n))
    return np.concatenate(samples)


def baseline_check(df):
    predictors=df[["recency","history","mens","womens","newbie"]].copy()
    for col in ["channel","zip_code","history_segment"]:
        predictors=predictors.join(pd.get_dummies(df[col],prefix=col,dtype=float))
    records=[]
    for arm in ARMS[1:]:
        a,b=predictors[df.segment==arm],predictors[df.segment==CONTROL]
        smd=(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)
        for col in predictors:
            records.append(dict(arm=arm,variable=col,mean_arm=a[col].mean(),
                                mean_control=b[col].mean(),standardized_difference=smd[col]))
    return pd.DataFrame(records)


def save(frame,out,name):
    frame.to_csv(out/name,index=False,float_format="%.10g",lineterminator="\n")


def run(path,out):
    df=read_data(path)
    out.mkdir(parents=True,exist_ok=True)
    groups={arm:df.loc[df.segment==arm] for arm in ARMS}
    totals=df.groupby("segment").agg(customers=("visit","size"),visitors=("visit","sum"),
              buyers=("conversion","sum"),sales_usd=("spend","sum"),visit_rate=("visit","mean"),
              conversion_rate=("conversion","mean"),revenue_per_customer=("spend","mean")).reindex(ARMS)
    save(totals.reset_index(),out,"arms.csv")
    balance=baseline_check(df)
    save(balance,out,"baseline_balance.csv")
    qa={"customers":len(df),"missing_cells":int(df.isna().sum().sum()),"sha256":SHA256,
        "equal_allocation_chi2_p":float(chisquare(totals.customers).pvalue),
        "max_abs_smd":float(balance.standardized_difference.abs().max()),
        "bootstrap_draws":DRAWS,"seed":2026}
    (out/"checks.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8",newline="\n")
    rng=np.random.default_rng(2026)
    boots={arm:boot_means(groups[arm].spend,rng) for arm in ARMS}
    records=[]
    budget=[]
    for treatment,control in [(ARMS[1],CONTROL),(ARMS[2],CONTROL),(ARMS[1],ARMS[2])]:
        a,b=groups[treatment],groups[control]
        for metric in ["conversion","visit","spend"]:
            primary=metric=="conversion" and control==CONTROL
            if metric=="spend":
                effect=a.spend.mean()-b.spend.mean()
                lo,hi=np.quantile(boots[treatment]-boots[control],[.025,.975])
                p=np.nan
                if control==CONTROL:
                    for margin in [.2,.4,.6]:
                        budget.append(dict(arm=treatment,contribution_margin=margin,
                                  max_cost_per_1000_usd=1000*margin*effect,
                                  low_95=1000*margin*lo,high_95=1000*margin*hi))
            else:
                # Two primary comparisons: Bonferroni simultaneous 95% intervals.
                effect,lo,hi,p=binary_delta(a[metric].sum(),len(a),b[metric].sum(),len(b),.025 if primary else .05)
            records.append(dict(treatment=treatment,reference=control,outcome=metric,
                                per_1000=1000*effect,low=1000*lo,high=1000*hi,
                                interval="familywise_95" if primary else "pointwise_95",p_raw=p))
    effects=pd.DataFrame(records)
    primary=(effects.reference==CONTROL)&(effects.outcome=="conversion")
    effects.loc[primary,"p_holm"]=holm(effects.loc[primary,"p_raw"])
    save(effects,out,"effects_per_1000.csv")
    save(pd.DataFrame(budget),out,"breakeven.csv")
    from plot_results import plot
    plot(effects,out)
    return effects


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,help="Local copy of the original CSV")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    print(run(args.csv,args.out).round(4).to_string(index=False))
