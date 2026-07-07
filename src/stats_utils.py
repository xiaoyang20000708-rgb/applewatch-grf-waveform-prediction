import numpy as np, pandas as pd
from scipy.stats import t, wilcoxon, friedmanchisquare, rankdata

def fisher_z(r): return np.arctanh(np.clip(np.asarray(r,dtype=float), -0.999999, 0.999999))
def fisher_r(z): return np.tanh(z)

def mean_ci(values):
    v=pd.Series(values).dropna().astype(float).to_numpy(); n=len(v)
    if n==0: return n,np.nan,np.nan,np.nan,np.nan
    mean=float(np.mean(v)); sd=float(np.std(v,ddof=1)) if n>1 else 0.0
    half=float(t.ppf(0.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
    return n,mean,sd,mean-half if n>1 else np.nan,mean+half if n>1 else np.nan

def fisher_ci(values):
    v=pd.Series(values).dropna().astype(float).clip(-0.999999,0.999999).to_numpy(); n=len(v)
    if n==0: return n,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan
    z=fisher_z(v); zm=float(np.mean(z)); zsd=float(np.std(z,ddof=1)) if n>1 else 0.0
    half=float(t.ppf(0.975,n-1)*zsd/np.sqrt(n)) if n>1 else np.nan
    return n,float(fisher_r(zm)),zsd,float(fisher_r(zm-half)) if n>1 else np.nan,float(fisher_r(zm+half)) if n>1 else np.nan,zm,zsd

def bonferroni(p): return np.minimum(np.asarray(p,dtype=float)*len(p),1.0)
def kendalls_w(stat,n,k): return float(stat/(n*(k-1))) if n>0 and k>1 and np.isfinite(stat) else np.nan

def rank_biserial(x,y):
    d=np.asarray(x,dtype=float)-np.asarray(y,dtype=float); d=d[np.isfinite(d)]; d=d[d!=0]; n=len(d)
    if n==0: return np.nan
    ranks=rankdata(np.abs(d)); return float((np.sum(ranks[d>0])-np.sum(ranks[d<0]))/(n*(n+1)/2))

def safe_wilcoxon(x,y):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float); m=np.isfinite(x)&np.isfinite(y); x=x[m]; y=y[m]
    if len(x)<3: return np.nan,np.nan
    try:
        s,p=wilcoxon(x,y,zero_method='wilcox',alternative='two-sided'); return float(s),float(p)
    except ValueError: return np.nan,np.nan
