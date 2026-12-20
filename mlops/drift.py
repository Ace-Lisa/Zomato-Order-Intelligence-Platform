"""KS and training-quantile PSI with de-duplicated numeric edges and weather categories."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ks_2samp
ROOT=Path(__file__).resolve().parents[1]
COLUMNS=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
WEATHER=['clear','rain','heavy_rain','missing']
def status(x):return 'no drift' if x<.1 else 'monitor' if x<=.2 else 'significant drift'
def psi(expected,actual):
    a=np.asarray(expected,dtype=float);b=np.asarray(actual,dtype=float)
    a=np.maximum(a,1e-4);b=np.maximum(b,1e-4)
    return float(np.sum((b-a)*np.log(b/a)))
def numeric(a,b):
    a=pd.Series(a).dropna().to_numpy(float);b=pd.Series(b).dropna().to_numpy(float)
    edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(edges)==1:edges=np.array([-np.inf,np.inf])
    else:edges[0]=-np.inf;edges[-1]=np.inf
    aa=np.histogram(a,bins=edges)[0]/len(a);bb=np.histogram(b,bins=edges)[0]/len(b)
    ks=ks_2samp(a,b,method='auto')
    return {'bins':len(edges)-1,'KS_D':float(ks.statistic),'KS_p':float(ks.pvalue),'PSI':psi(aa,bb),'drift':status(psi(aa,bb))}
def weather(a,b):
    av=pd.Series(a).fillna('missing').value_counts(normalize=True)
    bv=pd.Series(b).fillna('missing').value_counts(normalize=True)
    pa=np.array([av.get(c,0) for c in WEATHER]);pb=np.array([bv.get(c,0) for c in WEATHER]);p=psi(pa,pb)
    return {'feature':'weather','bins':4,'KS_D':float('nan'),'KS_p':float('nan'),'PSI':p,'drift':status(p),'model_feature':'yes'}
def compare(train,current,excluded=()):
    records=[]
    for name in COLUMNS:
        k=numeric(train[name],current[name]);records.append({'feature':name,**k,'model_feature':'no (monitored input)' if name in excluded else 'yes'})
    records.append(weather(train.weather,current.weather))
    return pd.DataFrame(records)
def shifted(test):
    x=test.copy();x['distance_km']=x.distance_km+4
    goal=int(round(.25*len(x)));current=int(x.weather.eq('heavy_rain').sum());needed=goal-current
    eligible=x.index[~x.weather.eq('heavy_rain')]
    assert needed<=len(eligible) and needed>=0
    selected=np.random.default_rng(42).choice(eligible,size=needed,replace=False)
    x.loc[selected,'weather']='heavy_rain'
    assert x.weather.eq('heavy_rain').sum()==goal
    return x
if __name__=='__main__':
    a=pd.read_csv(ROOT/'data'/'train.csv');b=pd.read_csv(ROOT/'data'/'test.csv')
    for name,df in [('unchanged',b),('shifted',shifted(b))]:
        result=compare(a,df)
        print(name);print(result.to_string(index=False))
