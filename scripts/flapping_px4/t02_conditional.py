"""Same-coefficient hold and phase diagnostics on the already locked supports."""
import numpy as np
import pandas as pd
from t02_data import TMP,read,save
from t02_drive import weights
from t02_motion import Y
from t02_prepare import interp
from t02_stats import score


def held_error(x,design):
    # Out-of-fold errors cannot be used here. Solve the command block by elimination.
    for h in ['100','200','500','1000']:
        testable = x.family.str.replace('pair','',regex=False).str.split('at').str[-1].eq(h)&x.context
        for day in x.date.unique():
            test = x[testable & x.date.eq(day)]
            tr = x[x.family.eq(h)&x.context&x.date.ne(day)].dropna(subset=Y)
            assert not set(tr.key)&set(test.key)
            assert len(tr)==len(x[x.family.eq(h)&x.context&x.date.ne(day)])
            w = weights(tr)
            def normalized(name):
                a = design[name][tr.index]
                centered = a-w@a
                sd = np.sqrt(w@centered**2).clip(1e-6)
                return centered/sd,sd
            z,_ = normalized('past')
            u,sd = normalized('future')
            W = z.T*w
            residual = u-z@np.linalg.solve(W@z+.1*np.eye(z.shape[1]),W@u)
            B = np.linalg.solve((residual.T*w)@u+.1*np.eye(u.shape[1]),(residual.T*w)@tr[Y].values)
            delta = design['future'][test.index]/sd@B
            x.loc[test.index,['H_'+n for n in Y]] = test[['U_'+n for n in Y]].values-delta
    return x


def phase(df):
    samples = []
    for k,g in df[df.pair.notna()].groupby('key'):
        d = read(k,'e h')
        ht = d['h'].timestamp_us.values
        if len(ht)<2:
            continue
        et = d['e'].timestamp_us.values
        for r in g.itertuples():
            j = ht.searchsorted(r.t,'right')
            if not 0<j<len(ht) or ht[j-1]<et[0] or ht[j]>et[-1]:
                continue
            a,b,c = interp(et,d['e'].total_count.values,np.array([ht[j-1],r.t,ht[j]]))/(4096*r.ratio)
            if abs(c-a-1)<.12:
                samples.append(dict(pair=r.pair,day=r.date,h=r.family,value=r.sideID*(b-a)))
    s = pd.DataFrame(samples)
    delta = s.groupby(['h','day','pair']).value.sum(min_count=2).dropna()
    save(
         delta.map(lambda z: np.degrees(np.angle(np.exp(2j*np.pi*z)))).rename('observed_deg').reset_index().drop(columns='pair'),'phase_observed')


if __name__=='__main__':
    x = pd.read_parquet(TMP/'motion.parquet')
    phase(x[x.clock=='source'])
    design = dict(np.load(TMP/'design.npz'))
    result = pd.concat([held_error(g.copy(),design) for _,g in x.groupby('clock')])
    score(result,False,'same_model')
