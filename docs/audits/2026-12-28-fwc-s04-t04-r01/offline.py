"""Read T03 only. Compare full precision records exactly and tables at export precision."""
from collections import defaultdict
from pathlib import Path
import pandas as pd
from online import GROUPS, KEYS, ROOT, D, np, r
from study import gates, margins, tables
from interface import Sensor, original, enqueue

HERE = Path(__file__).parent
c = r.c


def check_table(name,rows):
    ref = pd.read_csv(D/(name+'.csv'),dtype=str,keep_default_na=False)
    for row in rows:
        candidates = ref[(ref.slot==row['slot'])&(ref.branch==row['branch'])]
        for k in ('gate','window','key','horizon','limit'):
            if k in row and name in ('recovery','room'):
                value = row[k]
                candidates = candidates[candidates[k]==(value if isinstance(value,str) else '%.10g'%value)]
        assert len(candidates)==1,(name,row)
        for k,value in row.items():
            want = candidates.iloc[0][k]
            if isinstance(value,(str,bool,np.bool_)):
                assert str(value)==want,(name,k,value,want)
            elif np.isnan(value):
                assert not want
            else:
                assert '%.10g'%value==want,(name,k,value,want)


def replay(job):
    speed,m,b = job.split('-')
    v = float(speed)
    path = ROOT/job
    assert (path/'DONE').read_text()=='G actual_joint_position'
    z = c.read(path)
    assert not z['wind'].any()
    steps = len(z['source'])
    assert steps==(1800 if m=='base' else 1200)
    assert not z['clipped'].any() and not z['limited'].any()
    for i,case in enumerate(c.CASES[m]):
        ident = dict(slot=f'{v}-{case}',branch=b)
        sensor = Sensor(v,m,i,b)
        queue,rows = [],[]
        for n in range(steps):
            samples = [{k:z[k][j] for k in KEYS} for j in range(max(0,8*n-7),8*n+1)]
            o = sensor.publish(samples,i)
            raw,u = original(o,sensor.trim)
            src,received = enqueue(queue,o,u,sensor.trim,b=='J')
            rows.append(dict(obs=o.values,window=[o.left,n/60,o.valid],raw=raw,calc=u,
                             source=src,received=received,ages=o.ages))
        data = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
        ages = data.pop('ages')
        for k,x in data.items():
            np.testing.assert_array_equal(x,z[k][:,i],err_msg=k)
        np.testing.assert_allclose(z['t'][:,i],np.arange(steps*8+1)/480,rtol=0,atol=1e-8)
        q = np.arange(steps)/60
        for j,(ids,pub) in enumerate(sensor.clock.values()):
            if j>=ages.shape[1]:
                break
            ix = np.searchsorted(pub,q+1e-12,side='right')-1
            use = ix>=0
            assert (ids[ix[use]]<=np.flatnonzero(use)*8).all()
            np.testing.assert_array_equal(ages[:,j],np.where(use,q-ids[ix]/480,np.nan))
        src = np.arange(steps) if b=='J' else r.dispatch(steps//60)[1][
            np.searchsorted(r.dispatch(steps//60)[3],np.arange(steps)*8,side='right')-1]
        np.testing.assert_array_equal(data['source'],src)
        req = data['calc'][src].repeat(8,0)
        np.testing.assert_array_equal(req,z['request'][:,i])
        f,rud,l,h = z['target'][:,i].astype(float).T
        err = abs(np.c_[f,(l+h)/2,(l-h)/2,rud]-req).max(0)
        assert max(err)<1e-6
        output = defaultdict(list)
        score = c.evaluate(z,v,m,i,output)
        check_table('ledger',[dict(**ident,**score)])
        if m=='base':
            check_table('straight',[dict(**ident,**output['straight'][0])])
        a = pd.DataFrame(output['beats'])
        gates(a,v,m,score,ident)
        margins(a,v,m,ident)
        yield dict(**ident,steps=steps,firstValid=q[np.flatnonzero(data['window'][:,2])[0]],
                   held=int(sum(np.diff(src)==0)),exact=True,
                   ageMax_ms=' '.join('%.5f'%x for x in np.nanmax(ages,0)*1000),
                   decodeError=' '.join('%.5g'%x for x in err),
                   **{k:score[k] for k in ('event','old_cross_track','valid','safe','passed')})


if __name__=='__main__':
    from test import clocks
    clocks()
    rows = [row for job in GROUPS for row in replay(job)]
    for name in ('recovery','room'):
        check_table(name,tables[name])
    pd.DataFrame(rows).to_csv(HERE/'offline.csv',index=False)
    print('OK',len(rows),sum(row['steps'] for row in rows))
