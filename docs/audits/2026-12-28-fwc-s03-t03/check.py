from dataclasses import asdict
from pathlib import Path
import numpy as np
import audit as a
from flapping_bot.physics.tail_aero import select_tail_model

OUT = Path(__file__).resolve().parent


def candidate(model, source):
    assert str(model.cfg) == a.C0['tail']
    expected = asdict(a.CFG)
    for key in ('left_elevon','right_elevon','rudder'):
        assert expected[key]['deflection_sign'] == -1
        expected[key]['deflection_sign'] = 1.
    g = select_tail_model(model, version='G', deflection_source=source)
    assert g.version == 'G' and asdict(g.cfg) == expected and str(model.cfg) == a.C0['tail']
    return g


def test_source():
    import pytest
    with pytest.raises(ValueError):
        candidate(a.MODEL, 'command')


def run():
    old = a.MODEL
    g = candidate(old,'actual_joint_position')
    # Keep T02 input paths intact. Redirect its geometry writer only.
    def table(name, header, rows):
        import csv
        if (OUT/(name+".csv")).exists():
            import io
            buf = io.StringIO()
            writer = csv.writer(buf,lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
            assert buf.getvalue()==(OUT/(name+".csv")).read_text()
            return
        with (OUT/(name+'.csv')).open('x') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header.split())
            writer.writerows(rows)
    a.table = table
    rows = []
    flip = [0,2,1,4,3,6,5,8,7,10,9]
    for key,phase,v,w,b,geom,archive in a.states(*a.geometry()):
        j = b+a.STEP*a.DELTA
        a.MODEL = old
        baseline,c = a.production(v,w,j)
        if archive is not None:
            a.check('archive',c[0]-archive,1e-5)
        a.MODEL = g
        for tag,x in [('same',j),('mirror',-b+a.STEP*a.DELTA)]:
            parts,total = a.production(v,w,x)
            net = 0
            for s,r,h,i in zip(a.SURF,parts,baseline,[None,0,1,None,2]):
                ang = np.zeros(11) if i is None else x[:,i]
                *_,ch,raw,alpha,fm = a.planar(s,v,w,ang)
                a.check('chord',ch-r.chord_axis_b.numpy(),1e-11)
                a.check('load',fm-np.hstack([r.force_b,r.moment_b_about_com]),1e-11)
                if i is not None and tag=='same':
                    a.check('geometry_rad',geom[:,i]-ang,2e-6)
                if tag=='mirror':
                    a.check('face',fm[flip]-np.hstack([h.force_b,h.moment_b_about_com]),1e-11)
                net = net+fm
            a.check('sum',net-total,1e-11)
            if tag=='mirror':
                a.check('mirror',total[flip]-c,1e-11)
                for z in [total,c]:
                    z[1:] -= z[0]
                a.check('odd',(total+c)[1::2]-(total+c)[2::2],1e-11)
                a.check('even',(total-c)[1::2]+(total-c)[2::2],1e-11)
            for label,y,z in zip(a.LABEL,c,total):
                rows.append([key,phase,tag,label,*((np.r_[y,z]*np.tile([1,-1,-1],4)))])
    table('loads','state phase bias case '+' '.join(m+k for m in ['C','G'] for k in 'Fx Fy Fz Mx My Mz'.split()),rows)
    print(a.err)


if __name__=='__main__':
    run()


def test_candidate():
    model = candidate(a.MODEL, 'actual_joint_position')
    assert model is not a.MODEL
    assert model.cfg.fixed_horizontal == a.MODEL.cfg.fixed_horizontal
    assert model.cfg.fixed_vertical == a.MODEL.cfg.fixed_vertical


def test_delivered_pairs():
    import pandas as pd
    from pulse import metrics
    p = pd.read_csv(OUT/'pairs.csv')
    c = pd.read_csv(OUT.parent/'2026-12-26-t04/pulse.csv')
    c = c[c.kind=='paired'].set_index(['V','quarter','h','channel'])
    assert len(p)==2*4*3*4*7*2
    for (v,k,axis,h),part in p.groupby(['V','step','axis','h']):
        values = part.set_index(['model','kind'])[metrics]
        pos,neg = [values.loc['G',sign].values for sign in '+-']
        np.testing.assert_allclose((pos-neg)/2,values.loc['G','odd'],atol=2e-9)
        np.testing.assert_allclose((pos+neg)/2,values.loc['G','even'],atol=2e-9)
        for sign,opposite in zip('+-','-+'):
            inferred = (values.loc['G',sign]-values.loc['cross',sign]).values
            inferred[-3:] *= -1
            np.testing.assert_allclose(inferred,c.loc[v,k//32,h,axis+opposite][metrics].values.astype(float),
                                       atol=2e-8,rtol=2e-7)
