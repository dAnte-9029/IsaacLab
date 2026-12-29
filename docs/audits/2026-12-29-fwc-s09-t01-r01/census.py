from register import np,pd,HERE


def enough(z):
    return (z.groupby('day').key.nunique()>=2).sum()


def save(out,name,rows):
    z = pd.DataFrame(rows)
    assert not {'i','t','key','flight','slot'} & set(z)
    z.to_csv(out/(name+'.csv'),float_format='%.8g',index=False,mode='x')


def census(z,out):
    rows = []
    m = z[z.mixed]
    for name,g in [('work',z),('history',z[z.P]),('mixed',m),('P',m[m.P]),('A',m[m.A]),
                   ('J',m[m.J]),('D1',m[m.D]),('S',z[z.S]),('record',z[z.S & z.E]),
                   ('R',z[z.R]),('B',m[m.B]),('Afull',m[m.span==1])]:
        for day in [*sorted(z.day.unique()),'all']:
            u = g if day=='all' else g[g.day==day]
            rows.append(dict(layer=name,day=day,windows=len(u),flights=u.key.nunique(),
                             sufficient=enough(u),spanMin=u.span.min(),spanMax=u.span.max(),
                             ageMaxMs=u.age.max(),attMaxMs=u.att.max(),wn=u.wn.min(),en=u.en.min(),
                             half=u.half.min(),wg=u.wg.max(),eg=u.eg.max(),turn=u.turn.min(),
                             record=u.record.min(),qgap=u.qgap.max(),egap=u.egap.max(),
                             first=u.front.min(),second=u.back.min(),points=u.n.min(),
                             edge=u.edge.sum(),B=u.B.sum(),pure=u.pure.sum(),full=(u.span==1).sum()))
    save(out,'support',rows)
    assert enough(z[z.S])>=4 and enough(z[z.R])>=4
    assert z.S.equals(z.mixed) and len(m)==24 and z.R.sum()==23 and m.B.sum()==23
