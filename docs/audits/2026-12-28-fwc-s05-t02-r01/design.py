from plan import K, F, centers, main, train, days, data, g, L, OUT, pd, np, os, Path

root=Path(os.environ['T02_DIR'])
tables=root/'tables'
maps=pd.read_csv(OUT/'maps.csv').set_index('day').loc[days]
windows=main[main.family=='500']
assert [d[-2:] for d in days]=='06 11 12 13 14 28'.split()
assert windows.group.value_counts().to_dict()=={'mixed':48,'small':22,'diff+':12,'diff-':12}
assert windows.ready.all() and windows.source.all() and not windows.bridge.any()
assert windows.part.eq('dev').all() and train.index.isin(windows.index).all()
for d in days:
    a=train[train.date!=d]
    assert len(a)==30 and a.date.nunique()==5 and set(a.key).isdisjoint(windows[windows.date==d].key)
    np.testing.assert_allclose(maps.loc[d,['a','b','L','R','rud']],np.r_[F.loc[d],centers[d]])
    assert tuple(maps.loc[d,['kL','kR']])==K[int(maps.at[d,'best'])]!= (0,0)

def tasks(mode,chosen):
    if mode=='fit':
        for d in days:
            for i in train.index[train.date!=d]:
                for b in (-4,-2,2,4):
                    yield i,d,0,0,'Wt',str(b)
    else:
        for i,d in windows.date.items():
            if chosen[d]==0: continue
            if mode=='nm':
                yield i,d,0,0,'Wt',str(chosen[d])
            else:
                for rud in (-10,10):
                    for wind in ('Wt','W0'):
                        yield i,d,int(maps.at[d,'best']),rud,wind,str(chosen[d])

def save(frame,name):
    frame.to_csv(tables/(name+'.csv'),index=False,float_format='%.8g',mode='x')
