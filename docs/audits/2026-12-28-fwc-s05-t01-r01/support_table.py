from plan import *

g['candidate']=g.phase0.notna()
g['run']=g['rank']>0
g['fit']=g.index.isin(train.index)
g['near87']=g['8.7']&g.run
g['near925']=g['9.25']&g.run
g['full']=g.ready & g.source
g['all']=1
g['over5']=g.f0>5
for j in range(4):
    g['bin'+str(j)]=g.bin.eq(j)&g.run
cols='all hist cmd candidate source bridge full scoreOK posOK attOK rateOK eligible available context 8.7 9.25 run near87 near925 fit bin0 bin1 bin2 bin3 over5'.split()
g['flight']=g.groupby('date').key.rank(method='dense').astype(int)
a=g.groupby(['date','flight','family','group'])[cols].sum().reset_index()
save(a,'coverage')
print(g.groupby(['family','group'])[cols].sum().to_string())
print(g[g.run].groupby('date')[['bin0','bin1','bin2','bin3','near87','near925']].sum())
audit=pd.read_pickle(L/'audit').set_index('i')
audit['tas']=z.tas
audit['roll']=z.roll0
audit['pitch']=[R.from_quat(data[i]['q']).as_euler('xyz',degrees=True)[1] for i in audit.index]
audit['wind']=[np.linalg.norm(data[i]['wind']) for i in audit.index]
audit['HallAge']=(z.t-z.H)/1000
audit['changed30']=[not z.at[i,'slow'] and data[i]['late']!=data[i]['phi'] for i in audit.index]
audit['wtMissing']=~audit.wt
numeric='speed tas wind pitch roll f seed page qage wage fage eage double age HallAge'.split()
x=audit.groupby(['day','slow'])[numeric].agg(['min','median','max'])
x.columns=['_'.join(c) for c in x.columns]
save(x.join(audit.groupby(['day','slow'])[['changed30','wtMissing','motorMiss','tailMiss']].sum()).reset_index(),'conditions')
print(audit[numeric].describe().T.to_string(),audit[['changed30','motorMiss','tailMiss']].sum())
test=json.loads((L/'check/test.json').read_text())
assert test["flags"]==0
for name in ("restore","duplicate","swap"):
    row=test[name][-1]
    assert row["euler"]<=.01 and row["velocity"]<=.002 and row["omega"]<=.004
save(pd.concat([pd.DataFrame(v).assign(case=k) for k,v in test.items() if isinstance(v,list)]),'cut')
