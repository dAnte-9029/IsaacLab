"""Day summaries. No paths or per-log samples in the exported tables."""
from stats import *

a=load('end')
m=a[(a.group=='mixed')&(a.wind=='Wt')&(a.ms==500)&a.ok]
sel=main[(main.group=='mixed')&(main['rank']<=2)]
d=m[(m.rud==10)&m.i.isin(sel.index)]
delta=[]
for kind in ['COM','long','late']:
    ids=d[d.tag==kind].i.unique()
    y=d[d.i.isin(ids)&d.tag.isin(['G',kind])]
    for c in primary:
        p=y.pivot(index=['day','key','i'],columns=['tag','branch'],values=c)
        base=p['G'].M.abs()-p['G']['4'].abs()
        alt=p[kind].M.abs()-p[kind]['4'].abs()
        change=(p[kind]['4']-p['G']['4']).abs()
        delta.append(pd.DataFrame(dict(base=base,alt=alt,change=change,flip=(base*alt<0).astype(float))).reset_index().assign(test=kind,metric=c))
save(daily_mean(pd.concat(delta),['test','metric'],['base','alt','change','flip']).reset_index(),'sensitivity_gain')

flags=load('flags')
drive=load('flags',['drive'])
print('extra',len(flags[~flags.tag.isin(['G','N','alt'])]),len(drive))
assert len(drive)<=10
if len(drive):
    x=flags[(flags.tag=='G')&(flags.wind=='Wt')&(flags.rud==10)&(flags.branch=='4')&flags.i.isin(drive.i)]
    cmp=pd.concat([x,drive])
    cmp['lagAbs']=cmp.peakLag.abs()
    cmp['failed']=cmp.fail.notna().astype(float)
    save(daily_mean(cmp,['tag'],['lagAbs','cycleGrowth','qRMSE','failed']).join(cmp.groupby(['tag','day']).size().rename('n')).reset_index(),'measured')
    print(cmp.groupby('tag')[['lagAbs','cycleGrowth','qRMSE']].mean())
for c in primary:
    p=m[m.tag.isin(['G','N','alt'])].pivot(index=['day','key','i'],columns=['tag','rud','branch'],values=c)
    p1=p['G',0,'4']-p['G',0,'M']
    p2=p['alt',0,'4']-p['alt',0,'M']
    print(c,'opposed responses',sum(p1*p2<0),'of',len(p1))
    for rud in [-10,10]:
        print('vs NM',rud,(p['N',0,'M'].abs()-p['G',rud,'4'].abs()).groupby(level=[0,1]).mean().groupby(level=0).mean().mean())

cut=load('cuts',['eval','pilot'])
cut=cut[(cut.step==0)&cut.group.eq('mixed')&cut.wind.eq('Wt')&cut.branch.eq('M')]
for j in range(2,5):
    cut['deg'+str(j)]=np.degrees(cut['joint'+str(j)])
save(daily_mean(cut,['tag','rud'],['deg2','deg3','deg4','joint_velocity2','joint_velocity3','joint_velocity4','governed']).reset_index(),'initial')

x=load('end',['pilot','eval'])
x=x[x.ok]
x[['abs_'+c for c in primary]]=x[primary].abs()
x=x[(x.ms<=200)|(x.group.str.startswith('motor'))]
save(mean(x,model,primary+['abs_'+c for c in primary]+['turn','hz','climb']).reset_index(),'horizons')
print('start-end')
print(pd.read_csv(OUT/'timing.csv').query("wind=='Wt' and tag=='G' and rud==10 and branch=='4'").round(4).to_string(index=False))
