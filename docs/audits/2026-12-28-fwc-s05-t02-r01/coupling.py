"""Signed daily kinematic errors for checking cancellation across days."""
from design import root,pd,save

data=[]
for version in ['old','selected']:
    a=pd.read_pickle(root/version)
    a=a[(a.wind=='Wt')&((a.rud==0)|(a.branch=='4'))&~a.fail].copy()
    a['noseUp']=a.pitch>0
    group=['group','rud','ms','day']
    cols='s0 diff0 Q rollTerm yawTerm pitchInt pitch closure q qRMSE noseUp totalMy tailMy'.split()
    daily=a.groupby(group+['key'])[cols].mean().groupby(group).mean()
    data.append(daily.reset_index().assign(version=version))
save(pd.concat(data),'coupling')
