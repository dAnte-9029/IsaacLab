"""Anonymous CSV only. Uses the standard library."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
def read(name):
    with (root/(name+'.csv')).open() as file:
        for row in csv.DictReader(file):
            for k,v in row.items():
                if k not in ['day','wind','span','item','mode','kind','point']:
                    row[k] = float(v) if v else None
            yield row

def key(r):
    return r['day'],r['wind'],r['span']

def check(a,b):
    assert abs(a-b)<2e-6,(a,b)

def total(row,names):
    return sum(row[k] for k in names.split())

def audit():
    z = {key(r):r for r in read('segments')}
    p = {(*key(r),r['item']):r for r in read('impulse')}
    h = {(*key(r),r['item']):r for r in read('beats')}
    assert len(z)==118
    terms = 'initial minus feedback eps relative config attitude RD algebra'
    for k,r in z.items():
        check(total(r,terms),r['Q'])
        check(total(r,'Q roll yaw defect'),r['theta'])
        check(total(r,'cut carry inside'),r['Q'])
        check(total(r,'minus feedback'),r['net'])
        for name in 'minus feedback net'.split():
            check(r[name+'Prior']+r[name+'New'],r[name])
        for col in 'front right up roll pitch yaw'.split():
            def val(item):
                return p[*k,item][col]
            check(val('Rstate')-val('RI'),val('Rneed'))
            check(val('Ractual')+val('Reps'),val('Rneed'))
            check(val('FI')-val('RI'),val('feedback'))
            check(val('proj')+val('body')+val('arm'),val('feedback'))
            check(val('net')+val('Feps'),val('Fstate')-val('Rstate'))
        for suffix,axis in [('X','front'),('U','up')]:
            check((p[*k,'net'][axis]+p[*k,'Feps'][axis])/.90415+r['offset'+suffix]+r['RD'+suffix],r['dv'+suffix])
        if k[-1]=='beat':
            for col in ['mean','re','im']:
                check(sum(h[*k,x][col] for x in terms.split()),h[*k,'dq'][col])
    for wind in ['Wt','Wbeta']:
        for name in ['early','mid','main','late','all']:
            rows = [r for (_,w,s),r in z.items() if w==wind and name==s]
            assert len(rows)==6
            print(wind,name,' '.join(f'{k}={mean(r[k] for r in rows):+.5f}'
                  for k in 'minus feedback net Q theta dvX dvU'.split()))

if __name__=='__main__':
    audit()
