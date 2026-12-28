import unittest
import numpy as np
import analyze as a


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=a.archive()
        cls.tables=a.windows(*cls.data)

    def test_frame(self):
        # Local forward after negative y pitch points upward.
        q=np.array([np.cos(.1),0,-np.sin(.1),0])
        self.assertGreater(a.rot(q)[2,0],0)
        w=np.array([0,0,1,0,0,0])
        self.assertEqual((a.shift(w,[1,0,0])*a.SIGN)[4],1)
        r=np.array([1.,2.,3.])
        a.close(a.shift(a.shift(w,r),-r),w)

    def test_clock(self):
        e=self.data[0]
        a.close(e[1:]*a.DT,np.array([.25,.5,1,2,3])/3.601909,atol=4e-6)
        x=a.integral(np.array([2.,4.,1.]))
        a.close(a.sample(x,1.25),3*a.DT)
        a.close(a.sample(x,1),2*a.DT)
        a.close(a.sample(np.arange(5.)**2,2.25,True),2.25**2)

    def test_closure(self):
        c=self.tables['closure']
        branch=c[c.slot.isin(a.NAMES)]
        self.assertLess(branch.res.abs().max(),.00024)
        self.assertLess(branch.fixed_res.abs().max(),.00054)
        for k,g in c.groupby(['mode','end','axis']):
            x=g.set_index('slot')
            cols='change net res fixed fixed_res left right tail drag force transfer couple gravity'.split()
            for i,p in enumerate('MS'):
                a.close(x.loc[p,cols].astype(float), (x.loc[a.NAMES[i+4],cols]-x.loc[a.NAMES[i+2],cols]).astype(float),atol=1e-14)
        for _,g in c.groupby(['slot','axis']):
            a.close(g.net.iloc[:6].cumsum(),g.net.iloc[6:],atol=1e-13)
        for k,g in self.tables['bodies'].groupby(['mode','end','slot']):
            h=c[(c['mode']==k[0])&(c.end==k[1])&(c.slot==k[2])&(c.axis=='up')]
            a.close(g.spinUp.sum()+g.orbitUp.sum(),h.change.item(),atol=1e-14)

    def test_support(self):
        w=self.data[-2]
        a.close((w['force']+w['transfer'])[...,3:],0,atol=1e-15)
        a.close(w['couple'][:,3],0)
        self.assertTrue((w['couple'][:,2,4]<0).all())
        s=self.tables['screen']
        a.close(s.U,s.iloc[:,6:12].max(axis=1))
        self.assertEqual(a.decision(dict(x=3,y=1),[],1),('-','-'))
        self.assertEqual(a.decision(dict(x=6,y=4),[],1)[1],'-')
        self.assertEqual(a.decision(dict(x=7,y=4),[dict(x=-7,y=4)],1)[1],'-')

    def test_missing(self):
        with np.load(a.DATA/'run.npz') as z:
            for key in ('parts','bomega'):
                with self.assertRaisesRegex(ValueError,key):
                    a.require({k:z[k] for k in z.files if k!=key})


if __name__=='__main__':
    unittest.main()
