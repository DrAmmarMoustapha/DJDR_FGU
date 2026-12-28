"""Numerical and protocol regression tests. No private data required."""
import unittest
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from sklearn.ensemble import ExtraTreesRegressor
from data import A,S,M,ORDER,Batch,decide,feasible,delays
from model import signals, topk, threshold, features, replay
from scheduler import alternatives, mobius, estimate, monitor, route, shift_stats
from evaluate import instability
from analysis import holm, mc, cross_ci


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(45)
        self.batch=Batch('test','AAA','2014J',28,
            pd.DataFrame(dict(num_of_prev_attempts=np.zeros(20),studied_credits=np.ones(20))),
            self.rng.poisson(.5,size=(20,5,29)))
        self.pred=dict(coef=self.rng.normal(size=33),intercept=.3,threshold=.3,rate=.2)

    def test_inclusion_exclusion(self):
        g=self.rng.normal(size=32)
        g[0]=0
        exact=[sum((-1)**(len(s)-len(u))*g[i] for i,u in enumerate(S)
                   if set(u)<=set(s)) for s in S[1:]]
        np.testing.assert_allclose(mobius(g),exact,atol=1e-12)

    def test_impossible_high_order(self):
        q=self.rng.normal(size=31)
        mask=M.sum(1)<=2
        np.testing.assert_allclose((q*(ORDER<=2))@A[mask].T,q@A[mask].T)

    def test_complement(self):
        g=np.array([float({0,1,2}<=set(s)) for s in S])
        q=mobius(g)
        self.assertEqual(q[ORDER<=2].sum(),0)
        self.assertEqual(q[ORDER==3].sum(),1)

    def test_all_masks_and_costs(self):
        for arm in ('unit','age','unequal'):
            lag=np.array([[0,7,14,2,0]])
            c,ok=feasible(lag,arm,3)
            self.assertFalse(ok[0,M[:,0]|M[:,4]].any())
            self.assertTrue((c[ok]<=3).all())

    def test_rounding_and_ties(self):
        lag=np.ones((1,5))
        c,ok=feasible(lag,'unit',2)
        self.assertEqual(decide(np.zeros_like(c),c,ok)[0],0)
        self.assertEqual(decide(np.minimum(c,1),c,ok)[0],1)

    def test_free_feeds(self):
        lag=np.array([[0,2,0,0,0]])
        mu=self.rng.normal(size=(5,1,32))
        acts,c,ok,full=alternatives(mu,mu*0,lag,'unit',1)
        self.assertEqual(c[0,full[0]],1)
        self.assertEqual(acts['robust'][0],full[0])
        self.assertTrue(ok[0,full[0]])

    def test_tied_quota(self):
        p=np.ones((3,7))
        rank=np.arange(7)[::-1]
        self.assertTrue(topk(p,rank,.2)[:,-1].all())
        self.assertEqual(topk(p,rank,.2).sum(),3)
        self.assertEqual(topk(p,rank,.1).sum(),0)
        self.assertTrue(threshold(p[0],.2)>1.)

    def test_hidden_change(self):
        b=self.batch
        lag=np.array([[3,5,7,9,12]])
        z,u,old,_=signals(b,self.pred,lag)
        for j,h in enumerate(lag[0]):
            b.daily[:,j,-h:]+=1000
        after=signals(b,self.pred,lag)
        for v,w in zip((z,u,old),after):
            np.testing.assert_allclose(v,w,rtol=0,atol=0)

    def test_logit_identity(self):
        lag=np.array([[1,5,14,3,0]])
        fixed,f=features(self.batch)
        _,_,old,delta=signals(self.batch,self.pred,lag)
        for i,s in enumerate(S):
            view=np.column_stack([fixed]+[f[0 if j in s else lag[0,j],:,j] for j in range(5)])
            np.testing.assert_allclose(old[0]+M[i]@delta[0],view@self.pred['coef']+.3,atol=1e-12)

    def test_replay(self):
        r=replay(self.batch,self.pred,3,701)
        self.assertTrue((r['losses'][:,:,-1]==0).all())
        self.assertEqual(r['losses'].shape,(2,9,32))

    def test_reproducible_delays(self):
        b=self.batch
        lag,_=delays(b,'common',0,701)
        self.assertEqual(len(set(lag)),1)
        np.testing.assert_array_equal(lag,delays(b,'common',0,701)[0])

    def test_drift_bounds(self):
        x=np.ones((20,12))
        spec=shift_stats(x)
        score,high,flag=monitor(x,spec,True)
        self.assertFalse(high.any())
        self.assertTrue(flag.all())
        self.assertLessEqual(monitor(1e8*x,spec,False)[0].max(),6.)

    def test_fallback(self):
        a=dict(oldest=np.array([2,3,4]), robust=np.array([5,6,7]))
        route(a,np.array([True,False,False]),np.array([True,True,False]))
        np.testing.assert_equal(a['guarded'],[2,6,4])

    def test_ensemble_covariance(self):
        z=self.rng.normal(size=(20,3))
        forest=ExtraTreesRegressor(n_estimators=5,random_state=42,min_samples_leaf=3).fit(
            z,self.rng.normal(size=(20,31)))
        mu,sd=estimate(forest,z)
        views=np.stack([t.predict(z) @ A.T for t in forest.estimators_])
        np.testing.assert_allclose(mu[-1],views.mean(0),atol=1e-10)
        np.testing.assert_allclose(sd[-1],views.std(0),atol=1e-7)

    def test_stability(self):
        self.assertAlmostEqual(instability(np.array([[1],[0],[1]])),2/3)
        self.assertEqual(instability(np.ones((3,5))),0)

    def test_t_and_holm(self):
        x=self.rng.normal(size=30)
        self.assertAlmostEqual(mc(x)[-1],ttest_1samp(x,0).pvalue)
        np.testing.assert_allclose(holm([.03,.001,.08,np.nan]),[.09,.004,.16,np.nan],equal_nan=True)
        self.assertTrue(np.isnan(mc(np.zeros(30))[-1]))

    def test_cluster_bootstrap(self):
        m=np.ones((2,3,4))
        m[1]=0
        ci=cross_ci(m,np.array([0,0,1,2]),100,self.rng)
        np.testing.assert_allclose(ci,[[100,100],[0,0]])


if __name__=='__main__':
    unittest.main()
