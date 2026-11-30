"""Offline numerical and plotting checks (no Yahoo request required)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import real_data as r


class TestRealData(unittest.TestCase):
    def test_returns(self):
        price = pd.Series([100., 110., 99.])
        np.testing.assert_allclose(r.make_returns(price), np.log([1.1, .9]))

    def test_markov(self):
        a = np.array([[.9,.1],[.2,.8]])
        np.testing.assert_allclose(r.expected_duration(a), [10,5])
        np.testing.assert_allclose(r.stationary_distribution(a), [2/3,1/3])
        self.assertTrue(np.isnan(r.stationary_distribution(np.eye(2))).all())
        self.assertTrue(np.isinf(r.expected_duration(np.eye(2))).all())

    def test_labels(self):
        labels, ok = r.label_states(np.array([.002,-.002,0]), np.array([.0001,.0004,.000025]))
        self.assertTrue(ok)
        self.assertEqual(labels, {0:'Bull',1:'Bear',2:'Sideways'})
        labels, ok = r.label_states(np.array([.001,.002,.003]), np.array([.0001,.0004,.000025]))
        self.assertFalse(ok)
        self.assertNotIn('Bull', labels.values())

    def test_statistics_and_plots(self):
        index = pd.bdate_range('2020-01-01', periods=9)
        rets = np.array([-.01,-.02,.002,.003,.01,.02,.01,-.005])
        price = pd.Series(100*np.exp(np.r_[0,np.cumsum(rets)]), index=index)
        states = [0,0,1,1,2,2,2,0]
        labels = {0:'Bear',1:'Sideways',2:'Bull'}
        daily = pd.DataFrame(dict(adjusted_close=price.iloc[1:], log_return=rets, state_id=states,
                                  regime=[labels[i] for i in states]))
        a = np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
        runs = r.regime_runs(daily)
        self.assertEqual(runs.trading_days.tolist(), [2,2,3,1])
        summary, counts, empirical = r.summarize_regimes(daily,runs,a,np.array([1,0,0]),
                                                        np.array([-.01,0,.01]),np.array([.0004,.00001,.0001]),labels)
        self.assertEqual(counts.sum(), 7)
        self.assertEqual(counts.sum()-np.trace(counts),3)
        self.assertAlmostEqual(summary.empirical_probability.sum(),1)
        self.assertAlmostEqual(summary.empirical_avg_duration.iloc[0],1.5)
        self.assertTrue(np.isnan(summary.complete_avg_duration.iloc[0]))
        np.testing.assert_allclose(empirical.sum(1),1)
        criteria = pd.DataFrame({'states':[2,3,4],'AIC':[15,12,14],'BIC':[17,16,18]})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            r.make_plots(price,daily,summary,a,criteria,labels,{i:r.COLORS[n] for i,n in labels.items()},p)
            self.assertEqual(len(list(p.glob('*.png'))),11)
            import json
            sim = p/'sim.json'
            sim.write_text(json.dumps(dict(labels=['Bull','Bear','Sideways'],transition_matrix=a.tolist(),
                                           emission_means=[.01,-.01,0],emission_variances=[.0001,.0004,.00001])))
            self.assertEqual(r.compare_simulation(sim,summary,a,labels,p),'matching labels')
            result = pd.read_csv(p/'simulation_comparison.csv')
            np.testing.assert_allclose(result.difference_emission_mean,0)
            source = p/'results'
            source.mkdir()
            pd.DataFrame(dict(state=['Bull','Bear','Sideways'],true_mean=[.01,-.01,0],
                              estimated_mean=[.01,-.01,0],true_variance=[.0001,.0004,.00001],
                              estimated_variance=[.0001,.0004,.00001])).to_csv(source/'parameter_results.csv',index=False)
            np.savetxt(source/'true_transition_matrix.csv', a, delimiter=',')
            np.savetxt(source/'estimated_transition_matrix.csv', a, delimiter=',')
            note = r.compare_repository_simulation(summary,a,labels,p,p,root=p)
            self.assertIn('matching labels',note)
            self.assertTrue((p/'12_simulation_transition_comparison.png').exists())
            self.assertTrue((p/'estimated_simulation_comparison.csv').exists())



if __name__ == '__main__':
    unittest.main()
