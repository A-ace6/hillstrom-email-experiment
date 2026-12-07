import unittest
import numpy as np

from analysis import binary_delta, boot_means, holm


class ExperimentTests(unittest.TestCase):
    def test_effect_sign_and_scale(self):
        diff, lo, hi, p = binary_delta(150,10000,100,10000,.025)
        self.assertAlmostEqual(diff*1000,5)
        self.assertLess(lo,diff)
        self.assertGreater(hi,diff)
        self.assertLess(p,.05)
        d2,l2,h2,_=binary_delta(100,10000,150,10000,.025)
        np.testing.assert_allclose([d2,l2,h2],[-diff,-hi,-lo])

    def test_holm_keeps_input_order(self):
        np.testing.assert_allclose(holm([.04,.009,.02]),[.04,.027,.04])

    def test_bootstrap_includes_zero_spenders(self):
        samples=boot_means(np.array([0.,0.,0.,4.]),np.random.default_rng(21))
        self.assertAlmostEqual(float(samples.mean()),1,delta=.04)
        self.assertIn(0,samples)
