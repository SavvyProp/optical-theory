"""Check conversion, spectral coverage and spontaneous-emission limits of the conditional estimate."""
from math import log
import unittest
from bounds import calculate,gain_noise,interpolate,pump_price


class DopedDelayBounds(unittest.TestCase):
    def test_pump_units_and_safe_spectrum(self):
        raw=pump_price(128,21.,6.7,1.,0.)
        self.assertAlmostEqual(raw['fj_mac'],128*.021*6.7e-9*1e15/1024**2)
        self.assertEqual(interpolate(2.,[(1.,3.),(3.,5.)]),4.)
        with self.assertRaises(ValueError):interpolate(4.,[(1.,3.),(3.,5.)])

    def test_net_gain_compensates_internal_and_external_loss(self):
        n=gain_noise(0.,1.,0.,0.,0.,0.)
        g=10**(.15/10)
        self.assertAlmostEqual(n['photons_per_complex_mode_per_lap'],g-1.)
        self.assertAlmostEqual(n['photons_per_complex_mode_after_passive_final'],g**65-1.)
        extra=gain_noise(0.,1.,.5,0.,0.,0.)['photons_per_complex_mode_per_lap']
        self.assertAlmostEqual(extra/(g-1),(.15+.5)/.15)

    def test_scanned_band_and_residual_credit(self):
        d=calculate();s=d['small_signal_5nw_comb']['1540'];pump=d['static_pump']
        self.assertAlmostEqual(s['sixty_five_lap_differential_db'],s['one_lap_ripple_db']*65)
        self.assertLess(s['teeth_inside_other_device_1532_1555nm_window'],132)
        loss=pump['perfect_residual_recovery_assuming_5db_pump_loss']['consumed_fraction']
        self.assertAlmostEqual(-10*log(1-loss,10),5.)


if __name__=='__main__':unittest.main()
