"""Port gain, symmetric loss noise and installed-clock cost contracts."""
import unittest
from unittest.mock import patch

import numpy as np
import replay_gain as rg


class GainTest(unittest.TestCase):
    def test_loss_gain_loss_symmetry(self):
        for pre in (1.,.7,.01):
            for post in (1.,.8,.04):
                for g in (1.,1.4,3.):
                    for nsp in (1.,2.5):
                        result=rg.added_photons(pre,g,post,nsp)
                        self.assertGreaterEqual(result,0.)
                        self.assertAlmostEqual(.5*pre*g*post+result,.5+nsp*(g-1)*post)
        self.assertEqual(rg.added_photons(1.,1.,1.,1.),0.)

    def test_emission_with_distributed_internal_loss(self):
        self.assertAlmostEqual(rg.internal_ase(1.,2.,1.),2*np.log(10)/10)
        g=1.25
        q=np.log(g);a=np.log(10)/10
        z=(np.arange(1000)+.5)/1000
        integrated=2.5*(q+a)*np.mean(np.exp(q*(1-z)))
        self.assertAlmostEqual(2.5*(g-1)+rg.internal_ase(g,2.5,1),integrated,places=7)
        self.assertEqual(rg.internal_ase(1.,2.,0.),0.)

    def test_photon_loading(self):
        self.assertEqual(rg.gross_gain(1.5,0.,1.),1.5)
        self.assertEqual(rg.gross_gain(1.5,5.,5.),1.25)
        self.assertAlmostEqual(rg.gross_gain(1.5,1e10,1.),1.,places=9)
        self.assertEqual(rg.SOA(signal_net_db=.12).sites,128)
        self.assertEqual(rg.SOA(signal_net_db=.12,partial_net_db=.2).sites,256)
        self.assertAlmostEqual(6.7*32.7*rg.SOA(partial_net_db=.1).sites*1000/1024**2,26.744384765625)
        for kwargs in (dict(esat_pj=0),dict(bias_mw=0),dict(nsp=.9),dict(signal_net_db=-.1)):
            with self.assertRaises(ValueError):rg.SOA(**kwargs)

    def test_length_and_loss(self):
        cfg=dict(material_card='reference_low_loss_fig2_gvd',length_mm=.75,rf_mm=4.5,extra_native_return_db=.01)
        s=rg.SOA(signal_net_db=.12)
        opt,b,credit=rg.budget_routes(cfg,'monolithic_place_spiral',s)
        self.assertAlmostEqual(b['native_spool_mm']['signal']-b['remaining_spool_mm']['signal'],1.5)
        self.assertEqual(b['native_spool_mm']['partial'],b['remaining_spool_mm']['partial'])
        self.assertAlmostEqual(credit[0],.036*1.5/10)
        self.assertEqual(credit[1],0.)
        self.assertEqual(opt['extra_native_return_db'],.01)
        with self.assertRaises(ValueError):rg.budget_routes(cfg,'monolithic_place_spiral',rg.SOA(signal_net_db=.1,equivalent_flight_mm=25))

    def test_representative_profile_inverts_conjugated_input(self):
        a=rg.SOA(signal_net_db=.3,signal_program_net_db=.1,initial_signal_reference_pj=1.,linewidth_enhancement=2.)
        amp=.97;guide=.99;n=66
        p=rg.signal_profile(a,amp,guide,n)
        g0=10**((.3+a.insertion_db)/10);transmission=10**(-a.insertion_db/10);programmed=10**(.1/10)
        energy=1.;true=1.+0j
        for k in range(n):
            self.assertAlmostEqual(abs(p[k]*true.conjugate()-1),0.,places=12)
            g=rg.gross_gain(g0,energy,1.)
            true*=np.sqrt(g*transmission/programmed)*np.exp(-1j*np.log(g/g0))
            energy*=amp**2*guide*g*transmission/programmed

    def test_program_recalibration_keeps_physical_channel(self):
        class Box: pass
        def one(programmed):
            soa=rg.SOA(signal_net_db=.23,signal_program_net_db=programmed)
            with patch.object(rg.replay,'Array',Box):cls=rg.active_array(soa,[0.,0.])
            o=object.__new__(cls); o.passes=66; o.gain_return_calls=0
            o.coupling=10**(-soa.insertion_db/20);o.FS=o.norm=1.;o.bright=1/rg.replay.HPJ
            # Only the compiler's assumed lap transfer changes; the passive physical port is fixed.
            amp=10**((programmed-.32)/20)
            return o.passive_return(np.ones((1,1,3),complex),0,amp,True)
        np.testing.assert_allclose(one(.23),one(-.2),rtol=1e-13,atol=1e-13)
        with self.assertRaises(ValueError):_ = rg.SOA(signal_net_db=.2,signal_program_net_db=.3).programmed

    def test_passive_terminal_and_optical_phase(self):
        # An explicit four-visit fixture isolates the gain site from the DFG program.
        class Box:
            def passive_return(self,field,arm,amp,training):return field*amp
        soa=rg.SOA(signal_net_db=.1,linewidth_enhancement=3.)
        with patch.object(rg.replay,'Array',Box):
            cls=rg.active_array(soa,[0.,0.])
        o=object.__new__(cls)
        o.passes=4;o.gain_return_calls=0;o.coupling=10**(-soa.insertion_db/20)
        o.FS=o.norm=1.;o.bright=1/rg.replay.HPJ
        for k in range(4):
            amp=.98
            v=o.passive_return(np.ones((1,1,1),complex),0,amp,True).item()
            w=o.passive_return(np.ones((1,1,1),complex),1,amp,True).item()
            self.assertEqual(w,amp)
            if k==3:self.assertEqual(v,amp)
            else:
                self.assertLess(abs(v),amp)
                self.assertGreater(abs(v.imag),0.)
        self.assertEqual(o.gain_return_calls,8)


if __name__=='__main__':unittest.main()
