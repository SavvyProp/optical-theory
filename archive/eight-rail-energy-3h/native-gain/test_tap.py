"""Verify the coherent sum, terminated port, tapped emission and fixed profile."""
import unittest
import numpy as np
import tap_soa as t


class TapTests(unittest.TestCase):
    def test_unitary_ports_and_quantum_noise(self):
        tap=t.Tap(fraction=.1,coupler_loss_db=.1,bypass_loss_db=.025,relative_phase_rad=.11)
        access=10**(-1/20);g0=t.gain_needed(tap,access,.25)
        for gs in (1.,g0*.8,g0):
            a,b=t.ports(tap,access,gs,g0,3.)
            power=tap.splitter**2*((1-tap.fraction)*tap.bypass_amp**2+tap.fraction*access**2*gs)
            self.assertAlmostEqual(abs(a)**2+abs(b)**2,power)
            n=(gs-1)*access*tap.fraction*tap.splitter
            self.assertGreaterEqual(.5*(1-abs(a)**2)+n,0.)
        clean=t.Tap(fraction=.1,coupler_loss_db=0.,bypass_loss_db=0.)
        a,b=t.ports(clean,1.,1.,1.,0.)
        self.assertAlmostEqual(abs(a-1),0.);self.assertAlmostEqual(abs(b),0.)
        tap=t.Tap();a,b=t.ports(tap,access,g0,g0,3.)
        self.assertAlmostEqual(20*np.log10(abs(a)),.25)

    def test_fixed_conjugated_profile(self):
        s=t.rg.SOA(signal_net_db=.24,signal_program_net_db=.15,initial_signal_reference_pj=.17,linewidth_enhancement=2.)
        tap=t.Tap();amp=.98;gp=.99;cal=t.calibration(s,tap,amp,gp,66)
        e=s.initial_signal_reference_pj;access=10**(-s.insertion_db/20);g0=t.gain_needed(tap,access,.24)
        prefix=1.+0j
        for w in cal:
            self.assertAlmostEqual(abs(w*prefix.conjugate()-1),0.,places=12)
            a,_=t.ports(tap,access,t.rg.gross_gain(g0,e,s.esat_pj),g0,s.linewidth_enhancement)
            ratio=a/10**(.15/20);prefix*=ratio;e*=amp**2*gp*abs(ratio)**2


if __name__=='__main__':unittest.main()
