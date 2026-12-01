from unittest import TestCase
import numpy as np
from area import row_layout,selector_stride
from tagged_dfg import dfg,finite_native
from packed import weak_basis


class PhysicsTests(TestCase):
    def test_three_wave_photon_invariants(self):
        rng=np.random.default_rng(18)
        states=[.1*(rng.normal(size=64)+1j*rng.normal(size=64)) for _ in range(3)]
        a,b,c=dfg(states,.23,8)
        np.testing.assert_allclose(abs(a)**2+abs(c)**2,abs(states[0])**2+abs(states[2])**2,atol=1e-11)
        np.testing.assert_allclose(abs(b)**2+abs(c)**2,abs(states[1])**2+abs(states[2])**2,atol=1e-11)

    def test_nonbinary_width_uses_true_selector_spacing(self):
        self.assertEqual(selector_stride(14),16)
        self.assertLess(weak_basis(14,2,1)['full_complex_cascade_rel'],1e-12)

    def test_resident_weight_train_is_independent_of_number_of_vectors(self):
        cases=[row_layout(64,k,packed_rows=4,resident_matrix_train=True) for k in (4,256)]
        self.assertEqual(cases[0]['area_mm2'],cases[1]['area_mm2'])
        self.assertEqual(cases[0]['data_and_accumulator_roundtrip_ps'],320.)
        self.assertEqual(cases[0]['pump_return_ps'],5120.)

    def test_passive_finite_filter_is_contracting(self):
        rg=np.random.default_rng(71);x=rg.normal(size=(4,128))+1j*rg.normal(size=(4,128))
        y=finite_native(x,32,32,1,rg,False,.5,.125)
        self.assertTrue(np.all(np.linalg.norm(y,axis=1)<=np.linalg.norm(x,axis=1)))

    def test_parity_model_keeps_both_photon_invariants_under_mismatch(self):
        from parity_dfg import modal_dfg
        rng=np.random.default_rng(430)
        q,b,p=[.1*(rng.normal(size=(2,4,16))+1j*rng.normal(size=(2,4,16))) for _ in range(3)]
        for eps,phase in ((0.,0.),(.05,.15)):
            u,v,w=modal_dfg(q,b,p,.17,6,eps,phase)
            for full,entry in ((u,q),(v,b)):
                np.testing.assert_allclose(np.sum(abs(full)**2+abs(w)**2,axis=0),np.sum(abs(entry)**2+abs(p)**2,axis=0),atol=2e-11)

    def test_passive_read_reduces_only_its_active_bank(self):
        from parity_dfg import area
        from tagged_dfg import Setting
        from dataclasses import replace
        base=Setting(width=32,group=4,amplifier_parallelism=4,output_guard_center=.55)
        switched=replace(base,passive_accumulator=True)
        full=area(base)['full']['area_mm2'];cheap=area(switched)['full']['area_mm2']
        self.assertAlmostEqual(full-cheap,4.875)
        self.assertGreater(area(switched,True)['full']['area_mm2'],cheap)
