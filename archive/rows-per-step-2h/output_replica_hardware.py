"""Independent unitary and occupied-area checks for repeated row product words."""
import json
from pathlib import Path
import numpy as np
from output_optics import RAILS,T_PS,C_MM_PS,GROUP_INDEX

HERE=Path(__file__).resolve().parent


def replica_hardware(words,buses,burst=8,after_both_banks=False):
    """Replace the final on-chip butterfly coupler, preserving every output.

    Before its final coupler exactly one of the old tree's two ports is bright
    in an original slot, selected by the preceding half-burst. Each DFT is
    normalized on optical field amplitudes. Counts use minimal passive
    rectangular trees and include the change in downstream spatial fanout.
    """
    q=words
    if q not in (2,3) or burst<2 or burst&(burst-1) or buses<q:
        raise ValueError("Requires a live binary temporal butterfly and populated spatial arms.")
    old_sizes=[len(range(p,buses,2)) for p in range(2)]
    parents=old_sizes if after_both_banks else [buses]
    groups=np.array([len(range(p,sz,q)) for sz in parents for p in range(q)])
    if (groups==0).any():
        raise ValueError("This accounting assumes every output subgroup drives a physical bus.")
    F=np.exp(2j*np.pi*np.outer(np.arange(q),np.arange(q))/q)/np.sqrt(q)
    np.testing.assert_allclose(F.conj().T@F,np.eye(q),atol=1e-12)
    phases=[]
    power=[]
    rms_product=[]
    for slot in range(burst):
        entry=(slot//(burst//2))%2
        if after_both_banks:
            # A separately split old temporal port starts with the field of
            # that port, with its prior half-burst sign and 1/sqrt(2) power split.
            one=F*F[:,0][None,:]/np.sqrt(2.)
            temporal=np.concatenate((one,(-1)**entry*one))
        else:
            temporal=F*F[:,entry][None,:]
        phases.append((np.angle(temporal)/np.pi).tolist())
        split=np.repeat(temporal/np.sqrt(groups)[:,None],groups,axis=0)
        power.append(float(np.sum(abs(split)**2)))
        # Clear every field phase in a DFG product using the same nonzero
        # phase on the high-band pump. No pass drops a spatial output.
        product=split.conj()*np.exp(1j*np.angle(split))
        rms_product.append(float(np.max(abs(product.imag))))
    # Two q-port DFTs comprise q(q-1) two-port couplers. Remove the old
    # 2:2 terminal, and reduce spatial fanouts from B-2 to B-q couplers.
    if after_both_banks:
        # Single-input three-way splitter takes two couplers; the receiving
        # tritter takes three. Six populated subtrees replace the original two.
        front=2*((q-1)+q*(q-1)//2)
        delta_spatial=2-2*q
    else:
        front=q*(q-1)-1
        delta_spatial=2-q
    total_couplers=RAILS*(front+delta_spatial)
    diff_mm=len(parents)*RAILS*q*(q-1)/2*T_PS*C_MM_PS/GROUP_INDEX
    mean_inverse=len(parents)*q*np.dot(groups,groups)/buses**2
    result=dict(word_copies=q,physical_row_buses=buses,subtrees=groups.tolist(),
        arrangement='independent pulse combiner at each old bank' if after_both_banks else 'replaces final temporal butterfly coupler',
        first_half_and_second_half_input_ports=[0,1],burst=burst,
        copy_phase_over_pi_by_slot_group_word=phases,power_summed_over_all_bus_words=power,
        largest_spurious_imaginary_product=max(rms_product),
        per_copy_amplitude_relative_to_single_equal_bus=(np.sqrt(buses)/(q*np.sqrt(len(parents)*groups))).tolist(),
        front_gain_for_average_copy_brightness_db=float(10*np.log10(q)),
        mean_inverse_power_penalty_of_unequal_groups_at_restored_brightness=float(mean_inverse),
        additional_temporal_couplers=RAILS*front,change_spatial_tree_couplers=RAILS*delta_spatial,
        total_added_2x2_couplers=total_couplers,total_added_delay_mm=diff_mm,
        maximum_extra_coupler_depth_before_spatial_tree=(2 if q==2 else 5) if after_both_banks else (1 if q==2 else 5),
        differential_delay_arms_to_phase_trim=len(parents)*RAILS*(q-1),
        # The q=3 DFTs can be fabricated as fixed 3-coupler meshes. Optional
        # independent phase adjusters on their internal arms are separate.
        optional_internal_mesh_trim_budget=0 if q==2 else 6*RAILS)
    for name,pitch,site,trim in [('dense',.010,.0012,.003),('component',.020,.60/7,.06)]:
        base=pitch*diff_mm+site*total_couplers
        result[name+'_area_mm2']=base
        result[name+'_area_mm2_with_each_extra_delay_trim']=base+trim*result['differential_delay_arms_to_phase_trim']
        result[name+'_area_mm2_with_delay_and_mesh_trim_budget']=base+trim*(
            result['differential_delay_arms_to_phase_trim']+result['optional_internal_mesh_trim_budget'])
    np.testing.assert_allclose(power,1.,atol=2e-15)
    return result


if __name__=='__main__':
    rows=[replica_hardware(q,b,n,each) for q in (2,3) for b in (17,33,66,132)
          for n in (2,8) for each in (False,True)]
    (HERE/'output_replica_hardware.json').write_text(json.dumps(rows,indent=1)+'\n')
