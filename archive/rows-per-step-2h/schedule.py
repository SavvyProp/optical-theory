"""Chronological row masks and the delayed 1:8 native output interface."""
import numpy as np

C_MM_PS = .299792458
NATIVE_NG = 2.2
FIBER_NG = 1.468


def plan(fold, slot_ps=180., offset_stride=1, fiber_levels=0, fiber_interface_db=.75,
         propagation_db_cm=.036, dense_pitch_mm=.010):
    """Interleave up to 8 destinations between adjacent frequency offsets.

    A single shared output reassembler sees R consecutive offset groups, with
    offset_stride destinations inside each group. One subsequent 1:8 demux
    aligns the completed native outputs using fixed, shared delays.
    """
    stride = offset_stride
    if fold not in (1,2,4) or stride not in (1,2,4,8) or fiber_levels not in (0,1,2,3):
        raise ValueError("Invalid row timing or external output-delay selection")
    if slot_ps <= 0 or fiber_interface_db < 0:
        raise ValueError("Invalid output delay parameters")
    destination = np.arange(8)
    dest_index = (destination//stride)*(stride*fold) + destination%stride
    index = dest_index[:,None] + stride*np.arange(fold)[None,:]
    np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(8*fold))
    # Delay the early branch before each next split, longest shared arm first.
    steps = np.array([dest_index[4],dest_index[2],dest_index[1]])
    copies = np.array([1,2,4])
    lag_ps = slot_ps * steps
    early = (destination[:,None] & np.array([4,2,1])) == 0
    np.testing.assert_allclose(early @ lag_ps, (dest_index[-1]-dest_index)*slot_ps)
    external = np.arange(3) < fiber_levels
    onchip_mm = lag_ps*C_MM_PS/NATIVE_NG
    external_mm = lag_ps*C_MM_PS/FIBER_NG
    arm_loss = np.where(external, 2*fiber_interface_db + external_mm*.0002/1000.,
                        onchip_mm*propagation_db_cm/10)
    fiber_ports = int(2*copies[external].sum())
    onchip_delay = float(np.sum(copies[~external]*onchip_mm[~external]))
    return dict(offset_stride=stride, fiber_levels=fiber_levels, slot_index=index.tolist(),
        destination_loss_db=(early@arm_loss).tolist(), delay_steps_by_level=steps.tolist(),
        onchip_destination_delay_mm=onchip_delay, data_fiber_ports=fiber_ports,
        aggregate_fiber_mm=float(np.sum(copies[external]*external_mm[external])),
        destination_area_mm2=onchip_delay*dense_pitch_mm+fiber_ports*.0381,
        max_destination_delay_ps=float(lag_ps.sum()), issue_floor_ns=8*fold*slot_ps/1000)
