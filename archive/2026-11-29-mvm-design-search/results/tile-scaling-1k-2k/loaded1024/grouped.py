"""Compensate known restoring-guide gains in the programmed matrix for a serial pump."""
from physical import Config, SerialPump


def grouped_engine(base):
    class GroupedBank(base):
        def __init__(self, c, matrix, device, *, o, ch):
            teeth = c['native_lines']
            cfg = Config(modes=c['banks'], teeth=teeth, parallel=1, bright=c['bright'],
                         gain_db=c['gain_db'], trim_db=c['trim_db'], cap_db=c['cap_db'],
                         samples_per_tooth=c['fs']/teeth, min_samples=c['fs'], spacing_ghz=c['pitch'],
                         code='flat', noise=c['noise'], vacuum=c['source_vacuum'],
                         slot_ps=max(200.,2300./c['pitch']),terminal_pad=4.,terminal_roll=2.)
            calibration = SerialPump(cfg,device,opa=o,chain=ch)
            super().__init__(c,calibration.row_factors[:,None]*matrix,device,o=o,ch=ch)
            for cell in self.gain_cell.cells:
                cell.out_filter = self.out_h
    return GroupedBank
