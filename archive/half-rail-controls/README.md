# Controls for choosing the active half-rail reader

The comparison starts from the full-rail conjugated-output reader with two gain guides and holds the 1024 input coordinates, native optical port, four-word step, matrix ensemble and pump accounting fixed. Changing only the number of concurrent rows produces a 530-guide machine. The 16-slot passive delay network is a poor match to its reduced row bank. Fewer spatial preamps, a tapped input store with four-slot bursts and shorter optical tracks recover much of the expected area saving. The active selection has 512 DFG guides, eight input gain guides and two shared output gain guides. [Pre-selection full rail](../2026-12-01-before-half-rail/results/complex-dot-3h/conjugate-output/validation/split-gain-1024.json) · [Selected half rail](../../half-rail/README.md)

| Configuration | Nonlinear guides | Packed mm² | fJ/complex MAC at 96 reads | Full-field RMS after one / two stages | Weakest local gain |
|---|---:|---:|---:|---:|---:|
| Full rail, source control | 1,042 | 373.99 | 8.78 | 20.1% / 29.3% | −0.058 dB |
| [Half rail, row count changed alone](matched-forward-cascade.json) | 530 | 321.60 | 22.94 | 23.8% / 34.3% | −0.223 dB |
| [Half rail, four-slot bursts with longer switches and matrix guides](burst4-confirmation.json) | 522 | 210.93 | 11.42 | 24.3% / 34.0% | −0.612 dB |
| [Compact half rail, one output gain guide](compact4-confirmation.json) | 521 | 187.65 | 9.57 | 28.2% / 39.4% | −0.512 dB |
| [Selected compact half rail, two output gain guides](../../half-rail/evidence/forward-cascade.json) | 522 | 190.70 | 10.26 | 27.0% / 38.4% | −0.269 dB |
| [Higher input gain with one output guide](balance1-confirmation.json) | 521 | 191.62 | 7.23 | 30.2% / 41.0% | −0.912 dB |

The extra output gain guide costs about 3.1 mm² relative to the compact single-guide control and improves the weakest loaded gain. The lower energy in the last row comes with a larger brightness deficit and field error. No row is a system optimum across all criteria. All rows above use the same seed, two independently programmed stages, eight vectors, 16 propagation nodes and finite-period output routing. The 96-read energy amortizes the captured cold and steady injections.

A separate fixed-drive trim on the selected two-guide output design gave +0.113 dB weakest gain, 11.44 fJ/complex MAC and 27.9% / 43.2% field RMS on the comparison panel. A fresh pair of matrices at the nominal setting reproduced 10.26 fJ and 26.9% / 38.4% field RMS. A proposed two-output version of the higher-input-gain control terminated before producing a receipt and has no reported score. [Gain-trim receipt](gain-trim.json) · [Independent nominal replay](../../half-rail/evidence/independent-forward.json)

The ten `*-result.json` files are the initial three-vector screens on seed 928331. They vary spatial input reuse, number of temporal taps, electrode length, matrix length and gain distribution. These receipts include their exact parameters. [Example tapped input with eight-slot bursts](burst8-result.json) · [Example two-slot compact schedule](compact2-result.json) · [Transposed-program read for the matched passive control](matched-backward.json)

To replay a control, pass its full JSON to the [system runner](../2026-12-01-before-half-rail/results/complex-dot-3h/system_run.py) with the stored simulation settings. For the active design, use the [short reproduction commands](../../half-rail/README.md#reproduction).
