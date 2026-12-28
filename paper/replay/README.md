# Guide to the numerical outputs

Run the [offline replay](../README.md) from the supplement directory. All paths below are relative to the chosen output directory.

| Paper | Output | Calculation |
| --- | --- | --- |
| Fig. 1 | `prototype_geometry.pdf`, `axis_exchange.csv` | Two-expert loss and exact axis exchange. |
| Fig. 2, Sec. V.C | `rates.pdf`, `rates.csv` | Signed projected trajectories, common fitting windows and secant slopes. |
| Fig. 3, Appendix E | `split.pdf` | Transverse crossover on a balanced trajectory. |
| Fig. 4, Sec. VI.E | `split_rates.pdf`, `spectra.csv` | Within-pair spectra, angular loss responses and longitudinal relaxation. |
| Fig. 5, Sec. VII.B | `radial_steps.pdf`, `controls.csv`, `step_limits.csv` | Rotated controls and frozen stability boundaries. |
| Fig. 6, Appendix C | `reflection.pdf` | Reflected probes, separate prediction and coupled relaxation. |
| Fig. 7, Appendix G | `transfer.pdf`, `transfer.csv`, `pool_subsets.csv` | Source-mode transfer, restricted coupling and upper bounds on pooled coupling. |
| Table II, Appendix F | `table_II.csv`, `retention_summary.csv`, `retention_arms.csv` | Six-step retentions, errors and signed trajectories. |

`check.log` contains the numerical comparisons. Each calculation also has its own log. Table II reports percentages. The unrounded retention files use fractions. The model measurements are conditional on the specified samples and perturbation spaces. Replaying the numerical reductions reuses those measurements. For independent acquisition, see [the protocols](PROTOCOLS.md) and [the split solver](../REBUILD.md).
