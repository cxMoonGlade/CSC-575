# Implementation checks before confirmation

After the first development run, independent review identified missing rejection of nonfinite interval starts and nonmonotonic frame centres. These checks were added without changing valid-input predictions. The initial development output and its source are retained in `results/onset_mechanisms/development_initial`; the development run is repeated and compared before freezing.

The implemented nearest-onset rule breaks equal-distance ties toward the earlier onset. Onsets exactly at a shared cell endpoint are excluded. This clarifies the existing deterministic rule; it does not introduce a new selection criterion.

No new confirmation prediction has been inspected at this stage. The experiment factors, parameter grids and outcomes remain those in the initial protocol.
