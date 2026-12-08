# Code for `paper/main.tex`

| file | what |
|---|---|
| `aet_wdm_analyses.ipynb` | the three analyses (executed, with outputs); figures go to `../paper/figures/` |
| `aet_wdm_analyses.py` | percent-format source of the notebook (`python make_notebook.py` regenerates the `.ipynb`) |
| `aet_wdm.py` | noise model, closed-form TDI-2 covariance, pytdi simulation, FD/WDM likelihoods, jexplore driver |
| `mc_bias_check.py` | Monte-Carlo of Analysis 1 over independent realisations (`python mc_bias_check.py N SEED0 OUT`) |
| `fill_paper_numbers.py` | writes the results table / dense-FD timings of the paper from `results/summary.json` |
| `diagonal_likelihood.ipynb` | WDM likelihood in diagonal form (branch `diagonal-likelihood`): checks of the identity `K_tm = 4 K_oms - 32 Psi^2` and of the closed-form eigenvalues against pytdi, 3x3 vs diagonal likelihood on cells and on every pixel (values, cost, posteriors); results in `results/diagonal_likelihood.json`, chains in `results/diag_chains.npz`, figures `results/diag_*.pdf` (not inline) |
| `diagonal_likelihood.py` | percent-format source of that notebook (`python make_notebook.py diagonal_likelihood.py diagonal_likelihood.ipynb`) |
| `breathing_basis.ipynb` | the breathing AET basis: link deformations `eps_ij(t)` of the ESA orbits from `data/esa_trailing_orbits_2yr.h5` (Chebyshev model, how static the triangle is over a chunk), first-order basis vs exact frequency by frequency over the year, residual WDM pixel correlations for a basis frozen per chunk of 2.84 h to 30 days, and 3x3 vs diagonal likelihood on every pixel (exact basis; first-order basis on 4-h and 1-day chunks; rotation only; equal-arm AET); results in `results/breathing_basis.json`, chains in `results/breathing_chains.npz`, paper figures `orbits_breathing.pdf`, `breathing_residuals.pdf`, `corner_breathing.pdf` |
| `breathing_basis.py` | percent-format source of that notebook (`python make_notebook.py breathing_basis.py breathing_basis.ipynb`) |
| `data/esa_trailing_orbits_2yr.h5` | two years of ESA trailing orbits (lisaorbits 3.0.3 `OEMOrbits`, TCB light travel times every 1e4 s); read by `aet_wdm.ltt_from_h5`, identical (2e-13 s) to `OEMOrbits.from_included("esa-trailing")`, which the cached simulations were made with |

**Diagonal form.** For any frozen delays the TM and OMS geometric factors of the closed form satisfy
`G_tm = 4 G_oms - 32 diag(Psi^2)` with `Psi_X = |G_X| sin(w L2) sin(w L3)` (and cyclically), so one basis per
frequency (per WDM pixel), independent of `A` and `P`, diagonalises the covariance:
`v_j^T C v_k = delta_jk (P^2 S_oms + kappa_j A^2 S_tm)`.  In `aet_wdm.py`: `tdi2_delta`, `analytic_basis`
(closed-form basis and `kappa_j`), `kappa_closed_form` (the cubic of the paper), `sym3_eigh` (closed-form 3x3
eigen-decomposition), `simdiag` (exact basis of window-averaged pixel/cell covariances), `project_diag`,
`make_loglik_eig` (diagonal likelihood) and `make_loglik_full_lapack` (LAPACK reference, for timing).

**Breathing AET.** The geometric matrix `W = Upsilon^-1 K Upsilon^-1 / 8` of the diagonal form is a sum of one
2x2 block per arm, `sin^-2(theta_k) [[1, -cos theta_k], [-cos theta_k, 1]]` on the two channels that share arm `k`.
At first order in the arm deformations `eps_k = Lbar_k / L - 1` (`L` the mean arm) its eigenvectors are
`u_T = t + h(theta) eps`, `u_pm = d_pm - h(theta) (eps . d_pm) t`, with `d_pm` the pair `(X-Y)/sqrt2`, `(X+Y-2Z)/sqrt6`
rotated by `psi = atan2(eps_(1), eps_(2)) / 2` and `h = (1-c)^2 theta / (3 sqrt3 c s)`; the basis is `v = Upsilon^-1 u`
(`aet_wdm.breathing_basis`).  `Upsilon` must be kept exact.  In `aet_wdm.py`: `load_orbits_h5`, `ltt_from_h5`,
`arm_deformations`, `chebyshev_model`, `breathing_basis`, `breathing_eigenvalues`, `chunk_centres`, `residual_corr`.

**Environment.** `.venv` is a virtualenv layered on the conda env `globalfit`
(`--system-site-packages`) that only adds `pytdi==2.2.1`. The notebooks use the Jupyter kernel `aet-wdm`
(registered for the user with `.venv/bin/python -m ipykernel install --user --name aet-wdm
--display-name "Python (AET WDM venv)"`); in VS Code pick that kernel or the interpreter `.venv/bin/python`.
If the repository is moved, the venv's scripts and the kernelspec keep the old path: re-run the
`ipykernel install` line and replace the old path in `.venv/bin/*` and `.venv/pyvenv.cfg`.

**Running.** `.venv/bin/python -m nbconvert --to notebook --execute --inplace aet_wdm_analyses.ipynb`
takes about 7 minutes with the cached simulations in `data/` (set `REGENERATE = True` in the
notebook, or delete `data/*.npz`, to redraw the noise: about 5 more minutes).

**Diagonal vs 3x3 (ESA orbits, 32 walkers, 1 557 528 pixels per channel, 22-core CPU).** One evaluation: 3x3
cofactors ~139 ms, diagonal form ~81 ms (with one logarithm of the product of the three eigenvalues; three
logarithms take ~313 ms), 3x3 LAPACK 176 s; value and gradient 6.9 s vs 0.32 s; MCMC 790 s vs 330 s.  Posteriors:
identical with the exact pixel basis, within 0.03 sigma with the closed-form basis; taking the eigenvalues at the
band centre instead of window-averaging the projected covariance biases `A` by -3.7 sigma.
