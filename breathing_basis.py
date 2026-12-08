# %% [markdown]
# # Breathing AET: a diagonalising basis that follows the orbits
#
# Companion of `paper/main.tex` (Secs. "Diagonal form" and "Breathing AET", App. "First-order
# basis").  Along the ESA orbits the three arms are all different and change slowly.  Over a few
# hours the constellation is a static triangle with three deformed arms.  For such a frozen triangle
# the purely geometric matrix of the diagonal form is a sum of one $2\times2$ block per arm,
#
# $$\boldsymbol B=\sum_k\frac{1}{\sin^2\theta_k}\begin{pmatrix}1&-\cos\theta_k\\-\cos\theta_k&1\end{pmatrix}
# \ \text{on the two channels that share arm }k,$$
#
# the same in TDI 1 and TDI 2.  Its eigenvectors, expanded to first order in the arm deformations, give
# a basis that diagonalises the noise for every $(A,P)$: the A, E, T of the normalised variables
# $X/\Upsilon_X$, $Y/\Upsilon_Y$, $Z/\Upsilon_Z$, with $\Upsilon_X=\Delta_X^{1/2}=|G_X|\sin\theta_2\sin\theta_3$, rotated by the
# orientation $\psi(t)$ of the quadrupole deformation of the triangle in the A--E plane, plus a small
# T admixture.  For $\epsilon_{ij}\to0$ it reduces to XYZ $\to$ AET.
#
# This notebook:
# 1. reads the six light travel times of the ESA orbits from `data/esa_trailing_orbits_2yr.h5`,
#    models the link deformations $\epsilon_{ij}(t)=d_{ij}(t)/L-1$ and measures how long the triangle
#    can be treated as static;
# 2. checks the first-order basis against the exact one, at every frequency and over the year;
# 3. measures the residual correlations of the WDM pixel covariance when the basis is computed once
#    per chunk of duration $\tau$ (from one WDM time bin to a month);
# 4. compares the $3\times3$ WDM likelihood with the diagonal one in the exact basis and in the
#    first-order basis on 4-hour chunks (values, MAP, posteriors), on the ESA-orbit data of Analysis 2.

# %%
import json
import os
import time
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import corner
from scipy.interpolate import CubicSpline

import aet_wdm as aw

warnings.filterwarnings("ignore", message=".*preferred interpolation.*")

HERE = os.path.abspath(os.getcwd())
DATA = os.path.join(HERE, "data")
RES = os.path.join(HERE, "results")
FIG = os.path.abspath(os.path.join(HERE, "..", "paper", "figures"))
COL = {"wdm": "#2a78d6", "fd": "#eb6834", "ctl": "#1baf7a", "ink": "#52514e", "grid": "#e1e0d9",
       "pur": "#8c5bd6", "red": "#c0392b"}
mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10,
    "axes.labelsize": 10, "legend.fontsize": 8.5, "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.8, "xtick.color": COL["ink"], "ytick.color": COL["ink"],
    "axes.labelcolor": "#0b0b0b", "axes.grid": True, "grid.color": COL["grid"],
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
})
print("jax", jax.__version__, jax.devices(), " CPU threads", os.cpu_count())

grid = aw.Grid(dt=10.0, nt=3072, nf=1024)
M_LO, M_HI, N_FCELL, N_TCELL, EDGE = 2, 512, 100, 48, 12
medges = aw.log_edges(M_LO, M_HI, N_FCELL)
THETA_TRUE = np.array([aw.A_TRUE, aw.P_TRUE])
PRIOR_LO, PRIOR_HI = np.array([0.1, 0.1]), np.array([100.0, 100.0])
ltt_esa = aw.ltt_from_h5()                     # same year as the simulation of Analysis 2
OUT = {}

# %% [markdown]
# ## 1. The ESA orbits: six link deformations
#
# The file holds two years of TCB light travel times every $10^4$ s (lisaorbits 3.0.3, `OEMOrbits`).
# It is the orbit the simulations of `aet_wdm_analyses.ipynb` were made with
# (`OEMOrbits.from_included("esa-trailing")`): we check this first.  The analysed year starts
# 10 days after the first sample.  With $L(t)$ the mean of the three arms at time $t$, we use the
# six link deformations $\epsilon_{ij}=d_{ij}/L-1$, the three arm deformations
# $\epsilon_k=\bar L_k/L-1$ (summing to zero), the quadrupole components
# $\epsilon_{(1)}=(\epsilon_1-\epsilon_2)/\sqrt2$, $\epsilon_{(2)}=(\epsilon_1+\epsilon_2-2\epsilon_3)/\sqrt6$, their modulus
# $\epsilon_{\rm Q}$, and the orientation $\psi=\tfrac12\,\mathrm{atan2}(\epsilon_{\rm A},\epsilon_{\rm E})$ of the A--E pair of the
# breathing basis, measured from A, with $\epsilon_{\rm A}=(\epsilon_3-\epsilon_1)/\sqrt2$ and
# $\epsilon_{\rm E}=(\epsilon_1-2\epsilon_2+\epsilon_3)/\sqrt6$ the deformation projected like A and E.

# %%
from lisaorbits import OEMOrbits  # noqa: E402

orb = OEMOrbits.from_included("esa-trailing")
t_file, ltt_file = aw.load_orbits_h5()
tchk = np.linspace(0, grid.T, 997) + 1234.5
diff_lisaorbits = float(np.abs(ltt_esa(tchk) - orb.compute_ltt(orb.t_init + aw.DAYS_AFTER_INIT * 86400 + tchk)).max())
print(f"orbit file vs lisaorbits 'esa-trailing' at off-grid times: max |d_ij difference| = {diff_lisaorbits:.1e} s")

dfm = aw.arm_deformations(ltt_file)
td = (t_file - t_file[0]) / 86400
y0, y1 = aw.DAYS_AFTER_INIT, aw.DAYS_AFTER_INIT + grid.T / 86400
in_year = (td >= y0) & (td <= y1)
eps_l, eps_a = dfm["eps_link"], dfm["eps"]
updown = np.abs(eps_l[:, [0, 1, 2]] - eps_l[:, [5, 4, 3]])         # 12-21, 23-32, 31-13
rate = np.abs(np.gradient(eps_l, t_file, axis=0))
curv = np.abs(np.gradient(np.gradient(eps_l, t_file, axis=0), t_file, axis=0))
orb_out = dict(L_mean_s=float(dfm["L"].mean()), L_range_s=[float(dfm["L"].min()), float(dfm["L"].max())],
               L_range_year_s=[float(dfm["L"][in_year].min()), float(dfm["L"][in_year].max())],
               eps_link_range_year=[float(eps_l[in_year].min()), float(eps_l[in_year].max())],
               eps_arm_max_year=float(np.abs(eps_a[in_year]).max()),
               eq_range_year=[float(dfm["eq"][in_year].min()), float(dfm["eq"][in_year].max())],
               updown_max=float(updown.max()), rate_max_per_s=float(rate.max()),
               curvature_max_per_s2=float(curv.max()), diff_vs_lisaorbits_s=diff_lisaorbits)
print(f"mean arm L = {orb_out['L_mean_s']:.4f} s (range {orb_out['L_range_s'][0]:.4f}-{orb_out['L_range_s'][1]:.4f};"
      f" analysed year {orb_out['L_range_year_s'][0]:.4f}-{orb_out['L_range_year_s'][1]:.4f})")
print(f"analysed year: eps_ij in [{100*orb_out['eps_link_range_year'][0]:.2f}, {100*orb_out['eps_link_range_year'][1]:.2f}] %,"
      f" |eps_k| <= {100*orb_out['eps_arm_max_year']:.2f} %, eps_Q in [{100*orb_out['eq_range_year'][0]:.2f},"
      f" {100*orb_out['eq_range_year'][1]:.2f}] %")
print(f"up/down links: max |eps_ij - eps_ji| = {orb_out['updown_max']:.1e};"
      f"  max |d eps/dt| = {orb_out['rate_max_per_s']:.1e} /s;  max |d2 eps/dt2| = {orb_out['curvature_max_per_s2']:.1e} /s^2")

# Chebyshev model of the six eps_ij over the analysed year
cheb = {}
for deg in (6, 8, 10, 12, 16, 20):
    _, ev = aw.chebyshev_model(t_file[in_year], eps_l[in_year], deg)
    cheb[deg] = float(np.abs(ev(t_file[in_year]) - eps_l[in_year]).max())
print("Chebyshev series over the year, max |residual| vs degree:", {k: f"{v:.1e}" for k, v in cheb.items()})
orb_out["chebyshev_max_resid_year"] = cheb

# how static is the triangle over a chunk of duration tau? (fine grid, centred chunks)
tf = np.arange(0, grid.T, 300.0)
lf = ltt_esa(tf)
df_ = aw.arm_deformations(lf)
psi_u = 0.5 * np.unwrap(2 * df_["psi"])
chunks = {"WDM bin (2.84 h)": grid.delta_t, "4 h": 4 * 3600.0, "1 day": 86400.0,
          "7.6 days (one cell)": 64 * grid.delta_t, "30 days": 30 * 86400.0}
stat = {}
for name, tau in chunks.items():
    tc = aw.chunk_centres(tf, tau)
    dc = aw.arm_deformations(ltt_esa(tc))
    de = np.abs(df_["eps_link"] - dc["eps_link"]).max()
    dpsi = np.abs(0.5 * np.angle(np.exp(2j * (df_["psi"] - dc["psi"])))).max()   # psi is defined mod pi
    stat[name] = dict(tau_s=tau, max_delta_eps=float(de), max_delta_psi_deg=float(np.degrees(dpsi)))
    print(f"{name:20s}: max |eps_ij(t) - eps_ij(chunk centre)| = {de:.1e},  max |psi - psi_centre| = {np.degrees(dpsi):.2f} deg")
orb_out["chunks"] = stat
OUT["orbits"] = orb_out

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.0))
lab = {"12": r"$\epsilon_{12}$", "23": r"$\epsilon_{23}$", "31": r"$\epsilon_{31}$",
       "13": r"$\epsilon_{13}$", "32": r"$\epsilon_{32}$", "21": r"$\epsilon_{21}$"}
cols = {"12": COL["wdm"], "21": COL["wdm"], "23": COL["fd"], "32": COL["fd"], "31": COL["ctl"], "13": COL["ctl"]}
for i, l in enumerate(aw.LINKS):
    ax[0].plot(td, 1e2 * eps_l[:, i], color=cols[l], ls="-" if i < 3 else (0, (2, 2)), lw=1.3, label=lab[l])
for a_ in ax[:2]:
    a_.axvspan(y0, y1, color=COL["grid"], alpha=0.45, lw=0)
ax[0].set_xlabel("time [days]"); ax[0].set_ylabel(r"link deformation [%]"); ax[0].legend(ncol=3, fontsize=7.5)
ax[1].plot(td, 1e2 * dfm["q1"], color=COL["wdm"], label=r"$\epsilon_{(1)}$")
ax[1].plot(td, 1e2 * dfm["q2"], color=COL["fd"], ls="--", label=r"$\epsilon_{(2)}$")
ax[1].plot(td, 1e2 * dfm["eq"], color=COL["ink"], lw=1.0, label=r"$\epsilon_{\rm Q}$")
ax[1].set_xlabel("time [days]"); ax[1].set_ylabel("quadrupole deformation [%]"); ax[1].legend(ncol=3, fontsize=7.5)
psi_file = 0.5 * np.unwrap(2 * dfm["psi"])
ax[2].plot(td[in_year] - y0, np.degrees(psi_file[in_year] - np.round(psi_file[in_year][0] / np.pi) * np.pi),
           color=COL["wdm"])
ax[2].set_xlabel("time in the analysed year [days]"); ax[2].set_ylabel(r"A--E rotation $\psi$ [deg]")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "orbits_breathing.pdf"))
plt.show()

# %% [markdown]
# ## 2. The first-order basis, frequency by frequency
#
# For each epoch of the year and each frequency we compare, on the real part of the closed-form
# covariance $\boldsymbol C=A^2\boldsymbol U_{\rm tm}+P^2\boldsymbol U_{\rm oms}$ (what the WDM pixels see), the residual
# correlation coefficients $|\rho_{jk}|$ of $\boldsymbol v^\top\boldsymbol C\boldsymbol v$ for:
# * the equal-arm A, E, T;
# * A, E, T rescaled by $\boldsymbol\Delta^{-1/2}$ and rotated by $\psi$ (zeroth order);
# * the first-order basis `aw.breathing_basis` ($\boldsymbol\Delta$ exact, eigenvectors of $\boldsymbol B$ to first order);
# * the same, with $\boldsymbol\Delta^{-1/2}$ also expanded to first order (shows why it must be kept exact);
# * the exact basis `aw.analytic_basis`.

# %%
fb = np.geomspace(1e-4, 2.5e-2, 300)
epochs = np.linspace(0, grid.T, 92)
R_EQ = aw.R_AET.T                                   # columns A, E, T in XYZ


def expanded_delta_basis(f, d):
    """First-order basis with Delta^{-1/2} also expanded: Delta^{-1/2} -> Delta_0^{-1/2} (1 + gamma eta)."""
    dfm_ = aw.arm_deformations(d)
    u = aw.breathing_basis(f, d) * np.sqrt(aw.tdi2_delta(f, d))[:, :, None]
    th = 2 * np.pi * f * dfm_["L"]
    gam = th * (1 / np.tan(th) + 1 / np.tan(2 * th))
    return u * (1 + gam[:, None, None] * dfm_["eps"][None, :, None])


bases = {"equal-arm AET": lambda f, d: np.broadcast_to(R_EQ, f.shape + (3, 3)),
         "rotated AET (zeroth order)": lambda f, d: aw.breathing_basis(f, d, order=0),
         "first order": lambda f, d: aw.breathing_basis(f, d, order=1),
         "first order, Delta expanded": expanded_delta_basis,
         "exact": lambda f, d: aw.analytic_basis(f, d)[0]}
rho_f = {k: np.zeros((fb.size, 3)) for k in bases}
for t in epochs:
    d = ltt_esa([t])[0]
    utm, uoms = aw.tdi2_unit_cov(fb, d)
    C = np.real(aw.A_TRUE**2 * utm + aw.P_TRUE**2 * uoms)
    for k, fn in bases.items():
        rho_f[k] = np.maximum(rho_f[k], aw.residual_corr(fn(fb, d), C))
pt = {}
for k in bases:
    w = rho_f[k].max(0)
    pt[k] = dict(T_Dminus=float(w[0]), T_Dplus=float(w[1]), Dminus_Dplus=float(w[2]))
    print(f"{k:30s} worst |rho| over the year and 0.1-25 mHz: T-D- {w[0]:.1e}  T-D+ {w[1]:.1e}  D--D+ {w[2]:.1e}")

# eigenvalues: first order vs exact (complex C, i.e. FD after the delays; and Re C, i.e. WDM)
fe = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2])
kerr = np.zeros(3)
lift = np.zeros(fe.size)
for t in epochs:
    d = ltt_esa([t])[0]
    _, k1 = aw.breathing_eigenvalues(fe, d)
    kc = aw.kappa_closed_form(fe, d)
    _, kr = aw.analytic_basis(fe, d)
    kerr = np.maximum(kerr, np.abs(k1 / kc - 1).max(0))
    lift = np.maximum(lift, kr[:, 0] / kc[:, 0])
print("first-order kappa_j vs exact (complex C): max rel. error (T, D-, D+) =", kerr)
print("null eigenvalue of Re C / of C (max over the year) at", fe * 1e3, "mHz:", lift.round(2))
OUT["pointwise"] = dict(worst_rho=pt, kappa_first_order_rel_err=kerr.tolist(), f_lift_mHz=(fe * 1e3).tolist(),
                        null_lift_reC_over_C=lift.tolist())

fig, ax = plt.subplots(figsize=(5.4, 3.4))
sty = {"equal-arm AET": (COL["ink"], ":"), "rotated AET (zeroth order)": (COL["fd"], "--"),
       "first order": (COL["wdm"], "-"), "first order, Delta expanded": (COL["pur"], "-."),
       "exact": (COL["ctl"], "-")}
lbl = {"equal-arm AET": "equal-arm A, E, T", "rotated AET (zeroth order)": r"$\Delta^{-1/2}$, A--E rotated by $\psi$",
       "first order": "first order (Eq. breathing)", "first order, Delta expanded": r"first order, $\Delta$ expanded",
       "exact": "exact"}
for k in bases:
    ax.loglog(fb * 1e3, np.maximum(rho_f[k].max(-1), 1e-17), color=sty[k][0], ls=sty[k][1], label=lbl[k])
ax.set_xlabel("f [mHz]"); ax.set_ylabel(r"max $|\rho_{jk}|$ over the year")
ax.set_ylim(1e-14, 2); ax.legend(fontsize=7.5, loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "breathing_residuals.pdf"))
plt.show()

# %% [markdown]
# ## 3. WDM pixels: one basis per chunk of duration $\tau$
#
# Data and model as in Analysis 2 and `diagonal_likelihood.ipynb`: $3048\times511$ pixels per channel,
# pixel covariance the window-averaged closed form interpolated to every WDM time bin.  The eigenvectors
# $\boldsymbol u$ of $\boldsymbol W$ (the rotation $\psi$ and the T admixture: the *shape* of the triangle) are
# computed at the centre of each chunk and at the band centre $f_m$; the normalisations $\Upsilon_I$ either
# at the chunk centre too ("frozen") or at the time $t_n$ of each WDM bin.  The residual correlations of
# the pixel covariance measure what the freezing costs.  The null channel amplifies relative errors of
# the $\Upsilon_I$ by $\sim(S_{\rm DD}/S_{\rm TT})^{1/2}\sim10^3$ at 0.1 mHz, so these must follow the pixels.

# %%
for fn in ("data_esa_orbits.npz", "surfaces_esa.npz"):
    if not os.path.exists(os.path.join(DATA, fn)):
        raise FileNotFoundError(f"data/{fn} missing: run aet_wdm_analyses.ipynb first")
xyz2 = np.load(os.path.join(DATA, "data_esa_orbits.npz"))["xyz"]
surf = dict(np.load(os.path.join(DATA, "surfaces_esa.npz")))
cells2 = aw.Cells(grid, medges, np.round(np.linspace(EDGE, grid.nt - EDGE, N_TCELL + 1)).astype(int))
window = aw.tukey(grid.n, int(86400 / grid.dt))
tnodes = np.linspace(-2 * 86400, grid.T + 2 * 86400, 151)
W2 = aw.wdm_transform(xyz2 * window, grid)                         # (3, nt, nf+1), AET channels
del xyz2
te, me = cells2.tedges, cells2.medges
nt_in, nb = te[-1] - te[0], me[-1] - me[0]
tn = np.arange(te[0], te[-1]) * grid.delta_t
fm = np.arange(me[0], me[-1]) * grid.delta_f
pix_tm = CubicSpline(tnodes, surf["nodes_tm"], axis=0)(tn)       # (nt_in, nb, 3, 3), AET
pix_oms = CubicSpline(tnodes, surf["nodes_oms"], axis=0)(tn)
w_pix = np.moveaxis(W2[:, te[0]:te[-1], me[0]:me[-1]], 0, -1)     # (nt_in, nb, 3)
del W2
norm = 2 * grid.dt / grid.n
c_ref = aw.A_TRUE**2 * pix_tm + aw.P_TRUE**2 * pix_oms
print(f"{nt_in} x {nb} = {nt_in * nb} pixels per channel")


d_pix = ltt_esa(tn)
ups_pix = np.sqrt(np.stack([aw.tdi2_delta(fm, d) for d in d_pix]))          # (nt_in, nb, 3): Upsilon at t_n


def chunk_basis(tau, order=1, frozen_norm=False):
    """Breathing basis (AET rows) for every pixel: eigenvectors u at the centre of the pixel's chunk,
    normalisations Upsilon at the pixel time t_n (or at the chunk centre if ``frozen_norm``)."""
    tc = aw.chunk_centres(tn, tau)
    uniq, inv = np.unique(tc, return_inverse=True)
    dc = ltt_esa(uniq)
    ub = np.stack([aw.breathing_eigvec(fm, d, order=order) for d in dc])[inv]   # (nt_in, nb, 3, 3) XYZ
    if frozen_norm:
        ups = np.sqrt(np.stack([aw.tdi2_delta(fm, d) for d in dc]))[inv]
    else:
        ups = ups_pix
    return np.einsum("ai,...ij->...aj", aw.R_AET, ub / ups[..., :, None]), uniq.size


def rho_stats(v):
    r = aw.residual_corr(v, c_ref)
    return dict(max=float(r.max()), p999=float(np.quantile(r, 0.999)), median=float(np.median(r)),
                max_by_pair=r.max(axis=(0, 1)).tolist())


PIX = {}
t0 = time.perf_counter()
v_ex, al_ex = aw.simdiag(pix_tm, pix_oms)
PIX["exact (per pixel, window-averaged)"] = dict(precompute_s=time.perf_counter() - t0, nchunk=int(nt_in), **rho_stats(v_ex))
v_eq = np.broadcast_to(np.eye(3), (nt_in, nb, 3, 3))
PIX["equal-arm AET"] = dict(precompute_s=0.0, nchunk=1, **rho_stats(v_eq))
KEEP = {}
for name, tau, order, frozen in [("rotated AET, WDM bin", grid.delta_t, 0, False),
                                 ("first order, WDM bin", grid.delta_t, 1, False),
                                 ("first order, 4 h, Upsilon frozen", 4 * 3600.0, 1, True),
                                 ("first order, 1 day, Upsilon frozen", 86400.0, 1, True),
                                 ("first order, 4 h", 4 * 3600.0, 1, False),
                                 ("first order, 1 day", 86400.0, 1, False),
                                 ("first order, 7.6 days", 64 * grid.delta_t, 1, False),
                                 ("first order, 30 days", 30 * 86400.0, 1, False)]:
    t0 = time.perf_counter()
    v_c, nch = chunk_basis(tau, order, frozen)
    PIX[name] = dict(precompute_s=time.perf_counter() - t0, nchunk=int(nch), tau_s=tau, frozen_norm=frozen,
                     **rho_stats(v_c))
    if name in ("rotated AET, WDM bin", "first order, 4 h, Upsilon frozen", "first order, 4 h",
                "first order, 1 day", "first order, 7.6 days", "first order, 30 days"):
        KEEP[name] = v_c
    del v_c
for k, s in PIX.items():
    print(f"{k:36s} ({s['nchunk']:5d} chunks, {s['precompute_s']:5.2f} s): |rho| max {s['max']:.1e},"
          f" 99.9% {s['p999']:.1e}, median {s['median']:.1e}")
OUT["pixels_residual_corr"] = PIX

# %% [markdown]
# ## 4. Likelihoods on every pixel
#
# In a basis $\boldsymbol v$ fixed per pixel, the WDM likelihood is a sum of one-dimensional Gaussian terms,
# $-\tfrac12\sum_{nm}\sum_j[\ln\lambda_{nmj}+\hat w_{nmj}^2/\lambda_{nmj}]$, with $\hat w_{nmj}=\boldsymbol v_j^\top\boldsymbol w_{nm}$
# and $\lambda_{nmj}=A^2(\boldsymbol v_j^\top\boldsymbol U_{\rm tm}\boldsymbol v_j)+P^2(\boldsymbol v_j^\top\boldsymbol U_{\rm oms}\boldsymbol v_j)$, both precomputed.
# The variances are always taken from the projected window-averaged model, never from analytic
# eigenvalues (in WDM the null eigenvalue is lifted by the delay phases, Sec. 2).  An inexact basis
# only neglects the residual correlations of Sec. 3.  We compare with the $3\times3$ likelihood:
# * exact basis per pixel;
# * first-order basis, eigenvectors on 4-hour chunks and $\Upsilon$ per WDM bin (the recommended scheme);
# * the same with $\Upsilon$ also frozen over 4 h; eigenvectors on chunks of 1 day, 7.6 days and 30 days;
# * A, E rotated by $\psi$ (zeroth order) per WDM bin;
# * the equal-arm A, E, T with their exact variances but without their correlations.

# %%
def fit(name, loglik, store, mcmc=True, x0=THETA_TRUE, niters=3000, burn=1000, nwalker=32, seed=7):
    t0 = time.perf_counter()
    xmap, cov = aw.find_map(loglik, x0)
    t_map = time.perf_counter() - t0
    rec = dict(map=xmap.tolist(), laplace_std=np.sqrt(np.diag(cov)).tolist(), t_map_s=t_map,
               map_bias_sigma=((xmap - THETA_TRUE) / np.sqrt(np.diag(cov))).tolist())
    samples = None
    if mcmc:
        samples, info = aw.run_mcmc(loglik, PRIOR_LO, PRIOR_HI, xmap, cov, nwalker=nwalker,
                                    niters=niters, burn=burn, seed=seed)
        s = aw.summary(samples)
        rec.update(mean=s["mean"].tolist(), std=s["std"].tolist(), bias_sigma=s["bias_sigma"].tolist(),
                   t_mcmc_s=info["wall"], acceptance=info["acceptance"], acl=info["acl"])
        print(f"{name:40s} A = {s['mean'][0]:.5f} ± {s['std'][0]:.5f}  P = {s['mean'][1]:.5f} ± {s['std'][1]:.5f}"
              f"  bias/σ = ({s['bias_sigma'][0]:+5.2f}, {s['bias_sigma'][1]:+5.2f})  MCMC {info['wall']:6.1f} s")
    else:
        sd = np.sqrt(np.diag(cov))
        print(f"{name:40s} MAP A = {xmap[0]:.5f} ± {sd[0]:.5f}  P = {xmap[1]:.5f} ± {sd[1]:.5f} (Laplace)")
    store[name] = rec
    return samples


def diag_loglik(v):
    """Diagonal-form likelihood in the per-pixel basis ``v`` (AET rows), variances projected."""
    yd = norm * np.einsum("...i,...ij->...j", w_pix, v) ** 2
    al = np.einsum("...ij,...ik,...jk->...k", pix_tm, v, v)
    be = np.einsum("...ij,...ik,...jk->...k", pix_oms, v, v)
    const = float(np.sum(np.log(np.abs(np.linalg.det(v)))))
    return aw.make_loglik_eig(yd, np.ones((nt_in, nb)), al, be, complex_data=False, const=const)


y_pix = norm * w_pix[..., :, None] * w_pix[..., None, :]
ll_full = aw.make_loglik_full(y_pix, np.ones((nt_in, nb)), pix_tm, pix_oms, complex_data=False)
del y_pix
LL = {"3x3": ll_full, "diagonal, exact basis": diag_loglik(v_ex),
      "diagonal, first order, 4 h chunks": diag_loglik(KEEP["first order, 4 h"]),
      "diagonal, first order, 4 h chunks, Upsilon frozen": diag_loglik(KEEP["first order, 4 h, Upsilon frozen"]),
      "diagonal, first order, 1 day chunks": diag_loglik(KEEP["first order, 1 day"]),
      "diagonal, first order, 7.6 day chunks": diag_loglik(KEEP["first order, 7.6 days"]),
      "diagonal, first order, 30 day chunks": diag_loglik(KEEP["first order, 30 days"]),
      "diagonal, rotated AET (zeroth order)": diag_loglik(KEEP["rotated AET, WDM bin"]),
      "diagonal, equal-arm AET (no correlations)": diag_loglik(np.ascontiguousarray(v_eq))}
del KEEP

rng = np.random.default_rng(0)
th_pts = THETA_TRUE * (1 + 0.003 * rng.standard_normal((6, 2)))
ref = np.array([float(ll_full(jnp.asarray(t))) for t in th_pts])
VAL = {}
for k, ll in LL.items():
    if k == "3x3":
        continue
    dv = np.array([float(ll(jnp.asarray(t))) for t in th_pts]) - ref
    VAL[k] = dict(mean_offset=float(dv.mean()), spread=float(np.ptp(dv)))
    print(f"{k:44s}: ln L - ln L_3x3 = {dv.mean():+.3e}, spread over 6 points (±0.3%) {np.ptp(dv):.2e}"
          f"  (ln L range {np.ptp(ref):.1e})")
OUT["values_vs_3x3"] = VAL

POST = {}
CH = {}
for k, ll in LL.items():
    mc = k in ("3x3", "diagonal, exact basis", "diagonal, first order, 4 h chunks")
    s = fit(k, ll, POST, mcmc=mc)
    if s is not None:
        CH[k] = s
OUT["posteriors"] = POST
OUT["grid"] = dict(dt=grid.dt, nt=grid.nt, nf=grid.nf, n_fcell=len(medges) - 1, n_tcell=N_TCELL,
                   cpu_threads=os.cpu_count(), jax=jax.__version__)
with open(os.path.join(RES, "breathing_basis.json"), "w") as fh:
    json.dump(OUT, fh, indent=1)
np.savez(os.path.join(RES, "breathing_chains.npz"), **{k.replace(" ", "_").replace(",", ""): v for k, v in CH.items()})

# %%
lv = (1 - np.exp(-0.5), 1 - np.exp(-2.0))
runs = [(CH["3x3"], r"WDM, $3\times3$", COL["fd"], "--"),
        (CH["diagonal, exact basis"], "WDM, diagonal, exact basis", COL["ctl"], ":"),
        (CH["diagonal, first order, 4 h chunks"], r"WDM, diagonal, breathing AET (4 h, $\Upsilon$ per bin)", COL["wdm"], "-")]
allr = np.concatenate([r[0] for r in runs])
lo, hi = np.percentile(allr, 0.05, axis=0), np.percentile(allr, 99.95, axis=0)
pad = 0.08 * (hi - lo)
rng_ = [(lo[i] - pad[i], hi[i] + pad[i]) for i in range(2)]
fig = None
for s, lab_, c, ls in runs:
    fig = corner.corner(s, fig=fig, color=c, bins=40, smooth=1.0, smooth1d=1.0,
                        weights=np.full(len(s), 1.0 / len(s)), levels=lv, plot_datapoints=False,
                        plot_density=False, fill_contours=False, range=rng_,
                        hist_kwargs=dict(lw=1.4, ls=ls), contour_kwargs=dict(linewidths=1.4, linestyles=ls),
                        labels=aw.PARAM_LABELS, label_kwargs=dict(fontsize=10))
corner.overplot_lines(fig, THETA_TRUE, color="#0b0b0b", lw=0.9, ls=":")
handles = [mpl.lines.Line2D([], [], color=c, ls=ls, lw=1.6, label=lab_) for _, lab_, c, ls in runs]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.98), fontsize=8.5)
fig.set_size_inches(5.0, 4.6)
fig.savefig(os.path.join(FIG, "corner_breathing.pdf"), bbox_inches="tight")
plt.show()

# %%
print(json.dumps({k: OUT[k] for k in ("pointwise", "values_vs_3x3")}, indent=1))
