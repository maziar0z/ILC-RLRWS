"""IDM-AR (v2): IDM-based driver model with first-order response lag and Advisory Response.

Deployable module: real-time calibration (Bayesian MAP around a population prior) and the
individualised warning.  Pure numpy/scipy/pandas.

Display convention (v2): u = 100 <-> A_MAX = 3.5 m/s^2 (max hard brake), a_u = -A_MAX * u / 100.

Model (per driver j; s = distance to stop bar, v = speed):
    b_kin  = v^2 / (2 s)                                   kinematic deceleration to stop at the bar
    a_nat  = -b_j (b_kin / b_j)^2          if the bar is an obstacle (red, or yellow & b_kin <= 3)
           =  0                            otherwise          (IDM braking regime, a -> 0 limit)
    a_des  = a_nat + kappa_j * min(0, a_u - a_nat)         driver closes a fraction kappa of the gap
                                                           between the advised and their own braking
    acc(t+1) = rho_j * acc(t) + (1 - rho_j) * a_des(t)     first-order lag, T_lag = rho/(1-rho)
Parameters: b (braking style), kappa (compliance), rho (response lag).

Warning (v2) = MPC warning + individual adjustment, referenced to the MPC's own braking style b_MPC:
    lateness   delta_j = max(0, 1 - sqrt(b_MPC / b_j))     0 for a conservative driver (b_j <= b_MPC)
               (at the same speed the driver's natural braking matches the MPC's at a distance
                sqrt(b_MPC/b_j) times shorter, i.e. tau * delta_j seconds later; tau = s/v)
    weight     w_j = min(1, delta_j / delta_pop)           0 conservative ... 1 population-typical
    lead       L_j = w_j * T_lag,j + delta_j * tau         (capped at 3 s)
    target     a_tgt = min(MPC plan over [t+L, t+L+1 s], plan over [t, t+1 s]),  >= -A_MAX
    extra gain g_j = w_j * (min(1/kappa_j, G_MAX) - 1)
    a_u = a_tgt + g_j * (a_tgt - a_nat)   if a_tgt < a_nat,   else a_tgt
    a_u = max(a_u, a_tgt - CAP_ADD)       HMI cap: at most 1.0 m/s^2 beyond the MPC request
    u   = clip(-100 a_u / A_MAX, 0, 100)
Conservative drivers therefore see the MPC warning unchanged; normal drivers see it ~1-2 s earlier
plus an extra proportional to their braking deficit; late or slow drivers earlier and stronger still.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# ------------------------------------------------------------------ constants
A_MAX = 3.5               # m/s^2, max hard brake; display u = 100 <-> -A_MAX
U2A = A_MAX / 100.0       # display convention: a_u = -U2A * u
SIG2ACC = 1.0 / 25.0      # NMPC dynamics (nmpc_rlrws_no_preced.py): acc = -sig / 25
MPC_DT = 0.2              # s, NMPC step
B_YELLOW = 3.0            # m/s^2, dilemma-zone rule on yellow
BKIN_MAX = 12.0           # m/s^2, numerical cap on b_kin near the bar
GAIN_MAX = 4.0            # max amplification 1/kappa used by the inverse (robustness)
ETA = 1.0                 # fraction of the predicted braking deficit the warning aims to close
GAIN_GATED = True         # True: extra scaled by the style weight w_j (none for conservative drivers)
CAP_RATIO = None          # optional HMI cap: |a_u| <= CAP_RATIO * |a_tgt|   (None = off)
CAP_ADD = 1.0             # HMI cap (adopted): |a_u| <= |a_tgt| + 1.0 m/s^2 (None = off)
T_LEAD_MAX = 3.0          # s
TAU_MAX = 10.0            # s, cap on time-to-bar s/v used in the lateness delay
DT = 1.0                  # s, live loop period

PNAMES = ("b", "kappa", "rho")
LB = np.array([0.3, 0.02, 0.0])
UB = np.array([8.0, 2.0, 0.95])
# population prior (pooled MLE over 17 drivers / 2,276 ticks) and true between-driver sd
# (method of moments: observed variance of per-driver estimates minus sampling variance)
PRIOR_MU = np.array([1.971, 0.338, 0.552])
PRIOR_SD = np.array([0.32, 0.05, 0.11])
SIG_E = 0.64              # m/s^2, residual sd of the one-tick acceleration
# braking style of the MPC itself: the braking law fitted to the NMPC plan (re-solved from the
# drivers' actual state and acceleration, clipped at -A_MAX) over 1,437 logged red-approach ticks
B_MPC = 1.816


# ------------------------------------------------------------------ model
def obstacle(v, s, tl):
    bkin = v ** 2 / (2 * np.maximum(s, 1.0))
    return (tl == 0) | ((tl == -1) & (bkin <= B_YELLOW))


def a_natural(theta, v, s, tl):
    b = theta[0]
    bkin = np.minimum(v ** 2 / (2 * np.maximum(s, 1.0)), BKIN_MAX)
    return np.where(obstacle(v, s, tl), -bkin ** 2 / b, 0.0)


def a_desired(theta, v, s, tl, u):
    b, kappa, rho = theta
    f = a_natural(theta, v, s, tl)
    au = -U2A * np.asarray(u, float)
    return f + np.where(np.asarray(u) > 0, kappa * np.minimum(0.0, au - f), 0.0)


def predict_next_acc(theta, v, s, tl, u, acc_prev):
    rho = theta[2]
    return rho * acc_prev + (1 - rho) * a_desired(theta, v, s, tl, u)


def lag_time(theta):
    """Mean response delay of the discrete first-order lag (s)."""
    rho = theta[2]
    return float(DT * rho / (1 - rho))


def lateness(b):
    """Braking-style lateness relative to the MPC (fraction of time-to-bar); 0 if b <= B_MPC."""
    return float(max(0.0, 1.0 - np.sqrt(B_MPC / b)))


DELTA_POP = lateness(PRIOR_MU[0])


def style_weight(theta):
    """0 for a conservative driver (b <= B_MPC), rising to 1 at the population-typical b."""
    return float(min(1.0, lateness(theta[0]) / DELTA_POP)) if DELTA_POP > 0 else 1.0


def lead_time(theta, tau=None):
    """How much earlier than the MPC the warning starts (s).  tau = time to bar s/v; without it a
    typical 8 s is used (for logging/reporting only)."""
    tau = 8.0 if tau is None else min(max(tau, 0.0), TAU_MAX)
    L = style_weight(theta) * lag_time(theta) + lateness(theta[0]) * tau
    return float(min(T_LEAD_MAX, L))


def extra_gain(theta):
    """Extra warning per unit braking deficit (ETA/kappa - 1 closes ETA of the deficit)."""
    g = max(0.0, min(ETA / max(theta[1], 1e-3), GAIN_MAX) - 1.0)
    return float(style_weight(theta) * g) if GAIN_GATED else float(g)


# ------------------------------------------------------------------ individualised warning
def individual_warning(theta, v, s, tl, mpc_w):
    """theta: (b, kappa, rho); v, s, tl: current state; mpc_w: NMPC warning vector (0.2 s steps).
    Returns (u_shown, info).  Warning = MPC warning + individual adjustment (see module doc)."""
    mpc_w = np.asarray(mpc_w, float).ravel()
    n_win = int(round(DT / MPC_DT))
    tau = s / max(v, 0.5)
    L = lead_time(theta, tau)
    k0 = min(int(round(L / MPC_DT)), len(mpc_w) - 1)
    win = mpc_w[k0: k0 + n_win]
    a_lead = -SIG2ACC * float(np.mean(win)) if len(win) else 0.0     # plan L seconds ahead
    a_now = -SIG2ACC * float(np.mean(mpc_w[:n_win]))                  # plan for the coming tick
    # the lead may only bring braking forward, never weaken the current request
    # (near the bar the plan decays, so the previewed value alone would under-warn)
    a_tgt = max(min(a_lead, a_now), -A_MAX)
    f = float(a_natural(theta, np.array(v, float), np.array(s, float), np.array(tl)))
    g = extra_gain(theta)
    info = dict(a_tgt=a_tgt, a_nat=f, lead=L, gain=g, k0=k0)
    if a_tgt > -0.05:                       # MPC asks for no braking
        return 0.0, dict(info, a_u=0.0)
    au = a_tgt + g * min(0.0, a_tgt - f)    # MPC target + extra for the driver's braking deficit
    if CAP_RATIO is not None:               # never more than CAP_RATIO times the MPC request
        au = max(au, CAP_RATIO * a_tgt)
    if CAP_ADD is not None:                 # never more than CAP_ADD m/s^2 beyond the MPC request
        au = max(au, a_tgt - CAP_ADD)
    au = max(au, -A_MAX)
    u = float(np.clip(round(-au / U2A, 6), 0.0, 100.0))
    return u, dict(info, a_u=au)


# ------------------------------------------------------------------ calibration data from the live log
ON_MAP_MAX = 600.0
S_MAX = 300.0


def build_samples(rec):
    """rec: DataFrame with the record_data.csv columns (timestamp, pos_ego, spd_ego, tl_now,
    MPC_warning, warning_2, ILC_warning).  Returns the calibration table
    (v, s, tl, u, acc_prev, acc_f) of genuine approach ticks before the first stop."""
    df = pd.DataFrame({
        "t": pd.to_datetime(rec["timestamp"], format="mixed"),
        "pos": rec["pos_ego"].astype(float), "spd": rec["spd_ego"].astype(float),
        "tl": rec["tl_now"].astype(float), "w0": rec["MPC_warning"].astype(float),
        "w2": rec["warning_2"].astype(float), "u": rec["ILC_warning"].astype(float).clip(lower=0)})
    df["t"] = (df.t - df.t.iloc[0]).dt.total_seconds()
    stale = (df.pos.diff() == 0) & (df.spd.diff() == 0) & (df.spd > 0.05) & (df.pos < ON_MAP_MAX)
    on_map = (df.pos < ON_MAP_MAX) & (df.pos > -20)
    df["v"] = df.spd.where(~stale).interpolate(limit_area="inside")
    s = df.pos.where(~stale & on_map)
    seg = ((s.diff() > 30) | ~on_map).cumsum()
    seg[~on_map] = -1
    df["seg"] = seg
    df["s"] = s.groupby(seg).transform(lambda x: x.interpolate(limit_area="inside"))
    acc_b = np.r_[np.nan, np.diff(df.v.values) / np.diff(df.t.values)]
    df["acc_prev"] = acc_b
    df["acc_f"] = np.r_[acc_b[1:], np.nan]
    same_next = np.r_[df.seg.values[1:] == df.seg.values[:-1], False]
    same_prev = np.r_[False, df.seg.values[1:] == df.seg.values[:-1]]
    df.loc[~same_next, "acc_f"] = np.nan
    df.loc[~same_prev, "acc_prev"] = 0.0
    out = []
    for k, g in df[df.seg >= 0].groupby("seg"):
        if g.s.max() < 60 or g.v.max() < 5 or len(g) < 8:
            continue
        pre_stop = ((g.v < 0.5).cumsum() == 0)
        out.append(g[pre_stop])
    if not out:
        return pd.DataFrame(columns=["v", "s", "tl", "u", "acc_prev", "acc_f"])
    a = pd.concat(out)
    keep = (a.s > 1) & (a.s <= S_MAX) & (a.v > 1) & a.acc_f.notna() & a.acc_prev.notna()
    keep &= ~((a.u == 35) & (a.w0 == 35))
    keep &= (a.tl != 1) | (a.u > 0) | (a.w2 > 0.5)
    return a[keep][["v", "s", "tl", "u", "acc_prev", "acc_f", "seg"]].reset_index(drop=True)


# ------------------------------------------------------------------ real-time calibration (MAP)
def calibrate(samples, prior_mu=PRIOR_MU, prior_sd=PRIOR_SD, sig_e=SIG_E, x0=None):
    """Bayesian MAP:  min  sum((acc_f - pred)/sig_e)^2 + sum(((theta - mu)/sd)^2).
    With no data it returns the prior; the individual estimate takes over as data accumulates."""
    mu = np.asarray(prior_mu, float)
    if samples is None or len(samples) == 0:
        return mu.copy(), dict(n=0, cost=0.0)
    v, s, tl = samples.v.values, samples.s.values, samples.tl.values
    u, ap, y = samples.u.values, samples.acc_prev.values, samples.acc_f.values

    def res(th):
        return np.r_[(predict_next_acc(th, v, s, tl, u, ap) - y) / sig_e, (th - mu) / prior_sd]

    x0 = np.clip(mu if x0 is None else x0, LB + 1e-6, UB - 1e-6)
    r = least_squares(res, x0, bounds=(LB, UB), x_scale="jac", max_nfev=200)
    return r.x, dict(n=len(y), cost=float(r.cost), nfev=r.nfev)
