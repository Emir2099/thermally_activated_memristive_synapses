"""Monte Carlo check of the noise-propagation assumptions behind Proposition 2.

Run with:  python mc_prop2.py        (about 90 s, fixed seeds, exit 0 when every check passes)

What it checks, and what it does not.
  * Weights live in a device whose updates are net hop counts: Skellam(K+ - K-) with mean m and variance coth(x/2) |m|
    (H3), and whose retention is a symmetric Skellam walk over ten years with variance 2 Gamma_a(T0) tau_ret (R).
  * The learning rule is Oja's rule for the first principal component. Both the noisy and a noiseless reference run
    see the same data stream, so the difference is caused by device noise only.
  * It measures c K_eff for this rule, checks that the weight variance is linear in eps^2, collapses onto eps^2 for
    different Fano factors, adds the retention variance exactly, and keeps a fixed variance along the theta allocation
    of Proposition 2 when c K_eff is the measured value.
  * It does NOT test the device physics (Arrhenius kinetics, Joule heating). The energy minimum in theta is computed
    from the tau_req expression of Sec. V, evaluated with the measured c K_eff, and is not measured.
"""
import json
import sys
import time

import numpy as np

D = 8
LAM = np.array([2.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
R_RUNS = 2000
failures = []
DUMP = {}   # numbers behind every figure panel, written to mc_data.json at the end (used by make_figures.py)


def check(name, ok, detail=""):
    print(f"   [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def make_problem(seed=7):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    L = Q @ np.diag(np.sqrt(LAM))
    return Q, L


Q, LMAT = make_problem()
V1 = Q[:, 0]


def rayleigh_deficit(W):
    """lambda_1 - w^T Sigma w / w^T w for each row of W."""
    proj = W @ Q                      # coordinates in the eigenbasis
    num = (proj ** 2 * LAM[None, :]).sum(axis=1)
    den = (proj ** 2).sum(axis=1)
    return LAM[0] - num / den


def skellam_net(rng, m, F):
    """Net hop count for a programmed mean m with Fano factor F = coth(x/2): forward minus backward Poisson counts."""
    am = np.abs(m)
    fwd = rng.poisson(am * (F + 1.0) / 2.0)
    bwd = rng.poisson(am * (F - 1.0) / 2.0)
    return np.sign(m) * (fwd - bwd)


def calibrate(lr, steps, R=600, seed=1):
    """Noiseless stationary update size dw_typ (rms of one coordinate's update) and E|dw| / dw_typ."""
    rng = np.random.default_rng(seed)
    W = np.tile(V1, (R, 1))
    burn = int(5.0 / (lr * 1.0))
    acc2, acc1, n = 0.0, 0.0, 0
    for t in range(steps):
        X = rng.standard_normal((R, D)) @ LMAT.T
        y = (W * X).sum(1)
        dW = lr * (y[:, None] * X - (y ** 2)[:, None] * W)
        W = W + dW
        if t >= burn:
            acc2 += (dW ** 2).mean()
            acc1 += np.abs(dW).mean()
            n += 1
    dw = np.sqrt(acc2 / n)
    return dw, (acc1 / n) / dw


def run(lr, steps, eps2, F, eta2, dw, seed, R=R_RUNS, snap_every=20, snap_count=20):
    """Train from the optimum with noisy writes, then hold for ten years. Returns per-run statistics in units of dw^2."""
    rng = np.random.default_rng(seed)
    mu_typ = F / eps2 if eps2 > 0 else np.inf          # hops in one typical update, from (P) at the precision floor
    q = dw / mu_typ if eps2 > 0 else 0.0               # weight change per hop
    Wn = np.tile(V1, (R, 1))
    Wr = Wn.copy()
    first = steps - snap_every * snap_count
    s_w = np.zeros(R)
    dL = np.zeros(R)
    ns = 0
    for t in range(steps):
        X = rng.standard_normal((R, D)) @ LMAT.T
        yr = (Wr * X).sum(1)
        Wr = Wr + lr * (yr[:, None] * X - (yr ** 2)[:, None] * Wr)
        yn = (Wn * X).sum(1)
        dW = lr * (yn[:, None] * X - (yn ** 2)[:, None] * Wn)
        if eps2 > 0:
            Wn = Wn + q * skellam_net(rng, dW / q, F)
        else:
            Wn = Wn + dW
        if t >= first and (t - first) % snap_every == 0:
            e = Wn - Wr
            s_w += (e ** 2).mean(axis=1) / dw ** 2
            dL += rayleigh_deficit(Wn) - rayleigh_deficit(Wr)
            ns += 1
    s_w /= ns
    dL /= ns
    e = Wn - Wr
    s_final = (e ** 2).mean(axis=1) / dw ** 2
    if eta2 > 0:
        nu = eta2 * mu_typ ** 2 / 2.0                   # Gamma_a(T0) tau_ret in hops, from (R)
        drift = q * (rng.poisson(nu, size=(R, D)) - rng.poisson(nu, size=(R, D)))
        e2 = e + drift
        s_tot = (e2 ** 2).mean(axis=1) / dw ** 2
        d0 = rayleigh_deficit(Wr)
        dL_tot = rayleigh_deficit(Wr + e2) - d0                                   # raw estimate, contains a cross term odd in e2
        dL_sym = 0.5 * (rayleigh_deficit(Wr + e2) + rayleigh_deficit(Wr - e2)) - d0   # even part, the odd cross term cancels exactly
        proj = e2 @ Q
        gj = LAM[0] - LAM[1:]
        quad = (gj[None, :] * proj[:, 1:] ** 2).sum(axis=1)                       # sum_j (lambda_1 - lambda_j) e_j^2
        pred = (quad - d0 * (e2 ** 2).sum(axis=1)) / (Wr ** 2).sum(axis=1)        # first-order Rayleigh expansion with the normalisation
        lo = (LAM[0] - LAM[1]) * (proj[:, 1:] ** 2).sum(axis=1)
        hi = (LAM[0] - LAM[-1]) * (proj[:, 1:] ** 2).sum(axis=1)
        perp = (proj[:, 1:] ** 2).sum(axis=1)                                     # error power in the d-1 directions perpendicular to w*
        allp = (proj ** 2).sum(axis=1)
    else:
        s_tot, dL_tot, dL_sym, quad, pred, lo, hi, perp, allp = s_final, None, None, None, None, None, None, None, None
    return dict(s_w=s_w, dL=dL, s_final=s_final, s_tot=s_tot, dL_tot=dL_tot, dL_sym=dL_sym, quad=quad, pred=pred, lo=lo, hi=hi,
                perp=perp, allp=allp)


def mean_se(x):
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


t_start = time.time()
print("MC. Oja's rule with Skellam write hops and a ten-year symmetric retention walk")
print(f"   d = {D}, eigenvalues {LAM.tolist()}, gap lambda_1 - lambda_2 = {LAM[0] - LAM[1]:.2f}, {R_RUNS} independent runs per setting")
print("   all variances are in units of dw_typ^2, the squared rms update of one weight in the noiseless stationary regime")

# ---- 0. sampler check ----------------------------------------------------------------------------------
print("\n0. sampler")
rng = np.random.default_rng(0)
xw = 3.0
F = 1.0 / np.tanh(xw / 2)
n = skellam_net(rng, np.full(400000, 200.0), F)
check("Fano factor of the write count equals coth(x/2)", abs(n.var() / n.mean() - F) < 0.01 * F,
      f"(measured {n.var() / n.mean():.4f}, coth(x/2) = {F:.4f})")
nu = 500.0
r = rng.poisson(nu, 400000) - rng.poisson(nu, 400000)
check("retention variance equals 2 Gamma_a tau_ret", abs(r.var() / (2 * nu) - 1) < 0.01,
      f"(measured {r.var():.1f}, 2 nu = {2 * nu:.1f})")

# ---- 1. c K_eff and linearity ----------------------------------------------------------------------------
print("\n1. weight variance from write noise alone, sigma_w^2 / eps^2 = c K_eff, learning rate 0.02")
lr1 = 0.02
dw1, rho1 = calibrate(lr1, 1500)
print(f"   dw_typ = {dw1:.5f}, E|dw| / dw_typ = {rho1:.3f}")
steps1 = 2000
eps2_grid = [0.0025, 0.005, 0.01, 0.02, 0.04]
F_vals = {"F = 1.000 (x -> infinity)": 1.0, "F = 1.105 (x = 3)": 1.0 / np.tanh(1.5), "F = 4.082 (x = 0.5)": 1.0 / np.tanh(0.25)}
cK_table = {}
print("   eps^2     " + "   ".join(f"{k:>26s}" for k in F_vals))
for e2 in eps2_grid:
    row = []
    for j, (lab, Fv) in enumerate(F_vals.items()):
        out = run(lr1, steps1, e2, Fv, 0.0, dw1, seed=1000 + 17 * j + int(e2 * 1e4))
        m_, se_ = mean_se(out["s_w"] / e2)
        cK_table[(lab, e2)] = (m_, se_)
        row.append(f"{m_:7.2f} +- {se_:4.2f}".rjust(26))
    print(f"   {e2:7.4f}   " + "   ".join(row))
DUMP["sec1"] = {"lr": lr1, "F": {lab: Fv for lab, Fv in F_vals.items()},
                "table": {lab: [[e2, cK_table[(lab, e2)][0], cK_table[(lab, e2)][1]] for e2 in eps2_grid] for lab in F_vals}}
base = "F = 1.105 (x = 3)"
vals = np.array([cK_table[(base, e2)][0] for e2 in eps2_grid])
ses = np.array([cK_table[(base, e2)][1] for e2 in eps2_grid])
x = np.array(eps2_grid)
y = vals * x
slope, intercept = np.polyfit(x, y, 1)
cK1 = float(np.average(vals, weights=1 / ses ** 2))
DUMP["sec1"].update(slope=float(slope), intercept=float(intercept), cK1=cK1)
print(f"   linear fit of sigma_w^2 against eps^2 at F = 1.105: slope {slope:.2f}, intercept {intercept:.4f}; weighted mean c K_eff = {cK1:.2f}")
spread = max(abs(v - cK1) / cK1 for v in vals)
check("sigma_w^2 is linear in eps^2 (c K_eff constant to 6% over a factor 16)", spread < 0.06, f"(largest deviation {spread * 100:.1f}%)")
coll = max(abs(cK_table[(lab, e2)][0] / cK_table[(base, e2)][0] - 1) for lab in F_vals for e2 in eps2_grid)
check("different Fano factors collapse onto eps^2 (within 6%)", coll < 0.06, f"(largest difference {coll * 100:.1f}%)")
g = np.concatenate([[2 * LAM[0]], LAM[0] - LAM[1:]])
cK_pred = rho1 * np.sum(1.0 / g) / (2 * lr1 * D)
print(f"   analytic estimate for this rule, c K_eff = rho / (2 lr d) sum_j 1/g_j with g = (2 lambda_1, lambda_1 - lambda_j): {cK_pred:.2f} (rho = {rho1:.3f})")
check("measured c K_eff agrees with the linearised Oja estimate (within 25%)", abs(cK1 / cK_pred - 1) < 0.25, f"(ratio {cK1 / cK_pred:.3f})")

# ---- 2. learning rate changes c K_eff ----------------------------------------------------------------------
print("\n2. learning rate 0.01 (K_eff doubles)")
lr2 = 0.01
dw2, rho2 = calibrate(lr2, 3000)
steps2 = 4000
vals2, ses2 = [], []
for e2 in (0.005, 0.01, 0.02):
    out = run(lr2, steps2, e2, 1.0 / np.tanh(1.5), 0.0, dw2, seed=5000 + int(e2 * 1e4), snap_every=40)
    m_, se_ = mean_se(out["s_w"] / e2)
    vals2.append(m_)
    ses2.append(se_)
    print(f"   eps^2 = {e2:.3f}: c K_eff = {m_:.2f} +- {se_:.2f}")
cK2 = float(np.average(vals2, weights=1 / np.array(ses2) ** 2))
DUMP["sec2"] = {"lr": lr2, "F": 1.0 / np.tanh(1.5), "table": [[e2, v, s_] for e2, v, s_ in zip((0.005, 0.01, 0.02), vals2, ses2)], "cK2": cK2}
print(f"   weighted mean {cK2:.2f}; ratio to lr = 0.02: {cK2 / cK1:.2f} (the estimate predicts about 2)")
check("halving the learning rate roughly doubles c K_eff", abs(cK2 / cK1 / 2 - 1) < 0.15, f"(ratio {cK2 / cK1:.2f})")


def cK_disc(lr, rho):
    """Linearised estimate with the discrete-time stationary variance Var(xi) / (2 lr g - (lr g)^2) per direction."""
    return rho * np.sum(1.0 / (2 * lr * g - (lr * g) ** 2)) / D


d1, d2 = cK_disc(lr1, rho1), cK_disc(lr2, rho2)
cK_c2 = rho2 * np.sum(1.0 / g) / (2 * lr2 * D)
print(f"   discrete-time form: {d1:.2f} at lr = 0.02 (continuous {cK_pred:.2f}), {d2:.2f} at lr = 0.01 (continuous {cK_c2:.2f}), rho = {rho1:.3f} and {rho2:.3f}")
gap1, gap2 = cK1 / d1 - 1, cK2 / d2 - 1
print(f"   residual of the measurement over the discrete-time estimate: {gap1 * 100:.1f}% at lr = 0.02, {gap2 * 100:.1f}% at lr = 0.01 (ratio {gap1 / gap2:.2f})")
check("residual over the discrete-time estimate scales roughly linearly with the learning rate (ratio between 1.4 and 2.8)", 1.4 < gap1 / gap2 < 2.8,
      f"(ratio {gap1 / gap2:.2f}, consistent with O(lr) corrections that the linearisation drops, such as fluctuations of the update matrix, which were not tested separately)")

# ---- 3. retention adds exactly -------------------------------------------------------------------------------
print("\n3. retention variance after ten years, lr = 0.02, eps^2 = 0.01, F = 1.105")
Fm = 1.0 / np.tanh(1.5)
worst = 0.0
DUMP["sec3"] = {"eps2": 0.01, "F": Fm, "rows": []}
for k, eta2 in enumerate((0.005, 0.01, 0.02, 0.04)):
    out = run(lr1, steps1, 0.01, Fm, eta2, dw1, seed=9000 + k)
    diff = out["s_tot"] - out["s_final"]
    m_, se_ = mean_se(diff)
    worst = max(worst, abs(m_ / eta2 - 1))
    DUMP["sec3"]["rows"].append([eta2, float(m_), float(se_)])
    print(f"   eta^2 = {eta2:.3f}: sigma_tot^2 - sigma_write^2 = {m_:.5f} +- {se_:.5f} (ratio to eta^2 {m_ / eta2:.3f}); "
          f"sigma_tot^2 = {np.mean(out['s_tot']):.4f}, c K eps^2 + eta^2 = {cK1 * 0.01 + eta2:.4f}")
check("retention adds eta^2 to the weight variance (within 5%)", worst < 0.05, f"(largest deviation {worst * 100:.1f}%)")

# ---- 4. constant-variance allocation along theta ---------------------------------------------------------------
print("\n4. allocation of Proposition 2: eps^2 = theta sigma^2 / (c K_eff), eta^2 = (1 - theta) sigma^2, sigma^2 = 0.02, measured c K_eff")
print("   risk columns are in units of dw_typ^2: raw = Rayleigh deficit difference (odd cross term, noisy), sym = even part (cross term cancelled),")
print("   quad = sum_j (lambda_1 - lambda_j) e_j^2, pred = (quad - def_r |e|^2) / |w_r|^2 (first-order Rayleigh expansion, def_r = deficit of the noiseless run),")
print("   bounds = gap x sum e_j^2 and (lambda_1 - lambda_d) x sum e_j^2")
sig2 = 0.02
tots, rr, shares = [], [], []
for k, th in enumerate((0.1, 0.25, 0.5, 0.75, 0.9)):
    e2 = th * sig2 / cK1
    out = run(lr1, steps1, e2, Fm, (1 - th) * sig2, dw1, seed=12000 + k)
    m_, se_ = mean_se(out["s_tot"])
    raw, raw_se = mean_se(out["dL_tot"] / dw1 ** 2)
    sym, sym_se = mean_se(out["dL_sym"] / dw1 ** 2)
    qd, _ = mean_se(out["quad"] / dw1 ** 2)
    pr_, _ = mean_se(out["pred"] / dw1 ** 2)
    lo, _ = mean_se(out["lo"] / dw1 ** 2)
    hi, _ = mean_se(out["hi"] / dw1 ** 2)
    tots.append((m_, se_))
    shares.append((th, float(np.mean(out["perp"]) / np.mean(out["allp"]))))
    rr.append(dict(th=th, raw=raw, raw_se=raw_se, sym=sym, sym_se=sym_se, qd=qd, pr=pr_, lo=lo, hi=hi))
    print(f"   theta = {th:.2f}: eps^2 = {e2:.5f} (mu_typ = {Fm / e2:7.1f} hops), sigma_tot^2 = {m_:.5f} +- {se_:.5f} (target {sig2}); "
          f"raw {raw:.4f} +- {raw_se:.4f}, sym {sym:.4f} +- {sym_se:.4f}, quad {qd:.4f}, pred {pr_:.4f}, bounds [{lo:.4f}, {hi:.4f}]")
dev = max(abs(m_ / sig2 - 1) for m_, _ in tots)
check("weight variance stays at the target along the whole theta allocation (within 5%)", dev < 0.05, f"(largest deviation {dev * 100:.1f}%)")
worst_q = max(abs(r["sym"] / r["pr"] - 1) for r in rr)
check("symmetrised Rayleigh excess risk equals the first-order expansion (quad - def_r |e|^2) / |w_r|^2 (within 3%)", worst_q < 0.03, f"(largest deviation {worst_q * 100:.1f}%)")
bare = max(abs(r["sym"] / r["qd"] - 1) for r in rr)
print(f"   the bare quadratic form sum_j (lambda_1 - lambda_j) e_j^2 overstates the risk by up to {bare * 100:.0f}% here because the reference run already has def_r > 0 (about 0.1 against a gap of 1.0)")
inside = all(r["lo"] * 0.98 <= r["sym"] <= r["hi"] * 1.02 for r in rr)
check("symmetrised excess risk lies between gap x variance and (lambda_1 - lambda_d) x variance at every theta (2% slack)", inside)
cons = max(abs(r["raw"] - r["sym"]) / np.hypot(r["raw_se"], r["sym_se"]) for r in rr)
DUMP["sec4"] = {"sig2": sig2, "D": D, "LAM": LAM.tolist(), "dw1": float(dw1), "cK1": cK1,
                "rows": [dict(r, sig_tot=tots[i][0], sig_tot_se=tots[i][1], share=shares[i][1]) for i, r in enumerate(rr)]}
iso_margins = [r["sym"] / ((LAM[0] - LAM[1]) * (D - 1) * tots[i][0]) for i, r in enumerate(rr)]
check("isotropic-noise form of the Sec. V bound, (lambda_1 - lambda_2)(d - 1) sigma_tot^2, holds at every theta (2% slack)", min(iso_margins) >= 0.98,
      f"(risk / bound from {min(iso_margins):.3f} to {max(iso_margins):.3f}. It holds here because the perpendicular share of the error power is above (d-1)/d)")
check("raw estimate agrees with the symmetrised one within 3 standard errors", cons < 3.0, f"(largest difference {cons:.1f} standard errors)")
s_write = np.sum(1.0 / g[1:]) / np.sum(1.0 / g)
DUMP["sec4"]["s_write"] = float(s_write)
print(f"   share of the error power in the d-1 directions perpendicular to w*. The Rayleigh Hessian is zero along w* (scale invariance),")
print(f"   so only that share costs loss. Retention noise is isotropic (share (d-1)/d = {(D - 1) / D:.3f}). Write noise filtered by the Oja contraction rates g_j has")
print(f"   share sum_(j>=2) 1/g_j / sum_j 1/g_j = {s_write:.3f}. A mixture prediction at fixed total variance is theta x {s_write:.3f} + (1 - theta) x {(D - 1) / D:.3f}.")
worst_sh = 0.0
for th_, meas_ in shares:
    pred_ = th_ * s_write + (1 - th_) * (D - 1) / D
    worst_sh = max(worst_sh, abs(meas_ - pred_))
    print(f"   theta = {th_:.2f}: measured share {meas_:.4f}, mixture prediction {pred_:.4f}")
check("perpendicular share of the error power follows the mixture prediction (within 0.01)", worst_sh < 0.01, f"(largest difference {worst_sh:.4f})")
spread = max(r["sym"] for r in rr) / min(r["sym"] for r in rr)
print(f"   the symmetrised risk varies by {spread:.2f}x over theta at fixed weight variance (the bounds allow up to {(LAM[0] - LAM[-1]) / (LAM[0] - LAM[1]):.1f}x). The perpendicular share changes by {shares[-1][1] / shares[0][1]:.2f}x over the same range, an effect of the same size,")
print("   so the allocation holds the variance fixed and the loss is fixed only up to the spread of the gaps, which is the factor Proposition 2 carries as c.")
print("   The lower bound gap x variance is a first-order statement. Its margin here is about def_r / gap, the stationary loss of the learning rule itself.")

# ---- 5. what c K_eff does to the optimum ----------------------------------------------------------------------
print("\n5. tau_req(theta) at fixed T_w, N_act = 100: effect of c K_eff on the optimum (Sec. V expressions, sigma^2 = 0.04)")
T0, TAU_RET = 300.0, 10 * 3.156e7


def tau_req(theta, T, cK, sig2=0.04, N=100.0, x0=10.0):
    eps2 = theta * sig2 / cK
    eta2 = (1 - theta) * sig2
    xw = x0 * T0 / T
    mu = (1.0 / np.tanh(xw / 2)) / eps2
    Rlog = np.log(2 * TAU_RET / (eta2 * mu ** 2 * 1e-13 / N))
    hh = np.exp(0.5 * xw) * (-np.expm1(-xw))
    return (mu * (1e-13 / N) / hh) * np.exp((T0 / T) * Rlog)


th_grid = np.linspace(0.02, 0.995, 20000)
for T in (1000.0, 2000.0):
    th_f = (T - 2 * T0) / (T - T0)
    ref = None
    line = f"   T_w = {T:.0f} K, formula theta* = {th_f:.4f}: "
    for lab, cK in (("placeholder 4", 4.0), (f"measured {cK1:.1f} (lr 0.02)", cK1), (f"measured {cK2:.1f} (lr 0.01)", cK2)):
        t = tau_req(th_grid, T, cK)
        i = int(np.argmin(t))
        if ref is None:
            ref = t[i]
        line += f"[{lab}: theta* = {th_grid[i]:.4f}, tau_req x{t[i] / ref:.2f}] "
        check(f"theta* does not depend on c K_eff ({lab}, {T:.0f} K)", abs(th_grid[i] - th_f) < 2e-4)
    print(line)
print("   so c K_eff moves the absolute pulse length and bill, not the allocation.")

json.dump(DUMP, open("mc_data.json", "w"), indent=1, default=float)
print(f"\ntotal time {time.time() - t_start:.0f} s, failures: {failures if failures else 'none'}")
sys.exit(1 if failures else 0)
