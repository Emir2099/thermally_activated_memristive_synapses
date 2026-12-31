"""Numerical checks for Propositions 1, 1b and 2 and the lumped-RC results.
Retention horizon is now ten years instead of 1e7 s.
Run with:  python check_framework.py
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

kBT_eV = 0.025852            # kB*T0 at 300 K, in eV
T0 = 300.0
ALPHA = 0.5
EV = 1.602e-19               # J per eV
TAU_RET = 10 * 3.156e7       # ten years, in s
MU_MAX = 1e3
C_TH = 2.6e6 * np.pi * (5e-9) ** 2 * 5e-9     # J/K, r = L = 5 nm HfO2
G_TH = 5e-8                  # W/K, assumed input


def h(x, a=ALPHA):
    return np.exp(a * x) * (-np.expm1(-x))


def coth_half(x):
    return 1.0 / np.tanh(x / 2.0)


def R_of(tau_w, eta, tau_ret=TAU_RET):
    return 2.0 * tau_ret / (eta ** 2 * tau_w)


# ---- 0. sandwich corollary (alpha >= 1/2) ----------------------------------
rng = np.random.default_rng(0)
bad = 0
for _ in range(3000):
    a = rng.uniform(0.5, 1.0)
    u = 10 ** rng.uniform(np.log10(2.01), 12)
    xs = brentq(lambda x: np.exp(a * x) + np.exp((a - 1) * x) - u, 1e-12, np.log(u) / a + 2)
    E = xs * coth_half(xs)
    lo = np.log(u - 1) / a
    X = np.log(u) / a
    hi = X * coth_half(X)
    if not (lo <= E + 1e-9 and E <= hi + 1e-9):
        bad += 1
print(f"0. sandwich corollary: 3000 random (alpha, R*eps^2) cases, violations = {bad}")

# ---- A. isothermal feasibility wall ----------------------------------------
tau_w, eta, eps = 10e-9, 0.5, 0.1
R = R_of(tau_w, eta)
x_need = brentq(lambda x: np.log(h(x)) - np.log(R / MU_MAX), 1e-3, 300.0)
print(f"\nA. R = {R:.2e} (tau_w = 10 ns, eta = 0.5, ten years), mu_max = {MU_MAX:.0e}")
print(f"   isothermal feasibility needs x_max >= {x_need:.1f}, W_hop >= {x_need * kBT_eV:.2f} eV")
_xs = brentq(lambda x: np.exp(ALPHA * x) + np.exp((ALPHA - 1) * x) - R * eps ** 2, 1e-9, 400.0)
_E = _xs * coth_half(_xs) / eps ** 2
print(f"   unconstrained limit: x* = {_xs:.1f} (W_hop = {_xs * kBT_eV:.2f} eV), "
      f"E = {_E:.3e} kBT0 = {_E * kBT_eV * EV * 1e18:.1f} aJ")
for x in (2.32, 10.0, 20.0):
    print(f"   x_max = {x:5.2f}: retention floor on mu = R/h = {R / h(x):.2e}  (cap {MU_MAX:.0e})")


# ---- B. self-consistent Joule heating ---------------------------------------
def min_Tw(x0, tau0, tau_w, eta, eps, tau_ret=TAU_RET, mu_max=MU_MAX, a=ALPHA, Tmax=8000.0, N_act=1.0):
    """Smallest write temperature at which write rate, retention and precision hold.
    E_a is fixed by the write-rate condition, not chosen freely.
    N_act defects hop in parallel, so only tau0_eff = tau0 / N_act enters."""
    tau0 = tau0 / N_act
    Tw = np.arange(T0 + 1.0, Tmax, 1.0)[:, None]
    xw = x0 * T0 / Tw
    mu_lo = coth_half(xw) / eps ** 2
    u = np.linspace(0.0, 1.0, 300)[None, :]
    mu = mu_lo ** (1 - u) * mu_max ** u
    L = np.log(tau_w * h(xw, a) / (mu * tau0))                 # E_a / (kB Tw)
    slack = L * Tw / T0 - np.log(2 * tau_ret / (eta ** 2 * mu ** 2 * tau0))
    ok = (mu_lo <= mu_max) & (L > 0) & (slack >= 0)
    rows = np.where(ok.any(axis=1))[0]
    if rows.size == 0:
        return None
    i = rows[0]
    j = int(np.argmax(np.where(ok[i], slack[i], -np.inf)))
    Tw_i = float(Tw[i, 0])
    return Tw_i, float(L[i, j] * kBT_eV * Tw_i / T0), float(mu[i, j]), float(xw[i, 0])


def bill(Tw, tau_w):
    return (C_TH + G_TH * tau_w) * (Tw - T0)


print(f"\nB. Prop 1b, self-consistent (eta = 0.5, eps = 0.1, ten years, mu_max = 1e3, "
      f"C_th = {C_TH:.2e} J/K, G_th = {G_TH:.0e} W/K)")
for tw in (10e-9, 1e-9):
    for tau0 in (1e-13, 1e-12):
        for x0 in (2.32, 10.0, 20.0):
            out = min_Tw(x0, tau0, tw, eta, eps)
            if out is None:
                print(f"   tau_w={tw:.0e}, tau0={tau0:.0e}, x0={x0:5.2f}: no solution below 8000 K")
            else:
                Tw, Ea, mu, xw = out
                ion = mu * xw * kBT_eV * Tw / T0 * EV
                print(f"   tau_w={tw:.0e}, tau0={tau0:.0e}, x0={x0:5.2f}: Tw={Tw:6.0f} K, "
                      f"E_a={Ea:.2f} eV, mu={mu:6.0f}, thermal bill={bill(Tw, tw) * 1e15:7.1f} fJ, "
                      f"ionic work={ion * 1e18:5.1f} aJ")

print("\n   pulse-width sweep (tau0 = 1e-13 s, x0 = 10)")
for tw in (10e-9, 3e-9, 1e-9, 5e-10, 3e-10, 1e-10):
    out = min_Tw(10.0, 1e-13, tw, eta, eps)
    if out is None:
        print(f"   tau_w={tw:.0e} s: infeasible")
    else:
        print(f"   tau_w={tw:.0e} s: Tw={out[0]:6.0f} K, thermal bill={bill(out[0], tw) * 1e15:7.1f} fJ")

# ---- C. barrier modulation needed by a three-terminal cell ---------------------
print("\nC. three-terminal (H4 relaxed): barrier modulation needed so that retention alone fits mu_max")
for xw in (2.32, 10.0, 20.0):
    dE = kBT_eV * (np.log(R / MU_MAX) - np.log(h(xw)))
    print(f"   x_w = {xw:5.2f}: Delta E_a >= {dE:.2f} eV")

# ---- D. optimal variance split in three regimes ---------------------------------
print("\nD. Optimal variance split")
print("   units: energy per update in kB*T0*(c*K_eff/sigma_tot^2) for the first two regimes")


def uncapped(A):
    def g(t):
        u = A * t / (1 - t)
        return 1e300 if u <= 2.0 else np.log(u - 1.0) / (ALPHA * t)
    res = minimize_scalar(g, bounds=(3.0 / A, 1 - 1e-9), method="bounded")
    return res.x, res.fun


for A in (1e6, 1e12):
    t_u, E_u = uncapped(A)
    _u = A * t_u / (1 - t_u)
    _x = brentq(lambda x: np.exp(ALPHA * x) + np.exp((ALPHA - 1) * x) - _u, 1e-9, 400.0)
    print(f"   regime I (no cap), A={A:.0e}: theta*={t_u:.4f}, E={E_u:.1f}, "
          f"needs x_max >= x*={_x:.1f}")
    for xm in (10.0, 20.0):
        hx, ch = h(xm), coth_half(xm)
        C = np.exp(ALPHA * xm) * (1 + np.exp(-xm))

        def Ecap(lt):
            th = 1.0 / (1.0 + np.exp(-lt))
            return xm * max(A / ((1 - th) * hx), ch / th)

        res = minimize_scalar(Ecap, bounds=(-60.0, 10.0), method="bounded", options={"xatol": 1e-10})
        th_num = 1.0 / (1.0 + np.exp(-res.x))
        print(f"   regime II (isothermal cap x_max={xm:4.1f}), A={A:.0e}: theta*={th_num:.2e} "
              f"(C/(A+C)={C / (A + C):.2e}), E={res.fun:.2e}")

sigma2, cK = 0.04, 4.0
T_CAP = 2000.0
print(f"\n   regime III (heated, x0=10, tau0=1e-13 s, sigma_tot^2={sigma2}, c*K_eff={cK}, "
      f"T_w capped at {T_CAP:.0f} K): cost per update vs theta")
taus = np.geomspace(1e-9, 1e-6, 80)
best_all = None
for th in (0.15, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 0.98):
    eps_t = np.sqrt(th * sigma2 / cK)
    eta_t = np.sqrt((1 - th) * sigma2)
    best = None
    for tw in taus:
        out = min_Tw(10.0, 1e-13, tw, eta_t, eps_t, Tmax=T_CAP)
        if out is None:
            continue
        Eb = bill(out[0], tw)
        if best is None or Eb < best[0]:
            best = (Eb, tw, out[0], out[2])
    if best is None:
        print(f"   theta={th:4.2f} (eps={eps_t:.3f}, eta={eta_t:.3f}): infeasible")
        continue
    print(f"   theta={th:4.2f} (eps={eps_t:.3f}, eta={eta_t:.3f}): bill={best[0] * 1e15:6.1f} fJ "
          f"at tau_w={best[1]:.1e} s, Tw={best[2]:5.0f} K, mu={best[3]:5.0f}")
    if best_all is None or best[0] < best_all[0]:
        best_all = (best[0], th)
print(f"   cheapest on this grid: theta={best_all[1]}, bill={best_all[0] * 1e15:.1f} fJ")

# ---- E. spot checks quoted in the text ------------------------------------------
print("\nE. spot checks quoted in the text")
tw_, tau0_ = 10e-9, 1e-13
for Tw_, x0_ in ((842.1, 2.32), (744.5, 10.0), (653.9, 20.0)):
    xw_ = x0_ * T0 / Tw_
    mu_ = tw_ / tau0_ * np.exp(-1.2 / (kBT_eV * Tw_ / T0)) * h(xw_)
    print(f"   old-table row x0={x0_:5.2f}, Tw={Tw_} K, E_a=1.2 eV: hops per pulse = {mu_:.1e}")
Tw_ = 1731.0
xw_ = 10.0 * T0 / Tw_
lhs = Tw_ / T0 * np.log(tw_ * h(xw_) * eps ** 2 / (tau0_ * coth_half(xw_)))
rhs = np.log(2 * TAU_RET * eps ** 4 / (eta ** 2 * tau0_ * coth_half(xw_) ** 2))
print(f"   corollary of Prop 1b at Tw=1731 K: lhs={lhs:.2f}, rhs={rhs:.2f}, mu={coth_half(xw_) / eps ** 2:.0f}")

# ---- F. Prop 1(b) with both ceilings, brute force ---------------------------------
print("\nF. Prop 1(b) with x and mu ceilings: case formula vs brute force")


def prop1b(alpha, R_, eps_, xmax, mumax):
    def bnd(x):
        return max(coth_half(x) / eps_ ** 2, R_ / h(x, alpha))
    if bnd(xmax) > mumax:
        return None, None, None
    xc = 1e-30 if bnd(1e-30) <= mumax else brentq(lambda x: bnd(x) - mumax, 1e-30, xmax, xtol=1e-45)
    f1 = lambda x: R_ * x / h(x, alpha)
    f2 = lambda x: x * coth_half(x) / eps_ ** 2
    tgt = R_ * eps_ ** 2
    g = lambda x: np.exp(alpha * x) + np.exp((alpha - 1.0) * x) - tgt
    lo = max(0.0, np.log((1 - alpha) / alpha)) if alpha < 1 else 0.0
    xs_ = 0.0
    if g(lo) < 0 or (alpha >= 0.5 and tgt > 2.0):
        hi = np.log(max(tgt, 3.0)) / alpha + 5.0
        if g(hi) > 0 and (g(lo + 1e-12) < 0):
            xs_ = brentq(g, lo + 1e-12, hi)
    cands = [xc * bnd(xc), xmax * bnd(xmax)]
    if xs_ > 0 and xc <= xs_ <= xmax:
        cands.append(f2(xs_))
    general = min(cands)
    if alpha >= 0.5:
        three = f1(xmax) if xs_ >= xmax else (f2(xs_) if xs_ >= xc else f2(xc))
    else:
        three = None
    return general, three, xc


nfeas = nbad = nbad3 = 0
for alpha in (0.2, 0.35, 0.5, 0.75, 1.0):
    for eps_ in (0.05, 0.1, 0.5):
        for Re2 in (1.5, 5.0, 1e3, 1e8, 1e14):
            R_ = Re2 / eps_ ** 2
            for xm in (2.32, 10.0, 20.0, 70.0):
                for mm in (1e3, 1e6, 1e18):
                    gen, three, xc_ = prop1b(alpha, R_, eps_, xm, mm)
                    if gen is None:
                        continue
                    nfeas += 1
                    xs_grid = np.geomspace(xc_, xm, 200000)
                    vals = xs_grid * np.maximum(coth_half(xs_grid) / eps_ ** 2, R_ / h(xs_grid, alpha))
                    bf = vals.min()
                    if abs(gen - bf) / bf > 2e-3:
                        nbad += 1
                        print(f"   general mismatch alpha={alpha}, eps={eps_}, Re2={Re2}, xmax={xm}, mumax={mm}: {gen:.4e} vs {bf:.4e}")
                    if three is not None and abs(three - bf) / bf > 2e-3:
                        nbad3 += 1
                        print(f"   three-case mismatch alpha={alpha}, eps={eps_}, Re2={Re2}, xmax={xm}, mumax={mm}: {three:.4e} vs {bf:.4e}")
print(f"   feasible cases = {nfeas}, general-formula mismatches = {nbad}, three-case (alpha>=1/2) mismatches = {nbad3}")

# ---- G. short-pulse cutoff scales with tau0? -----------------------------------------
print("\nG. shortest feasible pulse (x0=10, T_w <= 8000 K, eta=0.5, eps=0.1, ten years)")
for tau0_ in (1e-14, 1e-13, 1e-12):
    tws = np.geomspace(1e-11, 1e-7, 41)
    feas = [tw for tw in tws if min_Tw(10.0, tau0_, tw, 0.5, 0.1) is not None]
    print(f"   tau0={tau0_:.0e}: shortest feasible tau_w on grid = {min(feas):.2e} s "
          f"(ratio tau_w/tau0 = {min(feas) / tau0_:.1e})")

# ---- H. ten-year numbers quoted for regime II -----------------------------------------
cK_, s2_ = 4.0, 0.04
A10 = 2 * TAU_RET / (10e-9 * cK_)
print(f"\nH. ten-year A = 2*tau_ret/(tau_w*cK) = {A10:.2e} (cK = 4, tau_w = 10 ns)")
for xm in (10.0, 20.0):
    C_ = np.exp(ALPHA * xm) * (1 + np.exp(-xm))
    mu_req = (A10 + C_) / h(xm) * cK_ / s2_
    print(f"   regime II, x_max={xm:4.1f}: theta*={C_ / (A10 + C_):.1e}, hops per update needed = {mu_req:.1e}")
E_V_nm = x_need * kBT_eV / (2 * 0.3)
print(f"   field for x_max={x_need:.1f} with q=2e, d=0.3 nm: {E_V_nm:.2f} V/nm = {E_V_nm * 10:.1f} MV/cm")

# ---- I. collective attempt rate N_act ---------------------------------------------
TAU_TH = C_TH / G_TH
N_SITES = 5e-9 / 0.3e-9                      # sites along a 5 nm filament at d = 0.3 nm
print(f"\nI. N_act (tau0_eff = tau0/N_act), tau0 = 1e-13 s, C_th/G_th = {TAU_TH * 1e12:.0f} ps, "
      f"sites per defect along the filament = {N_SITES:.0f}")
for N in (1.0, 100.0, 1000.0):
    for tw in (10e-9, 1e-9):
        for x0 in (2.32, 10.0, 20.0):
            out = min_Tw(x0, 1e-13, tw, 0.5, 0.1, N_act=N)
            if out is None:
                print(f"   N_act={N:5.0f}, tau_w={tw:.0e}, x0={x0:5.2f}: no solution below 8000 K")
            else:
                Tw, Ea, mu, xw = out
                print(f"   N_act={N:5.0f}, tau_w={tw:.0e}, x0={x0:5.2f}: Tw={Tw:6.0f} K, E_a={Ea:.2f} eV, "
                      f"mu={mu:5.0f}, net hops per defect={mu / N:6.2f}, bill={bill(Tw, tw) * 1e15:6.1f} fJ, "
                      f"ionic work={mu * x0 * kBT_eV * EV * 1e18:4.1f} aJ")


# ---- J. Regime III: exact optimiser and closed-form theta* --------------------------
def best_bill(theta, T_cap, x0=10.0, tau0_eff=1e-13, sig2=0.04, cK_=4.0, G=G_TH, C=C_TH,
              mu_max=MU_MAX, floor_mult=3.0, tau_ret=TAU_RET):
    """Exact minimum thermal bill over T_w <= T_cap, mu and tau_w at one theta.
    For T_w > 2 T0 the optimal mu is the precision floor, below 2 T0 it is mu_max."""
    eps2 = theta * sig2 / cK_
    eta2 = (1.0 - theta) * sig2
    T = np.arange(T0 + 1.0, T_cap + 0.5, 1.0)
    xw = x0 * T0 / T
    mu_lo = coth_half(xw) / eps2
    mu = np.where(T > 2 * T0, mu_lo, mu_max)
    Rlog = np.log(2 * tau_ret / (eta2 * mu ** 2 * tau0_eff))
    ok = (mu_lo <= mu_max) & (Rlog > 0)
    if not ok.any():
        return None
    tau_req = (mu * tau0_eff / h(xw)) * np.exp((T0 / T) * Rlog)
    tau_w = np.maximum(tau_req, floor_mult * C / G)
    b = np.where(ok, (C + G * tau_w) * (T - T0), np.inf)
    i = int(np.argmin(b))
    return b[i], T[i], tau_w[i], mu[i], bool(tau_req[i] < floor_mult * C / G)


def theta_opt(T_cap, **kw):
    ths = np.linspace(0.01, 0.995, 400)
    vals = []
    for t in ths:
        r = best_bill(t, T_cap, **kw)
        vals.append(np.inf if r is None else r[0])
    vals = np.array(vals)
    if not np.isfinite(vals).any():
        return None
    i = int(np.argmin(vals))
    lo, hi = ths[max(i - 3, 0)], ths[min(i + 3, len(ths) - 1)]
    f = lambda t: (best_bill(t, T_cap, **kw) or (np.inf,))[0]
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return res.x, res.fun, ths, vals


print("\nJ. Regime III exact optimiser (x0=10, sigma_tot^2=0.04, cK=4, mu_max=1e3, tau_w >= 3*C_th/G_th)")
print("   first, reproduce the earlier grid result at N_act=1, T_cap=2000 K, no floor, theta=0.8:")
r = best_bill(0.8, 2000.0, floor_mult=0.0)
print(f"   exact bill = {r[0] * 1e15:.1f} fJ at T_w={r[1]:.0f} K, tau_w={r[2]:.2e} s (earlier grid scan: 822.0 fJ)")
print("   and the N_act=1000 comparison without a floor (tau0_eff=1e-16), theta=0.8:")
for Tc in (1500.0, 2000.0):
    r = best_bill(0.8, Tc, tau0_eff=1e-16, floor_mult=0.0)
    r2 = best_bill(0.8, Tc, tau0_eff=1e-16, floor_mult=3.0)
    print(f"   T_cap={Tc:.0f}: no floor {r[0] * 1e15:.1f} fJ at tau_w={r[2] * 1e12:.0f} ps, "
          f"with 3*tau_th floor {r2[0] * 1e15:.1f} fJ at tau_w={r2[2] * 1e12:.0f} ps")
print("\n   closed form theta* = (T_cap - 2 T0)/(T_cap - T0) against the exact optimum")
print("   columns: N_act, G_th, T_cap, theta_exact, theta_closed, T_w/T_cap at optimum, floor binds, bill (fJ)")
for N in (1.0, 100.0, 1000.0):
    for G in (1e-8, 5e-8, 2e-7):
        for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
            out = theta_opt(Tc, tau0_eff=1e-13 / N, G=G)
            if out is None:
                print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: infeasible")
                continue
            th_n, b_n, ths, vals = out
            r = best_bill(th_n, Tc, tau0_eff=1e-13 / N, G=G)
            th_c = (Tc - 2 * T0) / (Tc - T0)
            print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: theta_exact={th_n:.3f}, theta_closed={th_c:.3f}, "
                  f"T_w/T_cap={r[1] / Tc:.3f}, floor={r[4]}, bill={b_n * 1e15:9.1f} fJ")

print("\n   10% plateaus: see section O (continuous edges)")


# ---- K. short-pulse cutoff: exact and closed form ----------------------------------------
def cutoff_exact(x0, eps_, eta_, tau0_, mu_max=1e4, Tmax=15000.0):
    T = np.linspace(T0 + 1.0, Tmax, 30000)
    xw = x0 * T0 / T
    mu = coth_half(xw) / eps_ ** 2
    Rlog = np.log(2 * TAU_RET / (eta_ ** 2 * mu ** 2 * tau0_))
    ratio = np.where(mu <= mu_max, (mu / h(xw)) * np.exp((T0 / T) * Rlog), np.inf)
    i = int(np.argmin(ratio))
    return ratio[i], T[i]


def cutoff_closed(x0, eps_, eta_, tau0_):
    Rl = 40.0
    for _ in range(60):
        mu = Rl / (x0 * eps_ ** 2)
        Rl = np.log(2 * TAU_RET / (eta_ ** 2 * mu ** 2 * tau0_))
    return (np.e ** 2 / 2) * Rl ** 2 / (eps_ ** 2 * x0 ** 2), T0 * Rl / 2


print("\nK. shortest feasible pulse, tau_w / tau0_eff, exact against self-consistent closed form (tau_eff = 1e-13 s, N_act = 1)")
print("   closed form: (e^2/2) R_log^2 / (eps^2 x0^2) at T_w = T0 R_log / 2, with mu = R_log/(x0 eps^2) iterated")
for x0 in (5.0, 10.0, 20.0):
    for e_ in (0.05, 0.1, 0.2):
        ex, Te = cutoff_exact(x0, e_, 0.5, 1e-13)
        cl, Tc_ = cutoff_closed(x0, e_, 0.5, 1e-13)
        print(f"   x0={x0:4.1f}, eps={e_:.2f}: exact={ex:9.1f} at {Te:5.0f} K, closed={cl:9.1f} at {Tc_:5.0f} K, "
              f"rel. error = {abs(cl - ex) / ex * 100:4.1f}%")
print("   same quantity at a realistic ceiling (tau_eff = 1e-13 s, N_act = 1; x0=10, eps=0.1, eta=0.5, mu_max=1e3, mu at the precision floor)")
for Tc in (1500.0, 2000.0, 2500.0, 6000.0):
    xw_ = 10.0 * T0 / Tc
    mu_ = coth_half(xw_) / 0.1 ** 2
    Rl_ = np.log(2 * TAU_RET / (0.25 * mu_ ** 2 * 1e-13))
    ratio_ = (mu_ / h(xw_)) * np.exp((T0 / Tc) * Rl_)
    print(f"   T_w={Tc:5.0f} K: tau_w/tau0_eff = {ratio_:9.3e}, mu = {mu_:5.0f}")

# ---- J2. closed form with the actual write temperature ------------------------------------
print("\nJ2. theta*(T_w) = (T_w - 2 T0)/(T_w - T0) using the write temperature at the exact optimum")
diffs_cap, diffs_nocap = [], []
for N in (1.0, 100.0, 1000.0):
    for G in (1e-8, 5e-8, 2e-7):
        for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
            out = theta_opt(Tc, tau0_eff=1e-13 / N, G=G)
            th_n = out[0]
            r = best_bill(th_n, Tc, tau0_eff=1e-13 / N, G=G)
            th_T = (r[1] - 2 * T0) / (r[1] - T0)
            (diffs_cap if r[1] >= Tc - 0.5 else diffs_nocap).append(abs(th_n - th_T))
print(f"   ceiling binds:        {len(diffs_cap)} cases, max |theta_exact - theta(T_w)| = {max(diffs_cap):.4f}")
print(f"   ceiling does not bind: {len(diffs_nocap)} cases, max |theta_exact - theta(T_w)| = {max(diffs_nocap):.4f} (1 K grid limits this)")

# ---- I2. pulse-length sweep and Regime III table at N_act = 100 -----------------------------
print("\nI2. pulse sweep at N_act=100 (tau0=1e-13 s, x0=10, eta=0.5, eps=0.1)")
for tw in (10e-9, 3e-9, 1e-9, 3e-10, 1e-10, 3e-11):
    out = min_Tw(10.0, 1e-13, tw, 0.5, 0.1, N_act=100.0)
    if out is None:
        print(f"   tau_w={tw:.0e} s: infeasible below 8000 K")
    else:
        print(f"   tau_w={tw:.0e} s: Tw={out[0]:6.0f} K, bill={bill(out[0], tw) * 1e15:7.1f} fJ")
print("\n   Regime III table at N_act=100, x0=10, T_cap=2000 K, G_th=5e-8, sigma_tot^2=0.04, cK=4, floor 3*tau_th")
for th in (0.15, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 0.98):
    r = best_bill(th, 2000.0, tau0_eff=1e-15)
    print(f"   theta={th:4.2f}: bill={r[0] * 1e15:6.2f} fJ at tau_w={r[2] * 1e9:5.2f} ns, T_w={r[1]:5.0f} K, mu={r[3]:5.0f}")
r = best_bill(0.824, 2000.0, tau0_eff=1e-15)
print(f"   at theta=0.824: {r[0] * 1e15:.2f} fJ")

# ---- E2. Prop 1b corollary at the N_act = 100 row ---------------------------------------------
tw2, te = 10e-9, 1e-15
Tw2 = 1107.0
xw2 = 10.0 * T0 / Tw2
lhs2 = Tw2 / T0 * np.log(tw2 * h(xw2) * 0.1 ** 2 / (te * coth_half(xw2)))
rhs2 = np.log(2 * TAU_RET * 0.1 ** 4 / (0.25 * te * coth_half(xw2) ** 2))
print(f"\nE2. corollary of Prop 1b, N_act=100 row (x0=10, 10 ns, T_w=1107 K): lhs={lhs2:.2f}, rhs={rhs2:.2f}, "
      f"mu={coth_half(xw2) / 0.1 ** 2:.0f}")

# ---- J3. continuous write temperature in the cases the 1 K grid could not resolve ---------------
def bill_cont(theta, T_cap, x0=10.0, tau0_eff=1e-13, sig2=0.04, cK_=4.0, G=G_TH, C=C_TH,
              mu_max=MU_MAX, floor_mult=3.0, tau_ret=TAU_RET):
    """Minimum bill over a continuous T_w in (2 T0, T_cap] at fixed theta, with mu at the precision floor."""
    tau_floor = floor_mult * C / G
    eps2 = theta * sig2 / cK_
    eta2 = (1.0 - theta) * sig2

    def obj(T):
        xw = x0 * T0 / T
        mu = coth_half(xw) / eps2
        Rlog = np.log(2 * tau_ret / (eta2 * mu ** 2 * tau0_eff))
        tau_req = (mu * tau0_eff / h(xw)) * np.exp((T0 / T) * Rlog)
        b = (C + G * np.maximum(tau_req, tau_floor)) * (T - T0)
        return np.where((mu <= mu_max) & (Rlog > 0), b, 1e30)

    Ts = np.linspace(2 * T0 + 1.0, T_cap, 6000)
    vals = obj(Ts)
    i = int(np.argmin(vals))
    lo, hi = Ts[max(i - 2, 0)], Ts[min(i + 2, len(Ts) - 1)]
    res = minimize_scalar(lambda t: float(obj(np.array([t]))[0]), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-9})
    return (res.fun, res.x) if res.fun < vals[i] else (vals[i], Ts[i])


print("\nJ3. continuous T_w: theta_exact against (T_w - 2 T0)/(T_w - T0) in the 8 cases where the ceiling does not bind")
cases = [(100.0, 1e-8, 2000.0), (100.0, 1e-8, 2500.0),
         (1000.0, 5e-8, 2000.0), (1000.0, 5e-8, 2500.0),
         (1000.0, 1e-8, 1500.0), (1000.0, 1e-8, 2000.0),
         (1000.0, 1e-8, 2500.0), (1000.0, 2e-7, 2500.0)]


def tau_req_fn(theta, T, N, x0=10.0, sig2=0.04, cK_=4.0):
    eps2 = theta * sig2 / cK_
    eta2 = (1.0 - theta) * sig2
    xw = x0 * T0 / T
    mu = coth_half(xw) / eps2
    Rlog = np.log(2 * TAU_RET / (eta2 * mu ** 2 * 1e-13 / N))
    return (mu * (1e-13 / N) / h(xw)) * np.exp((T0 / T) * Rlog)


worst = 0.0
for N, G, Tc in cases:
    f = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
    res = minimize_scalar(f, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
    b, T_opt = bill_cont(res.x, Tc, tau0_eff=1e-13 / N, G=G)
    th_f = (T_opt - 2 * T0) / (T_opt - T0)
    worst = max(worst, abs(res.x - th_f))
    ratio_ = tau_req_fn(res.x, T_opt, N) / (3.0 * C_TH / G)
    print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: T_opt={T_opt:9.3f} K, theta_opt={res.x:.6f}, "
          f"theta_formula={th_f:.6f}, diff={abs(res.x - th_f):.1e}, tau_req/floor = {ratio_:.6f}")
print(f"   largest difference = {worst:.1e}")
print("   mu_max clipping: smallest theta allowed by mu <= mu_max, against the formula, near 2 T0")
for Tc in (650.0, 700.0, 800.0, 900.0):
    xw_ = 10.0 * T0 / Tc
    th_min = coth_half(xw_) * 4.0 / (0.04 * MU_MAX)
    print(f"   T_w={Tc:4.0f} K: theta >= {th_min:.4f}, formula = {(Tc - 2 * T0) / (Tc - T0):.4f}")

# ---- K2. cutoff at the effective attempt time actually used in the table -------------------------
print("\nK2. shortest feasible pulse at each tau_eff (x0=10, eps=0.1, eta=0.5)")
worst_cl = {}
for N in (1, 100, 1000):
    te = 1e-13 / N
    ex, Te = cutoff_exact(10.0, 0.1, 0.5, te)
    cl, _ = cutoff_closed(10.0, 0.1, 0.5, te)
    print(f"   N_act={N:4d}, tau_eff={te:.0e} s: unconstrained min tau_w/tau_eff = {ex:.3e} at {Te:.0f} K "
          f"({ex * te * 1e12:.1f} ps), closed form {cl:.3e}")
    for Tc in (1500.0, 2000.0, 2500.0):
        xw_ = 10.0 * T0 / Tc
        mu_ = coth_half(xw_) / 0.1 ** 2
        Rl_ = np.log(2 * TAU_RET / (0.25 * mu_ ** 2 * te))
        rat_ = (mu_ / h(xw_)) * np.exp((T0 / Tc) * Rl_)
        print(f"      T_w={Tc:4.0f} K: tau_w/tau_eff = {rat_:.3e}, tau_w = {rat_ * te * 1e12:7.1f} ps, "
              f"{rat_ / ex:5.1f} times the unconstrained value")
    err = 0.0
    for x0 in (5.0, 10.0, 20.0):
        for e_ in (0.05, 0.1, 0.2):
            a_, _ = cutoff_exact(x0, e_, 0.5, te)
            b_, _ = cutoff_closed(x0, e_, 0.5, te)
            err = max(err, abs(b_ - a_) / a_)
    print(f"      closed form against scan over x0 in (5,10,20) and eps in (0.05,0.1,0.2): max error {err * 100:.1f}%")

# ---- L. what G_th implies about cell power -------------------------------------------------------
print("\nL. heating power P = G_th (T_w - T0) for the Prop 1b table rows, G_th = 5e-8 W/K")
rows = []
for N in (100.0, 1000.0):
    for tw in (10e-9, 1e-9):
        for x0 in (2.32, 10.0, 20.0):
            out = min_Tw(x0, 1e-13, tw, 0.5, 0.1, N_act=N)
            rows.append((N, tw, x0, out[0]))
Ps = [G_TH * (t - T0) * 1e6 for (_, _, _, t) in rows]
print(f"   P ranges from {min(Ps):.0f} to {max(Ps):.0f} uW over the 12 rows (Delta T from "
      f"{min(t for *_, t in rows) - T0:.0f} to {max(t for *_, t in rows) - T0:.0f} K)")
print(f"   C_th / (C_th + G_th * 1 ns) = {C_TH / (C_TH + G_TH * 1e-9) * 100:.1f}% (share of the bill at 1 ns, G_th = 5e-8 W/K)")
print(f"   G_th implied by Delta T = 1100 K at 100 uW: {100e-6 / 1100:.2e} W/K (R_th = {1100 / 100e-6:.1e} K/W)")
Tw_ = [t for (N, tw, x0, t) in rows if N == 100.0 and tw == 10e-9 and x0 == 10.0][0]
print(f"   example row (N_act=100, x0=10, 10 ns, T_w={Tw_:.0f} K), bill and power against G_th:")
for G in (5e-8, 1e-7, 2e-7, 1e-6, 1e-5):
    b = (C_TH + G * 10e-9) * (Tw_ - T0)
    print(f"      G_th={G:.0e} W/K: bill = {b * 1e15:9.1f} fJ, P = {G * (Tw_ - T0) * 1e6:8.0f} uW")

# ---- M. exact optimiser against the formula where the mu_max clip binds --------------------------
print("\nM. exact theta* against (T_w - 2 T0)/(T_w - T0) near 2 T0 (ceiling = T_cap, mu_max clip enforced)")
for Tc in (620.0, 640.0, 650.0, 700.0, 800.0, 900.0):
    row = []
    for N in (1, 100, 1000):
        th_, bill_, *_ = theta_opt(Tc, tau0_eff=1e-13 / N)
        row.append((th_, bill_))
    thmin_ = coth_half(10.0 * T0 / Tc) * 4.0 / (0.04 * MU_MAX)
    print(f"   T_cap={Tc:4.0f} K: exact theta* = {row[0][0]:.4f}, formula = {(Tc - 2 * T0) / (Tc - T0):.4f}, "
          f"theta_min = {thmin_:.4f}, bill (N_act = 1, 100, 1000) = "
          f"{row[0][1] * 1e9:.2f}, {row[1][1] * 1e9:.2f}, {row[2][1] * 1e9:.2f} nJ")

# ---- N. which constraint sets T_w in all 36 cases (continuous T_w) -------------------------------
print("\nN. classification of the 36 cases of section J with continuous T_w")
print("   ceiling = T_w at the cap, floor = tau_req(T_w) equals 3 C_th/G_th, interior = neither")
count = {"ceiling": 0, "floor": 0, "interior": 0, "infeasible": 0}
floor_rows = []
for N in (1.0, 100.0, 1000.0):
    for G in (1e-8, 5e-8, 2e-7):
        for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
            f = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
            res = minimize_scalar(f, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
            b, T_opt = bill_cont(res.x, Tc, tau0_eff=1e-13 / N, G=G)
            if b >= 1e29:
                count["infeasible"] += 1
                continue
            ratio_ = tau_req_fn(res.x, T_opt, N) / (3.0 * C_TH / G)
            if T_opt >= Tc - 1e-3:
                kind = "ceiling"
            elif abs(ratio_ - 1.0) < 1e-3:
                kind = "floor"
            else:
                kind = "interior"
            count[kind] += 1
            if kind != "ceiling":
                floor_rows.append((N, G, Tc, T_opt, ratio_, kind))
print(f"   ceiling: {count['ceiling']}, floor: {count['floor']}, interior (neither): {count['interior']}, "
      f"infeasible: {count['infeasible']}")
print("   cases where the ceiling does not bind, and the same case with the floor removed (floor_mult = 0):")
for N, G, Tc, T_opt, ratio_, kind in floor_rows:
    fz = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G, floor_mult=0.0)[0]
    rz = minimize_scalar(fz, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
    bz, Tz = bill_cont(rz.x, Tc, tau0_eff=1e-13 / N, G=G, floor_mult=0.0)
    tz = tau_req_fn(rz.x, Tz, N)
    # beta = -(d ln tau_req / dT)(T - T0) along the optimal split, at the floor-free optimum
    dT = 1e-3 * Tz
    lt = lambda T: np.log(tau_req_fn((T - 2 * T0) / (T - T0), T, N))
    beta = -(lt(Tz + dT) - lt(Tz - dT)) / (2 * dT) * (Tz - T0)
    where = "cap" if Tz >= Tc - 1e-3 else "interior"
    print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: {kind} T_w={T_opt:9.3f} K, tau_req/floor={ratio_:.6f} | "
          f"no floor: T_w={Tz:8.1f} K ({where}), tau={tz * 1e12:7.1f} ps, floor={3.0 * C_TH / G * 1e12:6.1f} ps, beta={beta:.2f}")
print("   interior optimum without a floor needs G tau = C/(beta - 1), which exceeds the floor 3 C/G only if beta < 4/3")

# ---- O. 10% bands with continuous edges ----------------------------------------------------------
def band_cont(Tc, N, G):
    """theta*, bill*, and the continuous edges of the set {theta : bill <= 1.10 bill*} (mu_max and floor enforced)."""
    f = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
    res = minimize_scalar(f, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-9})
    th_s, b_s = res.x, res.fun
    g = lambda th: f(th) - 1.10 * b_s
    # lower edge: walk down until the bill exceeds 1.10 b* (infeasible theta returns 1e30, which also counts)
    prev = th_s
    for th in np.linspace(th_s, 0.02, 600)[1:]:
        if g(th) > 0:
            lo = brentq(g, th, prev, xtol=1e-10)
            break
        prev = th
    else:
        lo = np.nan
    # upper edge: walk up in log(1 - theta)
    prev = th_s
    for k in np.linspace(0.0, 14.0, 800)[1:]:
        th = 1.0 - (1.0 - th_s) * np.exp(-k)
        if g(th) > 0:
            hi = brentq(g, prev, th, xtol=1e-12)
            break
        prev = th
    else:
        hi = np.nan
    return th_s, b_s, lo, hi


print("\nO. 10% plateau of the bill in theta, continuous edges (mu_max and floor enforced)")
print("   against the C_th = 0 parameter-free tau_w band, with the C_th share of the bill at theta*")
band_store = {}
for N, G in ((100.0, 5e-8), (100.0, 1e-8), (1000.0, 5e-8), (1000.0, 1e-8), (1000.0, 2e-7)):
    for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
        th_s, b_s, lo, hi = band_cont(Tc, N, G)
        band_store[(N, G, Tc)] = (th_s, b_s, lo, hi)
        sT = T0 / Tc
        th_p = (1 - 2 * sT) / (1 - sT)
        rt = lambda t: (t / th_p) ** (-(1 - 2 * sT)) * ((1 - t) / (1 - th_p)) ** (-sT)
        lo_p = brentq(lambda t: rt(t) - 1.10, 1e-6, th_p)
        hi_p = brentq(lambda t: rt(t) - 1.10, th_p, 1 - 1e-6)
        bc, Topt = bill_cont(th_s, Tc, tau0_eff=1e-13 / N, G=G)
        tauw = max(tau_req_fn(th_s, Topt, N), 3.0 * C_TH / G)
        cshare = C_TH / (C_TH + G * tauw) * 100
        kind = "ceiling" if Topt >= Tc - 1e-3 else "floor"
        print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f} ({kind:7s}): theta*={th_s:.4f}, band=[{lo:.4f}, {hi:.4f}], "
              f"tau_w-only band=[{lo_p:.2f}, {hi_p:.2f}], C_th share={cshare:4.1f}%")

print("\n   why the band is wide when the floor binds: E = 4 C_th (T_w(theta) - T0), so the C_th factor cancels and")
print("   E <= 1.10 E* means T_w(theta) - T0 <= 1.10 (T* - T0) = T_10. The band edges are the theta with tau_req(theta, T_10) = floor.")
for (N, G, Tc), (th_s, b_s, lo, hi) in band_store.items():
    bc, Topt = bill_cont(th_s, Tc, tau0_eff=1e-13 / N, G=G)
    if Topt >= Tc - 1e-3:
        continue
    floor_ = 3.0 * C_TH / G
    T10 = T0 + 1.10 * (Topt - T0)
    if T10 > Tc:
        T_lo = bill_cont(lo, Tc, tau0_eff=1e-13 / N, G=G)[1]
        T_hi = bill_cont(hi, Tc, tau0_eff=1e-13 / N, G=G)[1]
        print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: T*={Topt:7.1f} K, T_10={T10:7.1f} K exceeds the cap, so the identity does not apply | "
              f"bill edges [{lo:.4f}, {hi:.4f}] are pinned by the ceiling (T_w = {T_lo:.1f} K and {T_hi:.1f} K at the edges)")
        continue
    k = lambda th: np.log(tau_req_fn(th, T10, N) / floor_)
    th_p = (T10 - 2 * T0) / (T10 - T0)
    e_lo = brentq(k, 0.12, th_p, xtol=1e-12) if k(0.12) > 0 else np.nan
    e_hi = brentq(k, th_p, 1 - 1e-9, xtol=1e-14)
    dT = 1e-3 * Topt
    lt = lambda T: np.log(tau_req_fn((T - 2 * T0) / (T - T0), T, N))
    beta = -(lt(Topt + dT) - lt(Topt - dT)) / (2 * dT) * (Topt - T0)
    drop = floor_ / tau_req_fn(th_s, T10, N)
    print(f"   N={N:5.0f}, G={G:.0e}, T_cap={Tc:5.0f}: T*={Topt:7.1f} K, T_10={T10:7.1f} K, beta={beta:.2f}, "
          f"tau_req(theta*, T_10) is {drop:.2f}x below the floor | edges from T_10: [{e_lo:.4f}, {e_hi:.4f}], from the bill: [{lo:.4f}, {hi:.4f}]")

print("\n   range of the 10% band over every floor-binding case of section N:")
los_, his_ = [], []
for N, G, Tc, T_opt, ratio_, kind in floor_rows:
    _, _, lo, hi = band_store[(N, G, Tc)] if (N, G, Tc) in band_store else band_cont(Tc, N, G)
    los_.append(lo)
    his_.append(hi)
print(f"   {len(floor_rows)} cases: lower edge in [{min(los_):.4f}, {max(los_):.4f}], upper edge in [{min(his_):.4f}, {max(his_):.4f}]")

# ---- Q. beta(T) along the optimal split ------------------------------------------------------------
print("\nQ. beta = -(T_w - T0) d ln tau_req / dT_w along theta*(T_w), x0 = 10, sigma_tot^2 = 0.04, cK = 4")
print("   a floor-free interior optimum needs beta < 4/3 to lie above the floor 3 C_th/G_th (section N)")
for N in (1.0, 100.0, 1000.0):
    row = []
    for T in (650, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000):
        dT = 1e-3 * T
        lt = lambda t: np.log(tau_req_fn((t - 2 * T0) / (t - T0), t, N))
        row.append((T, -(lt(T + dT) - lt(T - dT)) / (2 * dT) * (T - T0)))
    Tgrid = np.linspace(650.0, 9000.0, 4000)
    lt = lambda t: np.log(tau_req_fn((t - 2 * T0) / (t - T0), t, N))
    bet = np.array([-(lt(t * 1.001) - lt(t * 0.999)) / (0.002 * t) * (t - T0) for t in Tgrid])
    idx = np.where(bet < 4.0 / 3.0)[0]
    Tx = Tgrid[idx[0]] if len(idx) else np.nan
    print(f"   N_act={N:5.0f}: " + ", ".join(f"{T}K:{b:.2f}" for T, b in row) + f" | min over 650-2500 K = "
          f"{bet[(Tgrid <= 2500)].min():.2f}, max = {bet[(Tgrid <= 2500)].max():.2f}, first T with beta < 4/3: {Tx:.0f} K")

# ---- P. C_th share at 1 ns and total hops per defect ----------------------------------------------
print("\nP. C_th share of the bill at tau_w = 1 ns, and total hops per defect in the Table I rows")
for G in (1e-8, 5e-8, 9e-8, 2e-7):
    print(f"   G_th={G:.0e} W/K: C_th/(C_th + G_th tau_w) = {C_TH / (C_TH + G * 1e-9) * 100:5.2f}%   (C_th/(G_th tau_w) = {C_TH / (G * 1e-9) * 100:5.2f}%)")
print("   N_act, x0, tau_w, T_w, mu (net), net hops per defect, total (forward + backward) hops per defect, rms spread sqrt(total)")
for N in (100.0, 1000.0):
    for tw in (10e-9, 1e-9):
        for x0 in (2.32, 10.0, 20.0):
            out = min_Tw(x0, 1e-13, tw, 0.5, 0.1, N_act=N)
            xw_ = x0 * T0 / out[0]
            mu_ = coth_half(xw_) / 0.1 ** 2
            tot = mu_ * coth_half(xw_) / N
            print(f"   N={N:5.0f}, x0={x0:5.2f}, tau_w={tw:.0e}: T_w={out[0]:5.0f} K, mu={mu_:5.0f}, "
                  f"net/defect={mu_ / N:5.2f}, total/defect={tot:5.1f}, sqrt(total)={np.sqrt(tot):4.1f}")

# ---- R. lumped RC transient: C dT/dt + G (T - T0) = P, constant-power pulse ---------------------------
from scipy.integrate import quad

_GL_X, _GL_W = np.polynomial.legendre.leggauss(500)


def T_of_s(s, T_inf):
    """Temperature at t = s * tau_th for a square power pulse that would settle at T_inf."""
    return T0 + (T_inf - T0) * (1.0 - np.exp(-s))


_CX, _CW = np.polynomial.legendre.leggauss(200)
_COOL_PANELS = ((0.0, 0.5), (0.5, 2.0), (2.0, 6.0), (6.0, 14.0))


def cool_var(T_pk, Rlog):
    """Zero-bias tail after the pulse ends: x = 0, so forward and backward hops each run at Gamma_a(T) and add variance
    2 Gamma_a(T) and no net hops. The cell cools as T0 + (T_pk - T0) exp(-u), u = (t - tau_w)/tau_th.
    Returns int_0^inf 2 exp(-Rlog T0 / T_cool(u)) du in units of tau_th / tau_eff, truncated at u = 14
    (beyond that the rate is the retention rate at T0, which (R) already counts)."""
    tot = 0.0
    for a, b in _COOL_PANELS:
        u = 0.5 * (b - a) * (_CX + 1.0) + a
        T = T0 + (T_pk - T0) * np.exp(-u)
        tot += float(np.sum(0.5 * (b - a) * _CW * 2.0 * np.exp(-Rlog * T0 / T)))
    return tot


def steady_hold_tail(Tw, k, Rlog, x0):
    """Tail fraction for the steady model: the cell sits at T_w for the whole pulse (in-pulse variance
    k exp(-Rlog T0/T_w)(e^{a x_w} + e^{-(1-a) x_w}) in units of tau_th/tau_eff), then cools from T_w."""
    xw = x0 * T0 / Tw
    var_on = k * np.exp(-Rlog * T0 / Tw) * (np.exp(ALPHA * xw) + np.exp(-(1 - ALPHA) * xw))
    return cool_var(Tw, Rlog) / var_on


def hop_integrals(T_inf, k, Rlog, x0, cool=False):
    """int_0^k Gamma_a h ds and int_0^k Gamma_a (e^{a x} + e^{-(1-a) x}) ds in units of tau_th / tau_eff, with
    Gamma_a(T) tau_eff = exp(-Rlog T0 / T) (E_a = kB T0 Rlog) and x(T) = x0 T0 / T (fixed hop work).
    Gauss-Legendre, 500 nodes, checked against adaptive quadrature in section R1.
    With cool=True the second integral also includes the zero-bias cool-down tail (section T)."""
    s = 0.5 * k * (_GL_X + 1.0)
    w = 0.5 * k * _GL_W
    T = T_of_s(s, T_inf)
    x = x0 * T0 / T
    G_ = np.exp(-Rlog * T0 / T)
    a_ = float(np.sum(w * G_ * h(x)))
    b_ = float(np.sum(w * G_ * (np.exp(ALPHA * x) + np.exp(-(1 - ALPHA) * x))))
    if cool:
        b_ += cool_var(T_of_s(k, T_inf), Rlog)
    return a_, b_


def T_inf_for_mu(mu, k, Rlog, x0, tau_th_over_tau_eff):
    f = lambda Ti: np.log(tau_th_over_tau_eff * hop_integrals(Ti, k, Rlog, x0)[0]) - np.log(mu)
    if f(30000.0) < 0:
        return np.nan
    return brentq(f, T0 + 1.0, 30000.0, xtol=1e-7)


def steady_T(mu, k, Rlog, x0, tau_th_over_tau_eff):
    """Steady-heating write temperature: Gamma_a(T) tau_w h(x) = mu."""
    f = lambda T: (np.log(k * tau_th_over_tau_eff) - Rlog * T0 / T + np.log(h(x0 * T0 / T)) - np.log(mu))
    return brentq(f, T0 + 1.0, 30000.0, xtol=1e-9)


def exact_square_pulse(theta, k, N, G, x0=10.0, sig2=0.04, cK_=4.0, n_iter=6, cool=False):
    """Constant-power pulse of length k tau_th with exact transient heating. mu is set by the precision floor
    mu = F_eff / eps^2 with F_eff the hop-weighted Fano factor, E_a by retention. Returns (E, T_inf, T_peak, mu) or None."""
    eps2 = theta * sig2 / cK_
    eta2 = (1.0 - theta) * sig2
    tau_eff = 1e-13 / N
    ratio = (C_TH / G) / tau_eff
    mu = coth_half(x0 * T0 / 1500.0) / eps2
    Ti = np.nan
    for _ in range(n_iter):
        Rlog = np.log(2 * TAU_RET / (eta2 * mu ** 2 * tau_eff))
        if Rlog <= 0:
            return None
        Ti = T_inf_for_mu(mu, k, Rlog, x0, ratio)
        if not np.isfinite(Ti):
            return None
        a_, b_ = hop_integrals(Ti, k, Rlog, x0, cool=cool)
        mu = (b_ / a_) / eps2
    Rlog = np.log(2 * TAU_RET / (eta2 * mu ** 2 * tau_eff))
    if Rlog <= 0:
        return None
    Ti = T_inf_for_mu(mu, k, Rlog, x0, ratio)
    if not np.isfinite(Ti):
        return None
    return C_TH * k * (Ti - T0), Ti, T0 + (Ti - T0) * (1 - np.exp(-k)), mu


print("\nR. lumped RC transient, square power pulse P = G (T_inf - T0), hop work fixed, E_a fixed by retention")
print("   R1. pulse length k = tau_w / tau_th for N_act = 100, x0 = 10, eps = 0.1, eta = 0.5, G_th = 5e-8 W/K (tau_th = %.1f ps)"
      % (C_TH / G_TH * 1e12))
print("   steady T_w is the steady-heating write temperature for that tau_w. mu_tr/mu is the transient hop count at T_inf = T_w.")
print("   T_inf* restores mu and T_peak = T0 + (T_inf* - T0)(1 - exp(-k)) is the temperature the cell reaches.")
print("   E_steady = (C + G tau_w)(T_w - T0), E_sq = G (T_inf* - T0) tau_w. F_eff/F is the Fano factor over coth(x_w/2).")
print("   k   T_w(steady)  mu_tr/mu   T_inf*   T_peak   (T_peak-T0)/(T_w-T0)   E_sq/E_steady   F_eff/F   (k - lag)/k")
print("   lag = ln(Lambda (1 - T0/T_w)) + gamma_E in units of tau_th, Lambda = E_a/(kB T_w): the first-order loss of useful heating time")
tau_eff_ = 1e-13 / 100.0
worst_gl = 0.0
for k in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0):
    tau_w_ = k * C_TH / G_TH
    out = min_Tw(10.0, 1e-13, tau_w_, 0.5, 0.1, N_act=100.0)
    Tw_, Ea_, mu_, xw_ = out
    Rlog_ = Ea_ / kBT_eV
    ratio_tau = C_TH / G_TH / tau_eff_
    a_, b_ = hop_integrals(Tw_, k, Rlog_, 10.0)
    qa, _ = quad(lambda ss: np.exp(-Rlog_ * T0 / T_of_s(ss, Tw_)) * h(10.0 * T0 / T_of_s(ss, Tw_)), 0.0, k,
                 limit=300, epsabs=0.0, epsrel=1e-11)
    worst_gl = max(worst_gl, abs(a_ / qa - 1.0))
    mu_tr = ratio_tau * a_
    Tinf = T_inf_for_mu(mu_, k, Rlog_, 10.0, ratio_tau)
    Tpk = T0 + (Tinf - T0) * (1 - np.exp(-k))
    E_steady = (C_TH + G_TH * tau_w_) * (Tw_ - T0)
    E_sq = G_TH * (Tinf - T0) * tau_w_
    a2, b2 = hop_integrals(Tinf, k, Rlog_, 10.0)
    Lam_ = Rlog_ * T0 / Tw_
    lag_ = np.log(Lam_ * (1 - T0 / Tw_)) + np.euler_gamma
    print(f"   {k:4.0f}   {Tw_:7.1f} K   {mu_tr / mu_:7.3f}   {Tinf:7.1f}  {Tpk:7.1f}      {(Tpk - T0) / (Tw_ - T0):8.3f}"
          f"              {E_sq / E_steady:7.3f}     {b2 / a2 / coth_half(xw_):6.3f}     {(k - lag_) / k:7.3f}   (lag = {lag_:.2f})")
print(f"   Gauss-Legendre against adaptive quadrature: largest relative difference {worst_gl:.1e}")

print("\n   R2. the four floor-binding optima of section N at tau_w = 3 tau_th (theta* from the steady formula)")
print("   mu_tr/mu is the transient hop count at T_inf = T_w. T_inf*, T_peak restore mu. E_steady uses the steady formula, E_sq the exact square pulse.")
reg3 = [(100.0, 1e-8, 1844.039), (1000.0, 5e-8, 1761.068), (1000.0, 1e-8, 1441.975), (1000.0, 2e-7, 2202.710)]
for N, G, Tw_ in reg3:
    th = (Tw_ - 2 * T0) / (Tw_ - T0)
    eps2 = th * 0.04 / 4.0
    eta2 = (1.0 - th) * 0.04
    tau_eff_ = 1e-13 / N
    xw_ = 10.0 * T0 / Tw_
    mu_ = coth_half(xw_) / eps2
    Rlog_ = np.log(2 * TAU_RET / (eta2 * mu_ ** 2 * tau_eff_))
    tau_th = C_TH / G
    ratio_tau = tau_th / tau_eff_
    a_, b_ = hop_integrals(Tw_, 3.0, Rlog_, 10.0)
    mu_tr = ratio_tau * a_
    Tinf3 = T_inf_for_mu(mu_, 3.0, Rlog_, 10.0, ratio_tau)
    Tpk3 = T0 + (Tinf3 - T0) * (1 - np.exp(-3.0))
    E_steady = (C_TH + G * 3.0 * tau_th) * (Tw_ - T0)
    E3 = G * (Tinf3 - T0) * 3.0 * tau_th
    print(f"   N={N:5.0f}, G={G:.0e}: T_w={Tw_:7.1f} K, theta*={th:.3f}, tau_th={tau_th * 1e12:6.1f} ps | mu_tr/mu={mu_tr / mu_:.3f}, "
          f"T_inf*={Tinf3:7.1f} K, T_peak={Tpk3:7.1f} K ({Tpk3 / Tw_:.3f} T_w), E_steady={E_steady * 1e15:.3f} fJ, E_sq={E3 * 1e15:.3f} fJ")

print("\n   R3. exact constant-power pulse minimised over theta and tau_w with T_peak <= T_cap, against the steady-heating optimum")
print("   (section N optimiser, floor 3 tau_th) at the same ceiling. Precision uses the hop-weighted Fano factor.")
print("   N_act   G_th    T_cap | steady: theta*   T_w     tau_w/tau_th   bill (fJ) | exact: theta   k=tau_w/tau_th   T_peak    E (fJ)   E_exact/E_steady   theta formula at T_peak")
exact_rows = []
for N, G in ((100.0, 5e-8), (100.0, 1e-8), (1000.0, 5e-8), (1000.0, 1e-8), (1000.0, 2e-7)):
    for Tc in (2000.0, 2500.0):
        fN = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
        rN = minimize_scalar(fN, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
        bN, TN = bill_cont(rN.x, Tc, tau0_eff=1e-13 / N, G=G)
        tauN = max(tau_req_fn(rN.x, TN, N), 3.0 * C_TH / G)
        best = (np.inf,)
        for th in np.linspace(0.40, 0.97, 20):
            for k in np.geomspace(0.3, 40.0, 46):
                r = exact_square_pulse(th, k, N, G)
                if r is None or r[3] > MU_MAX or r[2] > Tc:
                    continue
                if r[0] < best[0]:
                    best = (r[0], th, k, r[1], r[2], r[3])
        if len(best) == 1:
            print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | steady: {rN.x:.3f}  {TN:7.1f}  {tauN / (C_TH / G):8.2f}  {bN * 1e15:8.3f} | exact: no feasible pulse on the grid")
            continue
        # local refinement around the coarse optimum
        for th in np.arange(max(0.05, best[1] - 0.045), min(0.99, best[1] + 0.045) + 1e-9, 0.005):
            for k in best[2] * np.exp(np.linspace(-0.25, 0.25, 31)):
                r = exact_square_pulse(th, k, N, G)
                if r is None or r[3] > MU_MAX or r[2] > Tc:
                    continue
                if r[0] < best[0]:
                    best = (r[0], th, k, r[1], r[2], r[3])
        exact_rows.append((N, G, Tc, rN.x, TN, bN, best))
        print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | steady: {rN.x:.3f}  {TN:7.1f}  {tauN / (C_TH / G):8.2f}  {bN * 1e15:8.3f} | "
              f"exact: {best[1]:.3f}   {best[2]:8.2f}   {best[4]:7.1f}  {best[0] * 1e15:8.3f}   {best[0] / bN:6.3f}"
              f"            {(best[4] - 2 * T0) / (best[4] - T0):.3f}")
ratios = [r_[6][0] / r_[5] for r_ in exact_rows]
dth = [abs(r_[6][1] - (r_[6][4] - 2 * T0) / (r_[6][4] - T0)) for r_ in exact_rows]
print(f"   E_exact / E_steady over the {len(ratios)} cases: {min(ratios):.3f} to {max(ratios):.3f}; "
      f"|theta_exact - theta formula at T_peak| up to {max(dth):.3f} (grid 0.005)")

print("\n   R4. 10% plateau of the exact constant-power energy in theta (T_peak <= T_cap), against the steady-heating band of section O")
print("   N_act   G_th    T_cap | steady band (section O)    | exact: theta_opt   band")


def exact_E_of_theta(th, N, G, Tc):
    best = (np.inf, None)
    for k in np.geomspace(0.25, 40.0, 40):
        r = exact_square_pulse(th, k, N, G, n_iter=5)
        if r is not None and r[3] <= MU_MAX and r[2] <= Tc and r[0] < best[0]:
            best = (r[0], k)
    if best[1] is None:
        return np.inf
    for k in best[1] * np.exp(np.linspace(-0.12, 0.12, 13)):
        r = exact_square_pulse(th, k, N, G, n_iter=5)
        if r is not None and r[3] <= MU_MAX and r[2] <= Tc and r[0] < best[0]:
            best = (r[0], k)
    return best[0]


exact_band_store = {}
for N, G, Tc in ((100.0, 5e-8, 2500.0), (100.0, 1e-8, 2500.0), (1000.0, 5e-8, 2500.0), (1000.0, 1e-8, 2500.0), (1000.0, 2e-7, 2500.0),
                 (100.0, 1e-8, 2000.0), (1000.0, 1e-8, 2000.0)):
    ths = np.array(list(np.arange(0.15, 0.9501, 0.025)) + [0.96, 0.97, 0.98, 0.99, 0.995])
    Es = np.array([exact_E_of_theta(t, N, G, Tc) for t in ths])
    i0 = int(np.argmin(Es))
    ok = Es <= 1.10 * Es[i0]
    lo_i = i0
    while lo_i > 0 and ok[lo_i - 1]:
        lo_i -= 1
    hi_i = i0
    while hi_i < len(ths) - 1 and ok[hi_i + 1]:
        hi_i += 1
    # linear interpolation of the 1.10 crossing
    def cross(i_in, i_out):
        if i_out < 0 or i_out >= len(ths) or not np.isfinite(Es[i_out]):
            return ths[i_in]
        f_in, f_out = Es[i_in] / Es[i0], Es[i_out] / Es[i0]
        return ths[i_in] + (ths[i_out] - ths[i_in]) * (1.10 - f_in) / (f_out - f_in)
    lo_e = cross(lo_i, lo_i - 1)
    hi_e = cross(hi_i, hi_i + 1)
    steady = band_store.get((N, G, Tc))
    st = f"[{steady[2]:.3f}, {steady[3]:.3f}]" if steady else "(not in section O)"
    print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | {st:26s} | {ths[i0]:.3f}          [{lo_e:.3f}, {hi_e:.3f}]")
    exact_band_store[(N, G, Tc)] = (ths[i0], lo_e, hi_e)

# ---- S. G_th sweep with power-normalised reporting ---------------------------------------------------
print("\nS. G_th sweep. T_w in the Prop 1b table does not depend on G_th. E = (C_th + G_th tau_w)(T_w - T0), P = G_th (T_w - T0),")
print("   E/G_th = (1 + C_th/(G_th tau_w)) tau_w (T_w - T0). k = tau_w / tau_th shows where the steady-heating formula is accurate (section R1: mu within 5% at k = 50).")
print("   S1. Prop 1b rows, x0 = 10, eps = 0.1, eta = 0.5")
print("   N_act  tau_w   T_w(K)   G_th      k     E (fJ)    P (uW)   tau_w (T_w - T0) (K ns)")
for N in (100.0, 1000.0):
    for tw in (10e-9, 1e-9):
        Tw_, Ea_, mu_, xw_ = min_Tw(10.0, 1e-13, tw, 0.5, 0.1, N_act=N)
        for G in (1e-8, 5e-8, 9e-8, 2e-7):
            E = (C_TH + G * tw) * (Tw_ - T0)
            print(f"   {N:5.0f}  {tw * 1e9:4.0f} ns  {Tw_:6.0f}   {G:.0e}  {tw / (C_TH / G):6.1f}  {E * 1e15:8.1f}  {G * (Tw_ - T0) * 1e6:8.1f}   {tw * 1e9 * (Tw_ - T0):8.0f}")

print("   S2. Regime III optimum (steady heating, floor 3 tau_th) against G_th, ceiling 2000 K and 2500 K, x0 = 10")
print("   N_act   G_th    T_cap | theta*    T_w(K)   tau_w/tau_th   E (fJ)   P (uW)   E/G_th (K ns)   binding")
for N in (100.0, 1000.0):
    for G in (1e-8, 5e-8, 9e-8, 2e-7):
        for Tc in (2000.0, 2500.0):
            fN = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
            rN = minimize_scalar(fN, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
            bN, TN = bill_cont(rN.x, Tc, tau0_eff=1e-13 / N, G=G)
            tauN = max(tau_req_fn(rN.x, TN, N), 3.0 * C_TH / G)
            kind = "ceiling" if TN >= Tc - 1e-3 else "floor"
            print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | {rN.x:.3f}   {TN:7.1f}   {tauN / (C_TH / G):8.2f}    {bN * 1e15:7.3f}  {G * (TN - T0) * 1e6:7.1f}   {bN / G * 1e9:9.0f}      {kind}")

# ---- T. cool-down tail after the pulse ends ---------------------------------------------------------------
print("\nT. cool-down tail. When the pulse ends the bias is zero (x = 0, h = 0) but the filament is still hot for about tau_th.")
print("   Forward and backward hops then run at Gamma_a(T_cool) each, adding variance 2 Gamma_a(T_cool) and no net hops.")
print("   Var_cool / Var_on is the extra variance, and F_tot = (Var_on + Var_cool) / mu_on is the Fano factor the precision constraint sees.")
worst_cool = 0.0
for Tpk_, Rl_ in ((1829.1, 45.0), (2608.2, 40.0), (4244.5, 38.0), (1400.0, 50.0), (2000.0, 30.0)):
    q_, _ = quad(lambda u: 2.0 * np.exp(-Rl_ * T0 / (T0 + (Tpk_ - T0) * np.exp(-u))), 0.0, 14.0, limit=400, epsabs=0.0, epsrel=1e-12)
    worst_cool = max(worst_cool, abs(cool_var(Tpk_, Rl_) / q_ - 1.0))
print(f"   T1. 4-panel Gauss-Legendre cool-down integral against adaptive quadrature: largest relative difference {worst_cool:.1e}")
assert worst_cool < 1e-9

print("\n   T2. R1 cases (N_act = 100, x0 = 10, eps = 0.1, eta = 0.5, G_th = 5e-8 W/K), pulse that restores mu (T_inf*)")
print("   k    T_peak   Var_cool/Var_on   F_on   F_tot   F_tot/F_on  |  steady model, cell held at T_w for the whole pulse then cooling from T_w: Var_cool/Var_on")
prev = np.inf
for k in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0):
    tau_w_ = k * C_TH / G_TH
    Tw_, Ea_, mu_, xw_ = min_Tw(10.0, 1e-13, tau_w_, 0.5, 0.1, N_act=100.0)
    Rlog_ = Ea_ / kBT_eV
    ratio_tau = C_TH / G_TH / (1e-13 / 100.0)
    Tinf = T_inf_for_mu(mu_, k, Rlog_, 10.0, ratio_tau)
    a2, b2 = hop_integrals(Tinf, k, Rlog_, 10.0)
    _, b2c = hop_integrals(Tinf, k, Rlog_, 10.0, cool=True)
    frac_hold = steady_hold_tail(Tw_, k, Rlog_, 10.0)
    frac = (b2c - b2) / b2
    assert frac < prev
    prev = frac
    print(f"   {k:4.0f}  {T0 + (Tinf - T0) * (1 - np.exp(-k)):7.1f}   {frac:9.3f}        {b2 / a2:6.3f} {b2c / a2:6.3f}   {b2c / b2:7.3f}"
          f"     |  {frac_hold:8.3f}")

print("\n   T3. lag formula with and without the field factor h(x) at first order, exact E_a from section R1")
print("   bare: a = Lambda (1 - T0/T_w).  with h: a = (Lambda - x_w h'(x_w)/h(x_w)) (1 - T0/T_w).  lag = ln a + gamma_E, mu_tr/mu = (k - lag)/k")
print("   k   exact mu_tr/mu   bare (k-lag)/k   with h (k-lag)/k   exact lag   bare lag   with-h lag")
for k in (3.0, 5.0, 10.0, 20.0, 50.0):
    tau_w_ = k * C_TH / G_TH
    Tw_, Ea_, mu_, xw_ = min_Tw(10.0, 1e-13, tau_w_, 0.5, 0.1, N_act=100.0)
    Rlog_ = Ea_ / kBT_eV
    ratio_tau = C_TH / G_TH / (1e-13 / 100.0)
    a_, _b = hop_integrals(Tw_, k, Rlog_, 10.0)
    exact = ratio_tau * a_ / mu_
    Lam_ = Rlog_ * T0 / Tw_
    dh = ALPHA + 1.0 / np.expm1(xw_)
    lag_b = np.log(Lam_ * (1 - T0 / Tw_)) + np.euler_gamma
    lag_h = np.log((Lam_ - xw_ * dh) * (1 - T0 / Tw_)) + np.euler_gamma
    print(f"   {k:3.0f}   {exact:8.3f}       {(k - lag_b) / k:8.3f}        {(k - lag_h) / k:8.3f}        {k * (1 - exact):6.3f}    {lag_b:6.3f}    {lag_h:6.3f}")

print("\n   T4. R3 re-optimised with the cool-down tail in the precision constraint (same grids as R3, T_peak <= T_cap)")
print("   N_act   G_th    T_cap | no cool-down: theta   k     T_peak   E (fJ)  | with cool-down: theta   k     T_peak   E (fJ)  Var_cool/Var_on  | E_cool/E_nocool   E_cool/E_steady   theta formula at T_peak")


def opt_exact_cool(N, G, Tc):
    best = (np.inf,)
    for th in np.linspace(0.40, 0.97, 20):
        for k in np.geomspace(0.3, 40.0, 46):
            r = exact_square_pulse(th, k, N, G, cool=True)
            if r is None or r[3] > MU_MAX or r[2] > Tc:
                continue
            if r[0] < best[0]:
                best = (r[0], th, k, r[1], r[2], r[3])
    for th in np.arange(max(0.05, best[1] - 0.045), min(0.99, best[1] + 0.045) + 1e-9, 0.005):
        for k in best[2] * np.exp(np.linspace(-0.25, 0.25, 31)):
            r = exact_square_pulse(th, k, N, G, cool=True)
            if r is None or r[3] > MU_MAX or r[2] > Tc:
                continue
            if r[0] < best[0]:
                best = (r[0], th, k, r[1], r[2], r[3])
    return best


cool_rows = []
for (N, G, Tc, thN, TN, bN, b_nc) in exact_rows:
    b_c = opt_exact_cool(N, G, Tc)
    th_, k_, Ti_, Tpk_, mu_ = b_c[1], b_c[2], b_c[3], b_c[4], b_c[5]
    eps2_ = th_ * 0.04 / 4.0
    eta2_ = (1 - th_) * 0.04
    Rl_ = np.log(2 * TAU_RET / (eta2_ * mu_ ** 2 * (1e-13 / N)))
    a_, b_on = hop_integrals(Ti_, k_, Rl_, 10.0)
    _, b_all = hop_integrals(Ti_, k_, Rl_, 10.0, cool=True)
    vfrac = (b_all - b_on) / b_on
    cool_rows.append((N, G, Tc, b_nc, b_c, vfrac, bN))
    print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | {b_nc[1]:.3f}  {b_nc[2]:6.2f}  {b_nc[4]:7.1f}  {b_nc[0] * 1e15:7.3f}   | "
          f"{b_c[1]:.3f}  {b_c[2]:6.2f}  {b_c[4]:7.1f}  {b_c[0] * 1e15:7.3f}   {vfrac:6.3f}    | {b_c[0] / b_nc[0]:6.3f}   {b_c[0] / bN:6.3f}   "
          f"{(b_c[4] - 2 * T0) / (b_c[4] - T0):.3f}")
rc = [r_[4][0] / r_[3][0] for r_ in cool_rows]
rs = [r_[4][0] / r_[6] for r_ in cool_rows]
dth_c = [abs(r_[4][1] - (r_[4][4] - 2 * T0) / (r_[4][4] - T0)) for r_ in cool_rows]
print(f"   E_cool / E_nocool over the {len(rc)} cases: {min(rc):.3f} to {max(rc):.3f}; E_cool / E_steady: {min(rs):.3f} to {max(rs):.3f}; "
      f"|theta_exact - theta formula at T_peak| up to {max(dth_c):.3f} (grid 0.005)")
assert min(rc) >= 0.995, "cool-down variance can only raise the bill (grid noise aside)"

print("\n   T5. 10% band of the exact bill in theta with the cool-down tail, against the no-cool-down band of R4")
print("   N_act   G_th    T_cap | no cool-down: theta_opt   band            | with cool-down: theta_opt   band")


def exact_band_cool(N, G, Tc):
    def E_of(th):
        best = (np.inf, None)
        for k in np.geomspace(0.25, 40.0, 40):
            r = exact_square_pulse(th, k, N, G, n_iter=5, cool=True)
            if r is not None and r[3] <= MU_MAX and r[2] <= Tc and r[0] < best[0]:
                best = (r[0], k)
        if best[1] is None:
            return np.inf
        for k in best[1] * np.exp(np.linspace(-0.12, 0.12, 13)):
            r = exact_square_pulse(th, k, N, G, n_iter=5, cool=True)
            if r is not None and r[3] <= MU_MAX and r[2] <= Tc and r[0] < best[0]:
                best = (r[0], k)
        return best[0]
    ths = np.array(list(np.arange(0.15, 0.9501, 0.025)) + [0.96, 0.97, 0.98, 0.99, 0.995])
    Es = np.array([E_of(t) for t in ths])
    i0 = int(np.argmin(Es))
    ok = Es <= 1.10 * Es[i0]
    lo_i = i0
    while lo_i > 0 and ok[lo_i - 1]:
        lo_i -= 1
    hi_i = i0
    while hi_i < len(ths) - 1 and ok[hi_i + 1]:
        hi_i += 1

    def cross(i_in, i_out):
        if i_out < 0 or i_out >= len(ths) or not np.isfinite(Es[i_out]):
            return ths[i_in]
        f_in, f_out = Es[i_in] / Es[i0], Es[i_out] / Es[i0]
        return ths[i_in] + (ths[i_out] - ths[i_in]) * (1.10 - f_in) / (f_out - f_in)
    return ths[i0], cross(lo_i, lo_i - 1), cross(hi_i, hi_i + 1)


for key in ((100.0, 5e-8, 2500.0), (100.0, 1e-8, 2500.0), (1000.0, 5e-8, 2500.0), (1000.0, 1e-8, 2500.0), (1000.0, 2e-7, 2500.0),
            (100.0, 1e-8, 2000.0), (1000.0, 1e-8, 2000.0)):
    N, G, Tc = key
    o_nc = exact_band_store[key]
    o_c = exact_band_cool(N, G, Tc)
    print(f"   {N:5.0f}  {G:.0e}  {Tc:5.0f} | {o_nc[0]:.3f}          [{o_nc[1]:.3f}, {o_nc[2]:.3f}]      | {o_c[0]:.3f}            [{o_c[1]:.3f}, {o_c[2]:.3f}]")

print("\n   T6. what the steady formulas of Secs. IV and V omit: the cool-down tail after a cell held at T_w for the whole of tau_w = 3 tau_th")
for N, G, Tw_ in reg3:
    th = (Tw_ - 2 * T0) / (Tw_ - T0)
    eps2 = th * 0.04 / 4.0
    eta2 = (1.0 - th) * 0.04
    tau_eff_ = 1e-13 / N
    mu_ = coth_half(10.0 * T0 / Tw_) / eps2
    Rlog_ = np.log(2 * TAU_RET / (eta2 * mu_ ** 2 * tau_eff_))
    print(f"   N={N:5.0f}, G={G:.0e}: T_w={Tw_:7.1f} K, Var_cool/Var_on = {steady_hold_tail(Tw_, 3.0, Rlog_, 10.0):6.3f}")

print("\n   T7. the two 1 ns cells of the Table II sweep at G_th = 1e-8 W/K (k = tau_w / tau_th = 9.8), cell held at its own T_w")
for N_ in (100.0, 1000.0):
    out_ = min_Tw(10.0, 1e-13, 1e-9, eta, eps, N_act=N_)
    Tw_, Ea_, mu_, xw_ = out_
    tau_eff_ = 1e-13 / N_
    Rlog_ = np.log(2 * TAU_RET / (eta ** 2 * mu_ ** 2 * tau_eff_))
    k_ = 1e-9 / (C_TH / 1e-8)
    print(f"   N={N_:5.0f}: T_w={Tw_:7.1f} K, mu={mu_:6.1f}, k={k_:5.2f}, Var_cool/Var_on = {steady_hold_tail(Tw_, k_, Rlog_, 10.0):6.4f}")
