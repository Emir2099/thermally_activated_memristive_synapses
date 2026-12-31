"""Numerical and symbolic checks for the lemmas used in Appendix A (appendix_proofs.tex).
Run with:  python check_appendix_A.py        (about 10 seconds, exit code 0 if every assertion holds)

Each section says which statement of the appendix it backs and whether the appendix proves that
statement analytically (the check is then a guard against algebra slips) or only verifies it here.
Constants are the same as in check_framework.py.
"""
import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad
from scipy.special import exp1

kBT_eV = 0.025852
T0 = 300.0
ALPHA = 0.5
TAU_RET = 10 * 3.156e7
MU_MAX = 1e3
C_TH = 2.6e6 * np.pi * (5e-9) ** 2 * 5e-9
G_TH = 5e-8
EULER = 0.5772156649015329
rng = np.random.default_rng(20261220)


def h(x, a=ALPHA):
    return np.exp(a * x) * (-np.expm1(-x))


def coth_half(x):
    return 1.0 / np.tanh(x / 2.0)


def phi(x, a):
    return np.exp(a * x) + np.exp((a - 1.0) * x)


# =====================================================================================================
print("A1. Proposition 1: lemmas")
x_, al_ = sp.symbols("x alpha", positive=True)
Lang = lambda y: sp.coth(y) - 1 / y
g_sym = sp.diff(sp.log(x_ / (sp.exp(al_ * x_) * (1 - sp.exp(-x_)))), x_)          # d/dx ln f1
g_claim = sp.Rational(1, 2) - al_ - Lang(x_ / 2) / 2
diff_g = sp.simplify((g_sym - g_claim).rewrite(sp.exp))
pts = [(0.3, 0.2), (1.7, 0.5), (4.0, 0.9), (12.0, 0.35)]
num_g = max(abs(float((g_sym - g_claim).subs({x_: a, al_: b}))) for a, b in pts)
print(f"   d ln f1/dx = 1/2 - alpha - L(x/2)/2, L(y) = coth y - 1/y: symbolic difference {diff_g}, numeric residual {num_g:.1e}")
assert diff_g == 0 or num_g < 1e-12
y_ = sp.symbols("y", positive=True)
dL = sp.simplify(sp.diff(Lang(y_), y_) - (1 / y_ ** 2 - 1 / sp.sinh(y_) ** 2))
print(f"   L'(y) = 1/y^2 - 1/sinh^2 y: difference {dL}")
assert dL == 0
yy = np.geomspace(1e-4, 50, 20000)
assert np.all(1 / yy ** 2 - 1 / np.sinh(np.minimum(yy, 300)) ** 2 > 0)
print("   L'(y) > 0 on 20000 points (analytically: sinh y > y)")
cross = sp.simplify(((1 - sp.exp(-x_)) * sp.coth(x_ / 2) - (1 + sp.exp(-x_))).rewrite(sp.exp))
print(f"   (1 - e^-x) coth(x/2) = 1 + e^-x: difference {cross}")
assert cross == 0
dxc = sp.simplify((sp.diff(x_ * sp.coth(x_ / 2), x_) - (sp.sinh(x_) - x_) / (2 * sp.sinh(x_ / 2) ** 2)).rewrite(sp.exp))
print(f"   d/dx [x coth(x/2)] = (sinh x - x) / (2 sinh^2(x/2)) > 0: difference {dxc}")
assert dxc == 0

bad = 0
for a in np.linspace(0.01, 1.0, 100):
    xs = np.geomspace(1e-5, 200, 40000)
    gp = 1 / xs - 1 / np.expm1(xs) - a
    changes = int(np.sum(np.diff(np.sign(gp)) != 0))
    want = 1 if a < 0.5 - 1e-9 else 0
    if changes != want:
        bad += 1
assert bad == 0
print("   sign changes of d ln f1/dx on x in (1e-5, 200), alpha from 0.01 to 1 (100 values): one for alpha < 1/2, none for alpha >= 1/2")


def prop1_min(alpha, Reps2, eps, xmax, mumax):
    """Candidate-set minimum of max{f1, f2} on [x_c, x_max] (units k_B T0). Returns (value, argmin, feasible, x_c, x_star)."""
    R = Reps2 / eps ** 2
    m = mumax * eps ** 2
    if m <= 1.0:
        return np.inf, np.nan, False, np.inf, 0.0
    xP = 2.0 * np.arctanh(1.0 / m)
    target = R / mumax
    if h(200.0, alpha) < target:
        return np.inf, np.nan, False, np.inf, 0.0
    xR = brentq(lambda x: h(x, alpha) - target, 1e-14, 200.0, xtol=1e-14) if target > h(1e-14, alpha) else 0.0
    xc = max(xP, xR, 1e-300)
    if xc > xmax:
        return np.inf, np.nan, False, xc, 0.0
    # largest positive root of phi(x) = Reps2
    if alpha >= 0.5:
        xs = brentq(lambda x: phi(x, alpha) - Reps2, 1e-12, 400.0, xtol=1e-14) if Reps2 > 2.0 else 0.0
    else:
        xm = np.log((1 - alpha) / alpha)
        if Reps2 < phi(xm, alpha):
            xs = 0.0
        else:
            hi = max(xm + 1.0, np.log(Reps2) / alpha + 2.0)
            xs = brentq(lambda x: phi(x, alpha) - Reps2, xm, hi, xtol=1e-14)
    cand = [xc, xmax] + ([xs] if xc <= xs <= xmax else [])
    f = lambda x: max(R * x / h(x, alpha), x / np.tanh(x / 2) / eps ** 2)
    vals = [f(c) for c in cand]
    i = int(np.argmin(vals))
    return vals[i], cand[i], True, xc, xs


def brute(alpha, Reps2, eps, xmax, xc):
    R = Reps2 / eps ** 2
    lo = max(xc, 1e-9)
    xs = np.concatenate([np.linspace(lo, xmax, 40001), np.geomspace(lo, xmax, 40001)])
    f1 = R * xs / h(xs, alpha)
    f2 = xs / np.tanh(xs / 2) / eps ** 2
    return float(np.min(np.maximum(f1, f2)))


nfeas = nlow = ninterior = 0
worst_below = 0.0
worst_above = 0.0
worst_formula = 0.0
for _ in range(20000):
    alpha = rng.uniform(0.02, 1.0)
    eps = rng.uniform(0.03, 0.5)
    Reps2 = 10 ** rng.uniform(np.log10(1.05), 14)
    xmax = rng.uniform(2.0, 70.0)
    mumax = 10 ** rng.uniform(3, 18)
    val, xarg, ok, xc, xs = prop1_min(alpha, Reps2, eps, xmax, mumax)
    if not ok:
        continue
    nfeas += 1
    nlow += alpha < 0.5
    ninterior += (xc < xarg < xmax)
    bf = brute(alpha, Reps2, eps, xmax, xc)
    worst_below = max(worst_below, (val - bf) / bf)           # candidate value must not exceed brute force
    worst_above = max(worst_above, (bf - val) / val)          # brute force may sit slightly above (grid)
    if alpha >= 0.5:
        R = Reps2 / eps ** 2
        f1x = R * xmax / h(xmax, alpha)
        if xs >= xmax:
            form = f1x
        elif xs >= xc and xs > 0:
            form = xs / np.tanh(xs / 2) / eps ** 2
        else:
            form = xc / np.tanh(xc / 2) / eps ** 2
        worst_formula = max(worst_formula, abs(form - val) / val)
    if nfeas >= 2500:
        break
print(f"   candidate-set minimum {{x_c, x*, x_max}} against a dense scan, {nfeas} feasible random cases "
      f"({nlow} with alpha < 1/2, {ninterior} with an interior minimiser)")
print(f"   candidate value minus scan value: largest relative excess {worst_below:.1e} (must be <= 0 up to rounding); "
      f"scan minus candidate: {worst_above:.1e}")
print(f"   three-case closed form for alpha >= 1/2 against the candidate minimum: largest relative difference {worst_formula:.1e}")
assert worst_below < 1e-9 and worst_above < 2e-3 and worst_formula < 1e-9

bad = 0
for _ in range(3000):
    alpha = rng.uniform(0.5, 1.0)
    Reps2 = 10 ** rng.uniform(np.log10(2.0) + 1e-6, 14)
    eps = rng.uniform(0.03, 0.5)
    val, xarg, ok, xc, xs = prop1_min(alpha, Reps2, eps, 600.0, 1e300)
    lo = np.log(Reps2 - 1.0) / (alpha * eps ** 2)
    X = np.log(Reps2) / alpha
    up = X / np.tanh(X / 2) / eps ** 2
    if not (lo < val < up + 1e-12 * up):
        bad += 1
assert bad == 0
print("   sandwich corollary, 3000 random (alpha >= 1/2, R eps^2 > 2) with x_max = mu_max = infinity: no violation")

# =====================================================================================================
print("\nA2. Proposition 1b: lemmas")
T_, T0_, lm, tw_, te_, tr_, eta_ = sp.symbols("T T0 lnmu tauw taueff tauret eta", positive=True)
hh = sp.symbols("hh", positive=True)
Lam = sp.log(tw_ * hh / te_) - lm
S = (T_ / T0_) * Lam - (sp.log(2 * tr_ / (eta_ ** 2 * te_)) - 2 * lm)
dS = sp.simplify(sp.diff(S, lm) - (2 - T_ / T0_))
print(f"   dS/d ln(mu) = 2 - T_w/T0: difference {dS}")
assert dS == 0

# monotone in x0 at fixed (mu, T_w, tau_w): slack increases, precision floor decreases
N, tau_w, eta, eps_ = 100.0, 10e-9, 0.5, 0.1
te = 1e-13 / N
ok = True
for Tw in (700.0, 1100.0, 2000.0):
    for mu in (50.0, 150.0, 800.0):
        x0s = np.linspace(1.0, 25.0, 200)
        xw = x0s * T0 / Tw
        Lm = np.log(tau_w * h(xw) / (mu * te))
        slack = (Tw / T0) * Lm - np.log(2 * TAU_RET / (eta ** 2 * mu ** 2 * te))
        ok &= bool(np.all(np.diff(slack) > 0) and np.all(np.diff(coth_half(xw) / eps_ ** 2) < 0))
assert ok
print("   slack increases and the precision floor falls with x0 at fixed (mu, T_w, tau_w): 9 settings, 200 values of x0 each")

# redundancy of Lambda > 0
print(f"   Lambda > 0 is implied by retention when 2 tau_ret > eta^2 mu_max^2 tau_eff: "
      f"2 tau_ret = {2 * TAU_RET:.2e} s, eta^2 mu_max^2 tau_eff = {0.25 * MU_MAX ** 2 * 1e-13:.2e} s at N_act = 1")
assert 2 * TAU_RET > 0.25 * MU_MAX ** 2 * 1e-13 * 1e6


def min_Tw(x0, tau0, tau_w, eta, eps, tau_ret=TAU_RET, mu_max=MU_MAX, a=ALPHA, Tmax=8000.0, N_act=1.0):
    tau0 = tau0 / N_act
    Tw = np.arange(T0 + 1.0, Tmax, 1.0)[:, None]
    xw = x0 * T0 / Tw
    mu_lo = coth_half(xw) / eps ** 2
    u = np.linspace(0.0, 1.0, 300)[None, :]
    mu = mu_lo ** (1 - u) * mu_max ** u
    L = np.log(tau_w * h(xw, a) / (mu * tau0))
    slack = L * Tw / T0 - np.log(2 * tau_ret / (eta ** 2 * mu ** 2 * tau0))
    okm = (mu_lo <= mu_max) & (L > 0) & (slack >= 0)
    rows = np.where(okm.any(axis=1))[0]
    if rows.size == 0:
        return None
    i = rows[0]
    j = int(np.argmax(np.where(okm[i], slack[i], -np.inf)))
    Tw_i = float(Tw[i, 0])
    return Tw_i, float(L[i, j] * kBT_eV * Tw_i / T0), float(mu[i, j]), float(xw[i, 0])


# smallest feasible temperature over all mu (grid scan) is above 2 T0 and sits at the precision floor
rows_ok = True
for N in (100.0, 1000.0):
    for tw in (10e-9, 1e-9):
        for x0 in (2.32, 10.0, 20.0):
            Tw, Ea, mu, xw = min_Tw(x0, 1e-13, tw, 0.5, 0.1, N_act=N)
            floor = coth_half(xw) / 0.1 ** 2
            rows_ok &= (Tw > 2 * T0) and abs(mu / floor - 1) < 1e-9
print(f"   twelve table rows: smallest feasible T_w exceeds 2 T0 and mu sits at the precision floor: {rows_ok}")
assert rows_ok
# root of the corollary equation for the N = 100, x0 = 10, 10 ns row
N, x0, tw = 100.0, 10.0, 10e-9
te = 1e-13 / N


def floor_eq(Tw):
    xw = x0 * T0 / Tw
    c = coth_half(xw)
    lhs = (Tw / T0) * np.log(tw * h(xw) * 0.1 ** 2 / (te * c))
    rhs = np.log(2 * TAU_RET * 0.1 ** 4 / (0.25 * te * c ** 2))
    return lhs - rhs


Troot = brentq(floor_eq, 700.0, 1500.0, xtol=1e-9)
print(f"   corollary equation, N_act = 100, x0 = 10, 10 ns: continuous root T_w = {Troot:.2f} K (table: 1107 K on a 1 K grid)")
assert abs(Troot - 1107) < 1.0


# short-pulse cutoff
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


uu = sp.symbols("u", positive=True)
Rl_ = sp.symbols("R", positive=True)
umin = sp.solve(sp.diff(uu ** 2 * sp.exp(Rl_ / uu), uu), uu)
val_min = sp.simplify((uu ** 2 * sp.exp(Rl_ / uu)).subs(uu, Rl_ / 2) - sp.exp(2) * Rl_ ** 2 / 4)
print(f"   u^2 exp(R/u): stationary point {umin}, value there minus e^2 R^2/4: {val_min}")
assert umin == [Rl_ / 2] and val_min == 0
worst_cut = {}
for tau0_ in (1e-13, 1e-15, 1e-16):
    w = 0.0
    for x0 in (5.0, 10.0, 20.0):
        for e_ in (0.05, 0.1, 0.2):
            ex, _ = cutoff_exact(x0, e_, 0.5, tau0_)
            cl, _ = cutoff_closed(x0, e_, 0.5, tau0_)
            w = max(w, abs(cl / ex - 1.0))
    worst_cut[tau0_] = w
print("   closed-form cutoff against scan, x0 in {5, 10, 20}, eps in {0.05, 0.1, 0.2}: largest error "
      + ", ".join(f"{100 * v:.1f}% at tau_eff = {k:.0e}" for k, v in worst_cut.items()))
assert max(worst_cut.values()) < 0.03
# the function is decreasing in T_w below the minimiser, so a ceiling moves the minimum to the ceiling
Rtest = 46.0
us = np.linspace(2.0, Rtest / 2, 400)
assert np.all(np.diff(us ** 2 * np.exp(Rtest / us)) < 0)
print("   u^2 exp(R/u) decreases on u < R/2, so a temperature ceiling puts the minimum at the ceiling")

# =====================================================================================================
print("\nA3. Proposition 2: noise lemma, Regimes I and II")
d = 8
lam1, lam2 = 2.0, 1.0
w = np.zeros(d)
w[0] = 1.0
Pperp = np.eye(d) - np.outer(w, w)
Hmin = 2 * (lam1 - lam2) * Pperp
agree = True
for _ in range(2000):
    M = rng.normal(size=(d, d)) * rng.uniform(0.1, 3.0, size=d)
    Sig = M @ M.T
    Sig *= d * 0.02 / np.trace(Sig)                       # per-weight variance sigma_w^2 = 0.02
    sw2 = np.trace(Sig) / d
    share = np.trace(Pperp @ Sig) / np.trace(Sig)
    lhs = np.trace(Hmin @ Sig) >= sw2 * np.trace(Hmin) - 1e-15
    agree &= (lhs == (share >= (d - 1) / d - 1e-15)) or abs(share - (d - 1) / d) < 1e-9
print(f"   H_min = 2 (lam1 - lam2) P_perp: Tr(H_min Sigma) >= sigma_w^2 Tr(H_min) holds exactly when the perpendicular share >= (d-1)/d: {agree}")
assert agree


def psi_log(th, A):
    q = A * th / (1 - th)
    return np.log(q - 1) / th


def xstar(q, a):
    return 0.0 if q <= 2 else brentq(lambda x: phi(x, a) - q, 1e-12, np.log(q) / a + 1.0, xtol=1e-14)


def Ehat(th, A, a):
    q = A * th / (1 - th)
    xs = xstar(q, a)
    return (2.0 if xs == 0 else xs / np.tanh(xs / 2)) / th


print("   Regime I, alpha = 1/2. A, theta*, Psi(A), ln A + ln ln A + 1, exact floor, and (floor - Psi/alpha)/floor")
for A in (30.0, 1e2, 1e4, 1e6, 1e12, 1e16):
    a = 0.5
    f_ex = lambda th: (A * th / (1 - th)) / ((1 - th) * (A * th / (1 - th) - 1)) - np.log(A * th / (1 - th) - 1)
    t_ex = brentq(f_ex, 0.5 + 1e-9, 1 - 1e-13, xtol=1e-15)
    t_md = brentq(lambda th: 1 / (1 - th) - np.log(A * th / (1 - th)), 0.5 + 1e-9, 1 - 1e-13, xtol=1e-15)
    Psi = psi_log(t_ex, A)
    # interior branch is the minimum over theta in [1/2, 1)
    chk = minimize_scalar(lambda t: psi_log(t, A), bounds=(0.5, 1 - 1e-13), method="bounded", options={"xatol": 1e-13})
    assert abs(chk.fun - Psi) < 1e-8 * Psi
    W = lambda x: A * x / h(x, a) + x / np.tanh(x / 2)
    rw = minimize_scalar(W, bounds=(1.0, 300.0), method="bounded", options={"xatol": 1e-11})
    # lower envelope over ALL theta (including theta < 1/2 and the TUR term 2/theta)
    ths = np.concatenate([np.logspace(np.log10(0.5 / (A + 0.5)), -0.3, 6000), 1 - np.logspace(-0.3, -12, 6000)])
    env = []
    for t in ths:
        q = A * t / (1 - t)
        v = 2.0 / t
        if q > 2:
            v = max(v, np.log(q - 1) / (a * t))
        env.append(v)
    env_min = min(env)
    gap = (rw.fun - Psi / a) / rw.fun
    print(f"     A = {A:7.0e}: theta* = {t_ex:.9f} (large-q form {t_md:.9f}), Psi = {Psi:9.5f}, approx {np.log(A) + np.log(np.log(A)) + 1:8.4f}, "
          f"exact floor {rw.fun:10.5f} vs Psi/alpha {Psi / a:10.5f}, gap {gap:.1e}, envelope min {env_min:10.5f}")
    assert abs(env_min - Psi / a) < 2e-4 * Psi / a          # theta < 1/2 and the TUR term never beat the interior branch for A >= 30
    assert 0 <= gap < (5e-3 if A < 1e5 else 1e-6)
# spurious infimum when theta is allowed to range over the whole domain q > 2
A = 1e6
q = 2.0 + 1e-6
th = q / (A + q)
print(f"   without restricting theta: (1/theta) ln(q - 1) at q = 2 + 1e-6 is {psi_log(th, A):.2e} for A = 1e6, so the infimum over q > 2 is 0")
assert psi_log(th, A) < 1.0


def prop1_floor_units(theta, A, a, xmax):
    """Exact Prop 1 floor with mu_max = infinity, in units k_B T0 cK / sigma^2, at split theta."""
    val, _, ok, _, _ = prop1_min(a, A * theta / (1 - theta), np.sqrt(theta), xmax, 1e300)
    return val


print("   Regime II: theta* = C/(A+C), E* = x_max (A + C)/h(x_max); scalar minimisation over theta of the exact capped floor")
for A, xmax, a in ((1e12, 10.0, 0.5), (1.6e16, 10.0, 0.5), (1.6e16, 20.0, 0.5), (1e8, 8.0, 0.75), (1e10, 5.0, 1.0)):
    C = phi(xmax, a)
    th_f = C / (A + C)
    E_f = xmax * (A + C) / h(xmax, a)
    lg = np.linspace(np.log(th_f) - 6, np.log(th_f) + 6, 1201)
    vals = np.array([prop1_floor_units(min(np.exp(t), 1 - 1e-12), A, a, xmax) for t in lg])
    i = int(np.argmin(vals))
    r = minimize_scalar(lambda t: prop1_floor_units(min(np.exp(t), 1 - 1e-12), A, a, xmax),
                        bounds=(lg[max(i - 1, 0)], lg[min(i + 1, len(lg) - 1)]), method="bounded", options={"xatol": 1e-12})
    W = lambda x: A * x / h(x, a) + x / np.tanh(x / 2)
    xs = np.geomspace(1e-3, 400, 200000)
    Wp = np.gradient(W(xs), xs)
    nsc = int(np.sum(np.diff(np.sign(Wp)) != 0))
    xW = xs[int(np.argmin(W(xs)))]
    print(f"     A = {A:.1e}, x_max = {xmax:4.1f}, alpha = {a}: formula theta* = {th_f:.3e}, E* = {E_f:.6e}; "
          f"scan theta = {np.exp(r.x):.3e}, E = {r.fun:.6e}, rel. diff {abs(r.fun / E_f - 1):.1e}; W' changes sign {nsc} time(s), argmin W = {xW:.2f}, x_max <= argmin: {xmax <= xW}")
    assert abs(r.fun / E_f - 1) < 1e-6 and nsc == 1 and xmax <= xW

# -----------------------------------------------------------------------------------------------------
print("   A3b. Guards for the analytic proofs of Proposition C4(b) and of the unimodality of W (Proposition C5)")
th_s, A_s, y_s = sp.symbols("theta A y", positive=True)
q_s = A_s * th_s / (1 - th_s)
Eex = sp.log(q_s - 1) - q_s / ((q_s - 1) * (1 - th_s))
th0_s = (A_s + 2) / (2 * (A_s + 1))
fact = -2 * A_s * (A_s + 1) * th_s / ((1 - th_s) ** 2 * (A_s * th_s + th_s - 1) ** 2) * (th_s - th0_s)
assert sp.simplify(sp.diff(Eex, th_s) - fact) == 0
assert sp.simplify(q_s.subs(th_s, th0_s) - (A_s + 2)) == 0
assert sp.simplify(Eex.subs(th_s, th0_s) - (sp.log(A_s + 1) - 2 - 4 / A_s)) == 0
E_half = sp.simplify(Eex.subs(th_s, sp.Rational(1, 2)))
assert sp.simplify(E_half - (sp.log(A_s - 1) - 2 * A_s / (A_s - 1))) == 0
assert sp.simplify(sp.diff(sp.log(A_s + 1) - 2 - 4 / A_s, A_s) - (A_s + 2) ** 2 / (A_s ** 2 * (A_s + 1))) == 0
assert sp.simplify(sp.diff(E_half, A_s) - (A_s + 1) / (A_s - 1) ** 2) == 0
print(f"     E_ex' = -2A(A+1) theta (theta - theta0)/[(1-theta)^2 (A theta + theta - 1)^2] verified; q(theta0) = A + 2; "
      f"E_ex(theta0) = ln(A+1) - 2 - 4/A = {np.log(31.0) - 2 - 4 / 30.0:.4f} and E_ex(1/2) = ln(A-1) - 2A/(A-1) = {np.log(29.0) - 60 / 29.0:.4f} at A = 30, both increasing in A")
al_grid = (0.5, 0.75, 1.0)
for al in al_grid:
    for A in (30.0, 50.0, 1e2, 1e3, 1e4, 1e6, 1e9, 1e12, 1e16):
        # work in q = A theta/(1-theta), so that 1 - theta = A/(A + q) is exact: E_ex = ln(q-1) - q (A+q)/[(q-1) A]
        Eq = lambda qv: np.log(qv - 1.0) - qv * (A + qv) / ((qv - 1.0) * A)
        qg = 1.0 + np.logspace(-12, 40, 20000)
        sgn = np.sign(Eq(qg))
        nroots = int(np.sum(sgn[1:] != sgn[:-1]))
        assert nroots == 2, (al, A, nroots)
        i1 = int(np.argmax(sgn > 0))
        q1 = brentq(Eq, qg[i1 - 1], qg[i1], xtol=1e-300, rtol=1e-15)           # lower root: local maximum of psi
        i2 = i1 + int(np.argmax(sgn[i1:] < 0))
        q2 = brentq(Eq, qg[i2 - 1], qg[i2], xtol=1e-300, rtol=1e-15)           # upper root: the minimiser theta*
        assert Eq(A) > 0 and Eq(A + 2) > 0 and q1 < A < A + 2 < q2            # theta1 < 1/2 < theta0 < theta*
        ths = q2 / (A + q2)
        psi = np.log(q2 - 1.0) * (A + q2) / q2
        thc = (1 + np.exp(2 * al)) / (A + 1 + np.exp(2 * al))
        assert thc < 0.5 and abs(np.log(A * thc / (1 - thc) - 1) - 2 * al) < 1e-9
        two_over = 2.0 / thc
        assert psi / al < two_over and 1.25 * np.log(4 * A) < 1 + 2 * A / (1 + np.e ** 2) <= al * two_over
        # brute force lower envelope over theta in (0, 1)
        ths_all = np.concatenate([np.logspace(np.log10(0.5 / (A + 0.5)), -0.3, 5000), 1 - np.logspace(-0.3, -12, 5000)])
        qq = A * ths_all / (1 - ths_all)
        env = np.where(qq > 2, np.maximum(2.0 / ths_all, np.log(np.maximum(qq - 1, 1e-300)) / (al * ths_all)), 2.0 / ths_all)
        assert abs(env.min() - psi / al) < 3e-4 * psi / al, (al, A, env.min(), psi / al)
print("     alpha in {1/2, 3/4, 1}, A in {30, 50, 100, 1e3, 1e4, 1e6, 1e9, 1e12, 1e16}: E_ex has exactly two roots, theta1 < 1/2 < theta0 < theta*, "
      "theta_cross < 1/2, Psi/alpha < 2/theta_cross, (5/4) ln(4A) < 1 + 2A/(1+e^2) <= alpha*2/theta_cross, and the brute-force envelope minimum equals Psi/alpha")
assert np.all(1.25 * np.log(4 * np.linspace(30, 1e5, 200000)) < 1 + 2 * np.linspace(30, 1e5, 200000) / (1 + np.e ** 2))
uu = sp.symbols("u")
Ng = sp.simplify(sp.diff(uu / (1 + sp.exp(uu)), uu) * (1 + sp.exp(uu)) ** 2 - (1 + (1 - uu) * sp.exp(uu)))
assert Ng == 0 and 1 + (1 - 1) * np.e > 0 and 1 + (1 - 2) * np.e ** 2 < 0
assert 2 / (1 + np.e ** 2) < 1 / (1 + np.e)

N_s = sp.sinh(2 * y_s) - 2 * y_s
D_s = y_s * sp.cosh(y_s) - sp.sinh(y_s)
Q_s = y_s / 2 * sp.sinh(2 * y_s) - sp.cosh(2 * y_s) + 1 + y_s ** 2
assert sp.simplify(sp.diff(N_s / D_s, y_s) - 2 * sp.sinh(y_s) * Q_s / D_s ** 2) == 0
serQ = sp.Poly(sp.series(Q_s, y_s, 0, 22).removeO(), y_s)
for n in range(0, 10):
    coef = serQ.coeff_monomial(y_s ** (2 * n)) if n > 0 else Q_s.subs(y_s, 0)
    claim = 0 if n < 3 else sp.Rational(2 ** (2 * n), sp.factorial(2 * n)) * (sp.Rational(n, 2) - 1)
    assert coef == claim, (n, coef, claim)
M_s = y_s * sp.sinh(3 * y_s) - 3 * y_s * sp.sinh(y_s) + 4 * y_s ** 2 * sp.cosh(y_s) - sp.cosh(3 * y_s) + sp.cosh(y_s)
numer = (sp.sinh(y_s) + y_s * sp.cosh(y_s)) * N_s - y_s * sp.sinh(y_s) * (2 * sp.cosh(2 * y_s) - 2)
assert sp.simplify(sp.expand((numer + M_s / 2).rewrite(sp.exp))) == 0
serM = sp.Poly(sp.series(M_s, y_s, 0, 22).removeO(), y_s)
for n in range(0, 10):
    coef = serM.coeff_monomial(y_s ** (2 * n)) if n > 0 else M_s.subs(y_s, 0)
    claim = 0 if n < 2 else sp.Rational((2 * n - 3) * 3 ** (2 * n - 1) + 16 * n ** 2 - 14 * n + 1, sp.factorial(2 * n))
    assert coef == claim, (n, coef, claim)
assert sp.limit(N_s / D_s, y_s, 0) == 4
print("     r0' = 2 sinh(y) Q/D^2 with Q = (y/2) sinh 2y - cosh 2y + 1 + y^2, y^2n coefficient 2^2n (n/2 - 1)/(2n)! (zero for n <= 2, positive for n >= 3, n up to 9 expanded); "
      "numerator of u' equals -M/2 with y^2n coefficient [(2n-3) 3^(2n-1) + 16 n^2 - 14 n + 1]/(2n)! (zero for n <= 1, positive for n >= 2, n up to 9 expanded); r0(0+) = 4")
import mpmath as mp
mp.mp.dps = 40


def r_c(yv, a):
    c = 2 * a - 1
    uv = yv * mp.sinh(yv) / (mp.sinh(2 * yv) - 2 * yv)
    inv0 = (yv * mp.cosh(yv) - mp.sinh(yv)) / (mp.sinh(2 * yv) - 2 * yv)
    return 1 / (mp.e ** (-c * yv) * (c * uv + inv0))


yy = np.unique(np.concatenate([np.logspace(-3, 0, 200), np.linspace(1, 60, 600)]))
for a_ in (0.5, 0.55, 0.6, 0.75, 0.9, 1.0):
    vv = [r_c(mp.mpf(v), mp.mpf(a_)) for v in yy]
    assert all(vv[i + 1] > vv[i] for i in range(len(vv) - 1)), a_
    assert (abs(float(vv[0]) - 4) < 1e-3) if a_ == 0.5 else float(vv[0]) < 0.02
print("     dW/dy = K (r_c - A) with K > 0, and r_c strictly increasing on 799 points for alpha in {0.5, 0.55, 0.6, 0.75, 0.9, 1}, from 4 (alpha = 1/2) or from 0+ (alpha > 1/2)")
for _ in range(8):
    a0, A0, y0 = rng.uniform(0.5, 1.0), 10 ** rng.uniform(0, 8), rng.uniform(0.05, 12)
    c0 = 2 * a0 - 1
    Wy = lambda yv: A0 * mp.e ** (-c0 * yv) * yv / mp.sinh(yv) + 2 * yv / mp.tanh(yv)
    Wx_ = lambda xv: A0 * xv / (mp.e ** (a0 * xv) * (1 - mp.e ** (-xv))) + xv / mp.tanh(xv / 2)
    assert abs(Wx_(2 * mp.mpf(y0)) - Wy(mp.mpf(y0))) < 1e-25 * abs(Wy(mp.mpf(y0)))
    K0 = mp.e ** (-c0 * y0) * y0 / mp.sinh(y0) * (c0 + mp.cosh(y0) / mp.sinh(y0) - 1 / mp.mpf(y0))
    assert abs(mp.diff(Wy, y0) - K0 * (r_c(mp.mpf(y0), mp.mpf(a0)) - A0)) < 1e-12 * max(1, abs(mp.diff(Wy, y0)))
# attainment in Proposition C3: W(0+) = A + 2
xs_t = np.geomspace(5e-2, 300, 20000)
for A, a, below in ((1.0, 0.5, False), (3.0, 0.5, False), (4.0, 0.5, False), (4.2, 0.5, True), (30.0, 0.5, True), (1.0, 0.55, True), (0.1, 0.75, True), (1.0, 1.0, True)):
    Wv = A * xs_t / h(xs_t, a) + xs_t / np.tanh(xs_t / 2)
    assert bool(np.any(Wv < A + 2 - 1e-12)) == below, (A, a)
print("     Proposition C3 attainment: W(0+) = A + 2; W > A + 2 for all x >= 0.05 at alpha = 1/2 with A = 1, 3, 4 (infimum approached as x -> 0+, not attained); "
      "W dips below A + 2 for alpha = 1/2 with A = 4.2 and 30, and for alpha > 1/2 with A = 0.1 and 1 (minimum attained)")

# Proposition A2(b) with alpha < 1/2 and mu_max = infinity: the infimum can sit at x -> 0+
al, eps2 = 0.3, 0.01
xs_t = np.geomspace(1e-9, 60, 400000)
for Reps2, expected in ((1.5, 2.0 / eps2), (2.0, 2.0 / eps2)):
    R_ = Reps2 / eps2
    F = np.maximum(R_ * xs_t / h(xs_t, al), xs_t / np.tanh(xs_t / 2) / eps2)
    print(f"     alpha = 0.3, mu_max = infinity, R eps^2 = {Reps2}: smallest F on a grid from x = 1e-9 is {F.min():.6f} at x = {xs_t[np.argmin(F)]:.1e}; "
          f"F(x) > {expected:.0f} for x >= 1e-7: {bool(np.all(F[xs_t > 1e-7] > expected))}")
    assert abs(F.min() - expected) < 1e-4 * expected and np.argmin(F) < 100 and np.all(F[xs_t > 1e-7] > expected)


# =====================================================================================================
print("\nA4. Proposition 2, Regime III")
s_, th_ = sp.symbols("s theta", positive=True)
lnt = -(1 - 2 * s_) * sp.log(th_) - s_ * sp.log(1 - th_)
d1 = sp.simplify(sp.diff(lnt, th_) - (-(1 - 2 * s_) + (1 - s_) * th_) / (th_ * (1 - th_)))
d2 = sp.simplify(sp.diff(lnt, th_, 2) - ((1 - 2 * s_) / th_ ** 2 + s_ / (1 - th_) ** 2))
root = sp.solve(sp.diff(lnt, th_), th_)
print(f"   d/dtheta ln tau_req and d2/dtheta2 identities: {d1}, {d2}; root {root}")
assert d1 == 0 and d2 == 0 and sp.simplify(root[0] - (1 - 2 * s_) / (1 - s_)) == 0
# power law in theta: tau_req ~ mu (1/(eta^2 mu^2))^s with mu ~ 1/theta, eta^2 ~ 1 - theta
mu_s, et_s = sp.symbols("mu0 eta0", positive=True)
expr = (mu_s / th_) * (1 / ((1 - th_) * et_s * (mu_s / th_) ** 2)) ** s_
chk = sp.simplify(sp.log(expr) - (-(1 - 2 * s_) * sp.log(th_) - s_ * sp.log(1 - th_)))
assert sp.simplify(sp.diff(chk, th_)) == 0
print("   tau_req ~ theta^-(1-2s) (1-theta)^-s confirmed (derivative of the log difference vanishes)")

SIG2, CK = 0.04, 4.0


def tau_req(theta, T, N, x0=10.0):
    eps2 = theta * SIG2 / CK
    eta2 = (1.0 - theta) * SIG2
    xw = x0 * T0 / T
    mu = coth_half(xw) / eps2
    Rlog = np.log(2 * TAU_RET / (eta2 * mu ** 2 * 1e-13 / N))
    return (mu * (1e-13 / N) / h(xw)) * np.exp((T0 / T) * Rlog)


def theta_min(T, x0=10.0):
    return coth_half(x0 * T0 / T) * CK / (SIG2 * MU_MAX)


def theta_star(T):
    return (T - 2 * T0) / (T - T0)


D_TEMPS = np.unique(np.concatenate([2 * T0 + np.logspace(0, 1.7, 14), np.linspace(650, 2500, 75)]))     # 601 K up to 2500 K
# (D) and (D'): tau_req decreases in T for every admissible theta, and beta_theta = -(T - T0) d ln tau_req/dT exceeds 4/3
worstD, minbeta, argmin_beta = -np.inf, np.inf, None
for N in (1.0, 100.0, 1000.0):
    for T in D_TEMPS:
        for th in np.linspace(theta_min(2 * T0), 0.999, 80):          # contains every admissible theta, since theta_min increases with T
            dlt = 1e-3 * T
            dd = (np.log(tau_req(th, T + dlt, N)) - np.log(tau_req(th, T - dlt, N))) / (2 * dlt)
            worstD = max(worstD, dd * T)
            b_th = -(T - T0) * dd
            if b_th < minbeta:
                minbeta, argmin_beta = b_th, (N, T, th)
print(f"   (D) d ln tau_req / d ln T over N_act in (1, 100, 1000), T in [601, 2500] K, theta in [theta_min(2 T0) = 0.1014, 0.999]: largest value {worstD:.3f} (must be < 0)")
print(f"   (D') beta_theta = -(T - T0) d ln tau_req/dT over the same grid: smallest value {minbeta:.3f} at N_act = {argmin_beta[0]:.0f}, T = {argmin_beta[1]:.0f} K, theta = {argmin_beta[2]:.3f} (must exceed 4/3)")
assert worstD < 0 and minbeta > 4.0 / 3.0

# beta range at theta*(T) and the envelope identity
bmin, bmax, env_err = np.inf, -np.inf, 0.0
for N in (1.0, 100.0, 1000.0):
    for T in np.linspace(650, 2500, 38):
        th = theta_star(T)
        dl = 1e-4 * T
        m = lambda TT: tau_req(theta_star(TT), TT, N)
        dm = (np.log(m(T + dl)) - np.log(m(T - dl))) / (2 * dl)          # total derivative of ln m(T)
        dp = (np.log(tau_req(th, T + dl, N)) - np.log(tau_req(th, T - dl, N))) / (2 * dl)   # partial derivative at fixed theta
        env_err = max(env_err, abs(dm - dp) * T)
        beta = -(T - T0) * dm
        bmin, bmax = min(bmin, beta), max(bmax, beta)
print(f"   beta = -(T_w - T0) d ln tau_req/dT_w along theta*(T): from {bmin:.2f} to {bmax:.2f} for T in [650, 2500] K "
      f"(Sec. V states 3.2 to 10.6). Envelope identity d m/dT = partial tau_req/partial T at theta*: largest discrepancy {env_err:.1e} in d ln m/d ln T")
assert 3.0 < bmin < 3.4 and 10.0 < bmax < 11.0 and env_err < 1e-4

# beta crosses 4/3 only far above the ceilings used
for N in (1.0, 100.0, 1000.0):
    f = lambda T: -(T - T0) * (np.log(tau_req(theta_star(T + 1), T + 1, N)) - np.log(tau_req(theta_star(T - 1), T - 1, N))) / 2.0 - 4.0 / 3.0
    Tx = brentq(f, 2500.0, 6000.0)
    print(f"   N_act = {N:5.0f}: beta = 4/3 at T_w = {Tx:.0f} K")
    assert Tx > 3500

# pointwise-in-T minimisation of the bill and the joint optimum
print("   thermal bill B(theta, T) = (C_th + G tau_w)(T - T0), tau_w = max(tau_req, 3 C_th/G). For each T the minimiser over theta, then the joint minimum")


def bill(theta, T, N, G):
    return (C_TH + G * np.maximum(tau_req(theta, T, N), 3 * C_TH / G)) * (T - T0)


for N, G, Tc in ((100.0, 5e-8, 2000.0), (100.0, 1e-8, 2500.0), (1000.0, 5e-8, 2500.0), (1000.0, 1e-8, 1500.0)):
    Ts = np.arange(2 * T0 + 5.0, Tc + 0.5, 1.0)
    best = []
    pointwise_ok = True
    for T in Ts:
        tf = 3 * C_TH / G
        thS = max(theta_star(T), theta_min(T) * 1.0000001)
        # minimise tau_req over theta numerically to check the closed-form minimiser
        r = minimize_scalar(lambda t: np.log(tau_req(t, T, N)), bounds=(theta_min(T) * 1.0000001, 0.99999), method="bounded", options={"xatol": 1e-12})
        pointwise_ok &= abs(r.x - thS) < 2e-5 or theta_star(T) < theta_min(T)
        best.append(bill(thS, T, N, G))
    best = np.array(best)
    i = int(np.argmin(best))
    T_opt = Ts[i]
    # compare with a brute-force 2D scan around the optimum
    TT = np.arange(max(2 * T0 + 5.0, T_opt - 30), min(Tc, T_opt + 30) + 0.5, 0.5)
    thg = np.linspace(max(theta_min(T_opt), 0.02), 0.9995, 4000)
    B = bill(thg[None, :], TT[:, None], N, G)
    j = np.unravel_index(np.argmin(B), B.shape)
    th_bf, T_bf = thg[j[1]], TT[j[0]]
    kind = "ceiling" if T_opt >= Tc - 0.5 else "floor"
    B_form = float(bill(theta_star(T_opt), T_opt, N, G))
    B_scan = float(np.min(B))
    print(f"     N_act = {N:5.0f}, G = {G:.0e}, cap {Tc:4.0f} K: T_opt = {T_opt:6.0f} K ({kind}), theta*(T_opt) = {theta_star(T_opt):.4f}, bill {B_form * 1e15:.4f} fJ; "
          f"2D scan (0.5 K, 4000 theta values) gives T = {T_bf:6.1f} K, theta = {th_bf:.4f}, bill {B_scan * 1e15:.4f} fJ; "
          f"minimiser over theta equals the formula at every T: {pointwise_ok}")
    assert pointwise_ok and B_form <= B_scan * (1 + 1e-3) and abs(T_bf - T_opt) <= 1.0

# band identity: edges from tau_req(theta, T_10) = 3 C_th/G equal edges from the bill
print("   10% band identity (floor-binding case N_act = 100, G = 1e-8 W/K, ceiling 2500 K)")
N, G = 100.0, 1e-8
tf = 3 * C_TH / G
T_star = brentq(lambda T: tau_req(theta_star(T), T, N) - tf, 700.0, 2500.0, xtol=1e-10)
T10 = T0 + 1.1 * (T_star - T0)
lo_id = brentq(lambda t: tau_req(t, T10, N) - tf, theta_min(T10) * 1.001, theta_star(T10), xtol=1e-12)
hi_id = brentq(lambda t: tau_req(t, T10, N) - tf, theta_star(T10), 0.99999999, xtol=1e-12)


def T_theta(t):
    return brentq(lambda T: tau_req(t, T, N) - tf, 700.0, 6000.0, xtol=1e-9)


ratio = lambda t: (T_theta(t) - T0) / (T_star - T0) - 1.1
lo_bill = brentq(ratio, theta_min(T10) * 1.001, theta_star(T_star), xtol=1e-12)
hi_bill = brentq(ratio, theta_star(T_star), 0.99999999, xtol=1e-12)
print(f"     T* = {T_star:.3f} K, theta* = {theta_star(T_star):.4f}, T_10 = {T10:.1f} K. Edges from the identity: {lo_id:.6f}, {hi_id:.6f}. From the bill: {lo_bill:.6f}, {hi_bill:.6f}")
assert abs(lo_id - lo_bill) < 1e-6 and abs(hi_id - hi_bill) < 1e-6

# =====================================================================================================
# ionic work share of the bill at the 36 optima of Sec. V (the Regime III theorem is for the thermal bill)
print("   share of the ionic term mu x_w k_B T_w in the total bill, 36 cases of Sec. V (N_act 1, 100, 1000; G_th 1e-8, 5e-8, 2e-7; ceilings 1000 to 2500 K)")
KB = 1.380649e-23
worst_share, worst_case = 0.0, None
for N in (1.0, 100.0, 1000.0):
    for G in (1e-8, 5e-8, 2e-7):
        for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
            Ts = np.arange(2 * T0 + 5.0, Tc + 0.5, 1.0)
            ths = np.maximum((Ts - 2 * T0) / (Ts - T0), theta_min(Ts) * 1.0000001)
            Bt = (C_TH + G * np.maximum(tau_req(ths, Ts, N), 3 * C_TH / G)) * (Ts - T0)
            i = int(np.argmin(Bt))
            T_o, th_o = Ts[i], ths[i]
            xw_o = 10.0 * T0 / T_o
            ion = coth_half(xw_o) / (th_o * SIG2 / CK) * xw_o * KB * T_o
            share = ion / Bt[i]
            if share > worst_share:
                worst_share, worst_case = share, (N, G, Tc, T_o, Bt[i] * 1e15, ion * 1e18)
print(f"      largest ionic share {100 * worst_share:.2f}% (N_act = {worst_case[0]:.0f}, G = {worst_case[1]:.0e}, ceiling {worst_case[2]:.0f} K, "
      f"T_w = {worst_case[3]:.0f} K, thermal bill {worst_case[4]:.2f} fJ, ionic work {worst_case[5]:.1f} aJ)")
assert worst_share < 0.01

print("\nA5. Lag identity and cool-down variance")
worst = 0.0
for a in (0.05, 0.5, 1.0, 5.0, 20.0, 100.0, 1000.0):
    q_, _ = quad(lambda s: -np.expm1(-a * np.exp(-s)), 0, np.inf, limit=500, epsabs=0, epsrel=1e-13)
    worst = max(worst, abs(q_ / (np.log(a) + EULER + exp1(a)) - 1))
print(f"   int_0^inf (1 - exp(-a e^-s)) ds = ln a + gamma + E1(a) for a from 0.05 to 1000: largest relative difference {worst:.1e}")
assert worst < 1e-11

print("   lag at T_inf = T_w, N_act = 100, x0 = 10, eps = 0.1, eta = 0.5, G_th = 5e-8 W/K (section R1 inputs)")
print("      k    Lambda    r      a     exact lag  fixed-h exact  ln a+g+E1   bare ln a+g   with h(first order)   mu_tr/mu exact")
rows = {}
for k in (3.0, 5.0, 10.0, 20.0, 50.0):
    tau_w_ = k * C_TH / G_TH
    Tw, Ea, mu, xw = min_Tw(10.0, 1e-13, tau_w_, 0.5, 0.1, N_act=100.0)
    Lam_ = Ea / kBT_eV * T0 / Tw                              # E_a / (k_B T_w)
    r_ = 1 - T0 / Tw
    a_ = Lam_ * r_
    s = np.linspace(0, k, 20001)
    Tt = T0 + (Tw - T0) * (1 - np.exp(-s))
    rate_fixed = np.exp(-Lam_ * (1.0 / (1 - r_ * np.exp(-s)) - 1.0))
    rate_h = rate_fixed * h(10.0 * T0 / Tt) / h(xw)
    from numpy import trapezoid
    f_fixed = trapezoid(rate_fixed, s) / k
    f_exact = trapezoid(rate_h, s) / k
    lag_exact = k * (1 - f_exact)
    lag_fixed = k * (1 - f_fixed)
    lag_full = np.log(a_) + EULER + exp1(a_)
    lag_bare = np.log(a_) + EULER
    hp = ALPHA + 1.0 / np.expm1(xw)
    lag_h = np.log((Lam_ - xw * hp) * r_) + EULER
    Phi = lambda ss: Lam_ * (1.0 / (1 - r_ * np.exp(-ss)) - 1.0)
    lag_inf, _ = quad(lambda ss: -np.expm1(-Phi(ss)), 0, np.inf, limit=800, epsabs=0, epsrel=1e-12)
    rows[k] = (lag_exact, lag_fixed, lag_full, lag_bare, lag_h, f_exact, lag_inf)
    print(f"     {k:4.0f}  {Lam_:7.3f}  {r_:5.3f}  {a_:6.2f}   {lag_exact:7.3f}    {lag_fixed:7.3f}      {lag_full:7.3f}    {lag_bare:7.3f}        {lag_h:7.3f}          {f_exact:6.3f}")
# the text quotes exact lags 2.029, 2.296, 2.426, 2.507, 2.595 and bare 2.269, 2.358, 2.458, 2.541, 2.633
for k, want in zip((3.0, 5.0, 10.0, 20.0, 50.0), (2.029, 2.296, 2.426, 2.507, 2.595)):
    assert abs(rows[k][0] - want) < 2e-3, (k, rows[k][0], want)
for k, want in zip((3.0, 5.0, 10.0, 20.0, 50.0), (2.269, 2.358, 2.458, 2.541, 2.633)):
    assert abs(rows[k][3] - want) < 2e-3, (k, rows[k][3], want)
print("   The fixed-h column is the exact exponent with h held at its plateau value. Exact minus fixed-h is the effect of h(x(s)) alone,")
print("   and fixed-h minus the closed form is the effect of the terms of order (r e^-s)^2 and of cutting the integral at k.")
print("   split of the second difference: higher-order terms (integral to infinity with the exact exponent minus the closed form), and the cut at k")
for k in (3.0, 5.0, 10.0, 20.0, 50.0):
    le, lf, lfull, lb, lh, _, linf = rows[k]
    print(f"      k = {k:4.0f}: h effect {le - lf:+.3f}, higher-order terms {linf - lfull:+.3f}, cut at k {lf - linf:+.3f}, total (exact - closed form) {le - lfull:+.3f}")
    assert abs((le - lf) + (linf - lfull) + (lf - linf) - (le - lfull)) < 1e-12

# cool-down integral: excess form converges, the u = 14 cut and the excess form agree
print("   cool-down integral with the retention baseline subtracted (converges) against the integral cut at u = 14 and at u = 30")
for Tpk, Rl in ((1829.1, 45.0), (2608.2, 40.0), (4244.5, 38.0), (1400.0, 50.0), (2000.0, 30.0)):
    base = np.exp(-Rl)
    ex, _ = quad(lambda u: 2.0 * (np.exp(-Rl * T0 / (T0 + (Tpk - T0) * np.exp(-u))) - base), 0, np.inf, limit=800, epsabs=0, epsrel=1e-13)
    c14, _ = quad(lambda u: 2.0 * np.exp(-Rl * T0 / (T0 + (Tpk - T0) * np.exp(-u))), 0, 14, limit=800, epsabs=0, epsrel=1e-13)
    c30, _ = quad(lambda u: 2.0 * np.exp(-Rl * T0 / (T0 + (Tpk - T0) * np.exp(-u))), 0, 30, limit=800, epsabs=0, epsrel=1e-13)
    tp = Tpk / T0
    # tail bound of the excess integral beyond u_c = 14 when R (tp - 1) e^-u_c <= 1
    uc = 14.0
    bnd = 2 * (np.e - 1) * Rl * (tp - 1) * base * np.exp(-uc) if Rl * (tp - 1) * np.exp(-uc) <= 1 else np.inf
    tail_ex, _ = quad(lambda u: 2.0 * (np.exp(-Rl * T0 / (T0 + (Tpk - T0) * np.exp(-u))) - base), uc, np.inf, limit=800, epsabs=0, epsrel=1e-10)
    print(f"      T_pk = {Tpk:6.1f}, R_log = {Rl:4.0f}: excess {ex:.6e}, cut-14 {c14:.6e} (relative difference {abs(c14 / ex - 1):.1e}), "
          f"cut-30 {c30:.6e} ({abs(c30 / ex - 1):.1e}); excess tail beyond 14: {tail_ex:.1e} <= bound {bnd:.1e}")
    assert tail_ex <= bnd * (1 + 1e-9) and abs(c14 / ex - 1) <= 28 * base / ex * (1 + 1e-6) + 1e-12


def steady_hold_tail(Tw, k, Rlog, x0):
    xw = x0 * T0 / Tw
    var_on = k * np.exp(-Rlog * T0 / Tw) * (np.exp(ALPHA * xw) + np.exp(-(1 - ALPHA) * xw))
    cv, _ = quad(lambda u: 2.0 * np.exp(-Rlog * T0 / (T0 + (Tw - T0) * np.exp(-u))), 0, 14, limit=800, epsabs=0, epsrel=1e-13)
    return cv / var_on


print("   steady-held tail fractions (section T2 right column of check_framework.py): "
      "k = 1, 3, 10, 50 expected 0.183, 0.044, 0.010, 0.001")
for k, want in ((1.0, 0.183), (3.0, 0.044), (10.0, 0.010), (50.0, 0.001)):
    Tw, Ea, mu, xw = min_Tw(10.0, 1e-13, k * C_TH / G_TH, 0.5, 0.1, N_act=100.0)
    fr = steady_hold_tail(Tw, k, Ea / kBT_eV, 10.0)
    print(f"      k = {k:4.0f}: {fr:.4f}")
    assert abs(fr - want) < 6e-4

print("\nALL APPENDIX CHECKS PASSED")
