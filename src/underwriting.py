"""Underwriting a hypothetical 200-unit Dallas apartment building.

Vectorized engine: every input path can be an (n_sims x years) array, so the same
code runs the deterministic scenarios, the Monte Carlo and the dashboard simulator.

Conventions (illustrative, stated so they can be challenged)
  * Year-1 rent = in-place rent; rent growth g_t applies at each anniversary.
  * Opex is set in year 1 as opex_ratio x EGI(year 1, base occupancy) and then grows at
    the expense growth rate in dollars - it does not fall when occupancy or rent falls.
  * Replacement reserve (capex) is deducted below NOI.
  * Fixed-rate, fully amortizing loan, monthly payments; loan = LTV x price.
  * Sale at end of year H on forward (year H+1) NOI / exit cap, less selling costs.
  * Break-even occupancy = (opex + debt service) / gross potential rent, year 1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from .config import MC, PROCESSED, UW

UNLEV_DISCOUNT = 0.075  # illustrative unlevered discount rate for the property DCF


@dataclass
class Deal:
    units: int = UW["units"]
    rent: float = UW["rent"]
    occupancy: float = UW["occupancy"]
    opex_ratio: float = UW["opex_ratio"]
    price: float = UW["price"]
    hold_years: int = UW["hold_years"]
    ltv: float = UW["ltv"]
    loan_rate: float = UW["loan_rate"]
    amort_years: int = UW["amort_years"]
    capex_per_unit: float = UW["capex_per_unit"]
    closing_cost_pct: float = UW["closing_cost_pct"]
    selling_cost_pct: float = UW["selling_cost_pct"]
    expense_growth: float = UW["expense_growth"]
    exit_cap: float | None = None          # None -> going-in cap + exit_cap_spread
    exit_cap_spread: float = UW["exit_cap_spread"]
    hurdle: float = UW["hurdle"]
    min_dscr: float = UW["min_dscr"]
    min_chance: float = UW["min_chance"]
    size_loan_to_dscr: bool = False        # if True, loan = min(LTV loan, DSCR-constrained loan)
    walk_away: bool = True                 # non-recourse: equity proceeds at sale floored at 0
    opex_y1: float | None = None           # optional fixed year-1 opex in $ (overrides opex_ratio)

    def opex_year1(self) -> float:
        if self.opex_y1 is not None:
            return self.opex_y1
        return self.opex_ratio * self.units * 12 * self.rent * self.occupancy

    def going_in_noi(self) -> float:
        return self.units * self.rent * 12 * self.occupancy - self.opex_year1()

    def going_in_cap(self) -> float:
        return self.going_in_noi() / self.price


def loan_constant(rate: float, years: int) -> float:
    r = rate / 12
    return 12 * r / (1 - (1 + r) ** (-12 * years))


def loan_balance(principal, rate, years, months_paid):
    r = rate / 12
    pmt = principal * r / (1 - (1 + r) ** (-12 * years))
    return principal * (1 + r) ** months_paid - pmt * ((1 + r) ** months_paid - 1) / r


def irr(cfs: np.ndarray, lo=-0.99, hi=1.5, iters=80) -> np.ndarray:
    """Vectorized IRR by bisection. cfs: (n, T+1). Returns nan if no sign change."""
    cfs = np.atleast_2d(cfs)
    t = np.arange(cfs.shape[1])

    def npv(r):
        return (cfs / (1 + r[:, None]) ** t).sum(axis=1)

    a, b = np.full(len(cfs), lo), np.full(len(cfs), hi)
    fa = npv(a)
    ok = np.sign(fa) != np.sign(npv(b))
    for _ in range(iters):
        m = (a + b) / 2
        fm = npv(m)
        left = np.sign(fm) == np.sign(fa)
        a, fa = np.where(left, m, a), np.where(left, fm, fa)
        b = np.where(left, b, m)
    out = (a + b) / 2
    out[~ok] = np.where(cfs[~ok].sum(axis=1) < 0, lo, np.nan)
    return out


def run(deal: Deal, g=None, occ=None, exp_g=None, exit_cap=None) -> dict:
    """Return cash flows and metrics. g, occ, exp_g: (n, H+1) arrays or None (base)."""
    H = deal.hold_years
    n = 1
    for a in (g, occ, exp_g):
        if a is not None and np.ndim(a) == 2:
            n = max(n, np.shape(a)[0])
    if exit_cap is not None:
        n = max(n, np.size(exit_cap))
    g = np.broadcast_to(np.zeros(H + 1) if g is None else np.atleast_2d(g), (n, H + 1))
    occ = np.broadcast_to(np.full(H + 1, deal.occupancy) if occ is None else np.atleast_2d(occ), (n, H + 1))
    exp_g = np.broadcast_to(np.full(H + 1, deal.expense_growth) if exp_g is None else np.atleast_2d(exp_g), (n, H + 1))

    years = H + 1  # year H+1 needed for forward NOI at exit
    rent = np.empty((n, years))
    rent[:, 0] = deal.rent
    for t in range(1, years):
        rent[:, t] = rent[:, t - 1] * (1 + g[:, t - 1])
    gpr = deal.units * 12 * rent
    egi = gpr * occ
    opex = np.empty((n, years))
    opex[:, 0] = deal.opex_year1()
    for t in range(1, years):
        opex[:, t] = opex[:, t - 1] * (1 + exp_g[:, t])
    noi = egi - opex
    capex = deal.units * deal.capex_per_unit * (1.03 ** np.arange(years))

    going_in_cap = deal.going_in_noi() / deal.price
    if exit_cap is None:
        exit_cap = np.full(n, deal.exit_cap if deal.exit_cap is not None else going_in_cap + deal.exit_cap_spread)
    exit_cap = np.broadcast_to(np.asarray(exit_cap, dtype=float), (n,))

    k = loan_constant(deal.loan_rate, deal.amort_years)
    loan = deal.ltv * deal.price
    if deal.size_loan_to_dscr:
        loan = min(loan, deal.going_in_noi() / (deal.min_dscr * k))
    ds = loan * k
    bal = loan_balance(loan, deal.loan_rate, deal.amort_years, 12 * H)
    closing = deal.closing_cost_pct * deal.price
    equity = deal.price + closing - loan

    sale = noi[:, H] / exit_cap
    net_sale = sale * (1 - deal.selling_cost_pct)
    lev = np.zeros((n, H + 1))
    lev[:, 0] = -equity
    lev[:, 1:] = noi[:, :H] - capex[:H] - ds
    exit_equity = net_sale - bal
    if deal.walk_away:
        exit_equity = np.maximum(exit_equity, 0.0)
    lev[:, H] += exit_equity
    unlev = np.zeros((n, H + 1))
    unlev[:, 0] = -(deal.price + closing)
    unlev[:, 1:] = noi[:, :H] - capex[:H]
    unlev[:, H] += net_sale

    disc = (1 + deal.hurdle) ** -np.arange(H + 1)
    disc_u = (1 + UNLEV_DISCOUNT) ** -np.arange(H + 1)
    dscr = noi[:, :H] / ds
    out = dict(
        noi_y1=noi[:, 0], going_in_cap=np.full(n, going_in_cap), exit_cap=exit_cap,
        irr_levered=irr(lev), irr_unlevered=irr(unlev),
        npv_levered=lev @ disc, npv_unlevered=unlev @ disc_u,
        dcf_value=(unlev[:, 1:] @ disc_u[1:]),   # PV of property cash flows incl. sale
        equity_multiple=lev[:, 1:].sum(axis=1) / equity,
        dscr_y1=dscr[:, 0], dscr_min=dscr.min(axis=1),
        cash_on_cash_y1=lev[:, 1] / equity,
        breakeven_occ=(opex[:, 0] + ds) / gpr[:, 0],
        breakeven_occ_incl_capex=(opex[:, 0] + ds + capex[0]) / gpr[:, 0],
        sale_price=sale, loan=np.full(n, loan), equity=np.full(n, equity), debt_service=np.full(n, ds),
        loan_balance_exit=np.full(n, bal), debt_yield=noi[:, 0] / loan,
    )
    out["_flows"] = dict(rent=rent, gpr=gpr, egi=egi, opex=opex, noi=noi, capex=capex, lev=lev, unlev=unlev, occ=occ)
    return out


def cashflow_table(deal: Deal, res: dict) -> pd.DataFrame:
    f = res["_flows"]
    H = deal.hold_years
    rows = {
        "Avg monthly rent": f["rent"][0],
        "Occupancy": f["occ"][0],
        "Gross potential rent": f["gpr"][0],
        "Vacancy & credit loss": f["egi"][0] - f["gpr"][0],
        "Effective gross income": f["egi"][0],
        "Operating expenses": -f["opex"][0],
        "Net operating income": f["noi"][0],
        "Replacement reserve": -f["capex"],
        "Debt service": np.r_[np.full(H, -res["debt_service"][0]), np.nan],
        "Levered cash flow": np.r_[f["lev"][0, 1:], np.nan],
        "Unlevered cash flow": np.r_[f["unlev"][0, 1:], np.nan],
        "DSCR": np.r_[f["noi"][0, :H] / res["debt_service"][0], np.nan],
    }
    t = pd.DataFrame(rows, index=[f"Y{i}" for i in range(1, H + 2)]).T
    t.insert(0, "Y0", [np.nan] * 9 + [f["lev"][0, 0], f["unlev"][0, 0], np.nan])
    return t


# --------------------------------------------------------------------------- rent-growth uncertainty
def rent_process(market: str = "DAL", mk: pd.DataFrame | None = None) -> dict:
    """AR(1) for annual (non-overlapping, Nov-to-Nov) log rent growth on the 24-market panel
    with market fixed effects; long-run mean for `market` = its FE / (1 - rho)."""
    mk = pd.read_parquet(PROCESSED / "monthly.parquet") if mk is None else mk
    z = mk[mk.date.dt.month == 11].dropna(subset=["zori_mf"]).sort_values(["key", "date"])
    z["g"] = z.groupby("key").zori_mf.transform(lambda s: np.log(s).diff())
    z["g_lag"] = z.groupby("key").g.shift(1)
    d = z.dropna(subset=["g", "g_lag"])
    dm = d[["g", "g_lag"]] - d.groupby("key")[["g", "g_lag"]].transform("mean")
    rho_fe = float((dm.g * dm.g_lag).sum() / (dm.g_lag ** 2).sum())
    resid = dm.g - rho_fe * dm.g_lag
    # Nickell (1981) bias of the within estimator with T annual obs per market: ~ -(1+rho)/(T-1)
    T = d.groupby("key").size().mean()
    rho = float(rho_fe + (1 + rho_fe) / (T - 1))
    sigma = float(resid.std(ddof=2))
    mean_mkt = float(d[d.key == market].g.mean())
    lr_all = float(d.g.mean())
    # long-run anchor: the market's own 2016-2026 average (one boom year, three down years)
    mu = mean_mkt
    return dict(rho=rho, rho_fe=rho_fe, sigma=sigma, mu=mu, mean_market=mean_mkt, mean_panel=lr_all,
                n_obs=len(d), years=f"{d.date.min():%Y}-{d.date.max():%Y}")


def forecast_inputs(market="DAL", model="ensemble", fc=None, bt=None) -> dict:
    fc = pd.read_parquet(PROCESSED / "forecast_latest.parquet") if fc is None else fc
    bt = pd.read_parquet(PROCESSED / "backtest.parquet") if bt is None else bt
    f = fc[(fc.key == market) & (fc.model == model) & (fc.horizon == 12)].iloc[0]
    e = bt[(bt.model == model) & (bt.horizon == 12)].dropna(subset=["error"])
    recent = np.sort(e.origin.unique())[-60:]
    errs = e[e.origin.isin(recent)].error.values
    return dict(point_log=float(f.pred), errors=errs, lo=float(f.lo_conf), hi=float(f.hi_conf),
                anchor=str(pd.Timestamp(f.anchor).date()), model=model)


def simulate(deal: Deal, n=10_000, seed=7, market="DAL", model="ensemble",
             occ_beta=MC["occ_beta"], occ_sd=MC["occ_sd"], cap_sd=MC["cap_sd"], cap_rent_corr=MC["cap_rent_corr"],
             exp_sd=MC["exp_sd"],
             g1_shift=0.0, proc=None, fin=None) -> dict:
    """Monte Carlo: year-1 growth = forecast + bootstrapped real-time forecast errors;
    later years follow the AR(1); occupancy and exit cap co-move with rent shocks."""
    rng = np.random.default_rng(seed)
    proc = proc or rent_process(market)
    fin = fin or forecast_inputs(market, model)
    H = deal.hold_years
    g = np.empty((n, H + 1))
    g[:, 0] = (fin["point_log"] + rng.choice(fin["errors"], n)) / 100 + g1_shift
    shocks = rng.standard_normal((n, H + 1))
    for t in range(1, H + 1):
        g[:, t] = proc["mu"] + proc["rho"] * (g[:, t - 1] - proc["mu"]) + proc["sigma"] * shocks[:, t]
    g_simple = np.expm1(g)
    dev = g - proc["mu"]
    occ = np.clip(deal.occupancy + occ_beta * dev + occ_sd * rng.standard_normal((n, H + 1)), 0.80, 0.975)
    exp_g = deal.expense_growth + exp_sd * rng.standard_normal((n, H + 1))
    gi = deal.going_in_cap()
    base_exit = deal.exit_cap if deal.exit_cap is not None else gi + deal.exit_cap_spread
    z = cap_rent_corr * (dev[:, H - 1] / proc["sigma"]) + np.sqrt(1 - cap_rent_corr ** 2) * rng.standard_normal(n)
    exit_cap = np.clip(base_exit + cap_sd * z, 0.035, 0.10)
    res = run(deal, g=g_simple, occ=occ, exp_g=exp_g, exit_cap=exit_cap)
    res["_draws"] = dict(g1=g_simple[:, 0], g_avg=g_simple[:, :H].mean(axis=1), occ_avg=occ[:, :H].mean(axis=1),
                         exit_cap=exit_cap)
    res["_proc"], res["_fin"] = proc, fin
    return res


def value_distribution(deal: Deal, proc: dict, fin: dict, n=10_000, hurdle: float | None = None,
                       exit_cap: float | None = None, lo=10e6, hi=70e6, step=2e6, seed=7) -> np.ndarray:
    """Value of the property in each simulated future: the highest price at which the buyer
    still earns `hurdle` a year on equity. The same n paths are re-priced on a price grid
    (same seed, exit cap held fixed) and the crossing is interpolated linearly; a $2M grid
    is within about $15k of a $1M grid."""
    hurdle = deal.hurdle if hurdle is None else hurdle
    if exit_cap is None:
        exit_cap = deal.exit_cap if deal.exit_cap is not None else deal.going_in_cap() + deal.exit_cap_spread
    prices = np.arange(lo, hi + 1, step)
    irr = np.array([np.nan_to_num(simulate(replace(deal, price=p, exit_cap=exit_cap), n=n, seed=seed,
                                           proc=proc, fin=fin)["irr_levered"], nan=-1.0) for p in prices])
    k = (irr >= hurdle).sum(axis=0) - 1            # IRR falls as price rises: last grid price that clears
    cols = np.arange(irr.shape[1])
    kk = np.clip(k, 0, len(prices) - 2)
    a, b = irr[kk, cols], irr[kk + 1, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(a > b, (a - hurdle) / (a - b), 0.0)
    val = prices[kk] + np.clip(frac, 0, 1) * step
    return np.where(k < 0, prices[0], np.where(k >= len(prices) - 1, prices[-1], val))


def base_paths(deal: Deal, proc: dict, fin: dict, g1_log: float | None = None):
    H = deal.hold_years
    g = np.empty(H + 1)
    g[0] = (fin["point_log"] if g1_log is None else g1_log) / 100
    for t in range(1, H + 1):
        g[t] = proc["mu"] + proc["rho"] * (g[t - 1] - proc["mu"])
    return np.expm1(g)


def scenarios(deal: Deal, proc: dict, fin: dict) -> tuple[pd.DataFrame, dict]:
    H = deal.hold_years
    gi = deal.going_in_cap()
    base_g = base_paths(deal, proc, fin)
    p10 = np.quantile(fin["point_log"] + fin["errors"], 0.10)
    p90 = np.quantile(fin["point_log"] + fin["errors"], 0.90)
    specs = {
        "Upside": dict(g=base_paths(deal, proc, fin, p90), occ=0.95, opex=0.38, exit=gi),
        "Base": dict(g=base_g, occ=deal.occupancy, opex=deal.opex_ratio, exit=gi + deal.exit_cap_spread),
        "Downside": dict(g=np.r_[np.expm1(p10 / 100), 0.0, base_paths(deal, proc, fin, 0.0)[2:]],
                         occ=0.91, opex=0.43, exit=gi + 0.0075),
        "Severe (supply glut + higher rates)": dict(
            g=np.r_[-0.04, -0.02, 0.0, base_paths(deal, proc, fin, 0.0)[3:]], occ=0.88, opex=0.45, exit=gi + 0.0125),
    }
    rows, flows = [], {}
    for name, s in specs.items():
        # occupancy & opex ratio describe the operating scenario; price/debt unchanged
        d = replace(deal, opex_ratio=s["opex"])
        d_occ = np.full(H + 1, s["occ"])
        # opex dollars are anchored to the *base* deal so a weaker scenario does not cut costs
        res = run(replace(d, occupancy=deal.occupancy), g=s["g"], occ=d_occ, exit_cap=np.array([s["exit"]]))
        flows[name] = cashflow_table(d, res)
        rows.append(dict(scenario=name, rent_growth_y1=s["g"][0], rent_growth_avg=float(np.mean(s["g"][:H])),
                         occupancy=s["occ"], opex_ratio=s["opex"],
                         **{k: float(v[0]) for k, v in res.items() if not k.startswith("_")}))
    return pd.DataFrame(rows), flows


def max_price(deal: Deal, target_fn, lo=15e6, hi=60e6, tol=1e4) -> float:
    """Largest price with target_fn(deal_at_price) >= 0 (assumes monotone decreasing)."""
    if target_fn(replace(deal, price=lo)) < 0:
        return np.nan
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if target_fn(replace(deal, price=mid)) >= 0:
            lo = mid
        else:
            hi = mid
    return lo


def price_solutions(deal: Deal, proc, fin, n_mc=10_000) -> pd.DataFrame:
    g = base_paths(deal, proc, fin)
    H = deal.hold_years
    # exit cap held at the *original* going-in cap + spread: a lower price must not
    # mechanically raise the assumed exit cap
    exit_cap = deal.going_in_cap() + deal.exit_cap_spread

    def base_irr(d, hurdle):
        return run(d, g=g, exit_cap=np.array([exit_cap]))["irr_levered"][0] - hurdle

    def mc_q(d, q, hurdle):
        r = simulate(replace(d, exit_cap=exit_cap), n=n_mc, proc=proc, fin=fin)
        return np.quantile(np.nan_to_num(r["irr_levered"], nan=-1.0), q) - hurdle

    rows = []
    for hurdle in (0.08, 0.10, 0.12):
        d = replace(deal, hurdle=hurdle)
        rows.append(dict(hurdle=hurdle, rule="Base case IRR = hurdle (60% LTV)",
                         max_price=max_price(d, lambda x: base_irr(x, hurdle))))
        rows.append(dict(hurdle=hurdle, rule="Base case, loan sized to DSCR >= 1.25",
                         max_price=max_price(replace(d, size_loan_to_dscr=True), lambda x: base_irr(x, hurdle))))
        rows.append(dict(hurdle=hurdle, rule="Monte Carlo median IRR = hurdle",
                         max_price=max_price(d, lambda x: mc_q(x, 0.5, hurdle), tol=5e4)))
        rows.append(dict(hurdle=hurdle, rule=f"Monte Carlo: {deal.min_chance:.0%} chance of beating hurdle",
                         max_price=max_price(d, lambda x: mc_q(x, 1 - deal.min_chance, hurdle), tol=5e4)))
    out = pd.DataFrame(rows)
    out["price_per_unit"] = out.max_price / deal.units
    out["implied_cap"] = deal.going_in_noi() / out.max_price
    return out


def chances(deal: Deal, proc, fin, price: float, n=10_000, **settings) -> dict:
    """Chance of reaching the hurdle and of losing money at one price, with the resale yield held fixed."""
    exit_cap = deal.going_in_cap() + deal.exit_cap_spread
    irr_ = np.nan_to_num(simulate(replace(deal, price=price, exit_cap=exit_cap), n=n, proc=proc, fin=fin,
                                  **settings)["irr_levered"], nan=-1.0)
    return dict(price=price, chance_of_hurdle=np.mean(irr_ >= deal.hurdle), chance_of_loss=np.mean(irr_ < 0),
                median_irr=np.median(irr_))


def price_chances(deal: Deal, proc, fin, offer: float) -> pd.DataFrame:
    """The same simulated futures at a range of prices, and at the asking price and the offer."""
    prices = sorted({*np.arange(26e6, 40.1e6, 0.5e6), deal.price, offer})
    return pd.DataFrame([chances(deal, proc, fin, p) for p in prices])


def recent_bias(market="DAL", model="ensemble", since="2022-07", bt=None) -> float:
    """Average forecast minus outcome (points) for one market since `since`."""
    bt = pd.read_parquet(PROCESSED / "backtest.parquet") if bt is None else bt
    e = bt[(bt.model == model) & (bt.horizon == 12) & (bt.key == market) & (bt.origin >= since)].error
    return float(-e.mean())


def simulation_checks(deal: Deal, proc, fin, offer: float, bias: float) -> pd.DataFrame:
    """How the chances change when an assumption of the simulation changes.

    The long-run growth rate is an average of ten years, so it is moved by one standard error.
    """
    n_years = 10
    se = proc["sigma"] / np.sqrt(n_years)
    centered = {**fin, "errors": fin["errors"] - np.mean(fin["errors"]) - bias}
    cases = [
        ("Base case", proc, fin, {}),
        ("Long-run rent growth one standard error lower", {**proc, "mu": proc["mu"] - se}, fin, {}),
        ("Long-run rent growth one standard error higher", {**proc, "mu": proc["mu"] + se}, fin, {}),
        ("Forecast as far off as for Dallas since mid-2022", proc, centered, {}),
        ("Occupancy does not react to rents", proc, fin, dict(occ_beta=0.0)),
        ("Occupancy reacts twice as much", proc, fin, dict(occ_beta=0.7)),
        ("Resale yield varies twice as much", proc, fin, dict(cap_sd=0.01)),
        ("Resale yield unrelated to rents", proc, fin, dict(cap_rent_corr=0.0)),
        ("Expense growth varies twice as much", proc, fin, dict(exp_sd=0.02)),
    ]
    rows = []
    for name, p, f, settings in cases:
        ask, bid = (chances(deal, p, f, x, **settings) for x in (deal.price, offer))
        rows.append(dict(case=name, long_run_growth=p["mu"], chance_at_asking=ask["chance_of_hurdle"],
                         loss_at_asking=ask["chance_of_loss"], chance_at_offer=bid["chance_of_hurdle"],
                         loss_at_offer=bid["chance_of_loss"]))
    return pd.DataFrame(rows)


def sensitivity(deal: Deal, proc, fin) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = base_paths(deal, proc, fin)
    gi = deal.going_in_cap()
    ex = gi + deal.exit_cap_spread
    base = run(deal, g=g, exit_cap=np.array([ex]))["irr_levered"][0]
    tests = [
        ("Purchase price ±5%", dict(price=deal.price * 0.95), dict(price=deal.price * 1.05)),
        ("In-place rent ±5%", dict(rent=deal.rent * 1.05, opex_y1=deal.opex_year1()),
         dict(rent=deal.rent * 0.95, opex_y1=deal.opex_year1())),
        ("Occupancy ±3pp", dict(occupancy=deal.occupancy + 0.03, opex_y1=deal.opex_year1()),
         dict(occupancy=deal.occupancy - 0.03, opex_y1=deal.opex_year1())),
        ("Opex ratio ±3pp", dict(opex_ratio=deal.opex_ratio - 0.03), dict(opex_ratio=deal.opex_ratio + 0.03)),
        ("Exit cap ∓50bp", "exit-", "exit+"),
        ("Rent growth ±1pp/yr", "g+", "g-"),
        ("Loan rate ∓75bp", dict(loan_rate=deal.loan_rate - 0.0075), dict(loan_rate=deal.loan_rate + 0.0075)),
        ("Expense growth ∓1pp", dict(expense_growth=deal.expense_growth - 0.01), dict(expense_growth=deal.expense_growth + 0.01)),
    ]
    rows = []
    for name, up, dn in tests:
        vals = []
        for spec in (up, dn):
            d, gg, e = deal, g, ex
            if spec == "exit-":
                e = ex - 0.005
            elif spec == "exit+":
                e = ex + 0.005
            elif spec == "g+":
                gg = g + 0.01
            elif spec == "g-":
                gg = g - 0.01
            else:
                d = replace(deal, **spec)
            vals.append(run(d, g=gg, exit_cap=np.array([e]))["irr_levered"][0])
        rows.append(dict(driver=name, irr_favorable=vals[0], irr_adverse=vals[1], base=base))
    tor = pd.DataFrame(rows)
    tor["range"] = tor.irr_favorable - tor.irr_adverse
    # occupancy x exit-cap grid
    grid = []
    for o in np.arange(0.86, 0.975, 0.01):
        for c in np.arange(gi - 0.005, gi + 0.0176, 0.0025):
            r = run(deal, g=g, occ=np.full(deal.hold_years + 1, o), exit_cap=np.array([c]))
            grid.append(dict(occupancy=round(o, 3), exit_cap=round(c, 4), irr_levered=r["irr_levered"][0],
                             dscr_y1=r["dscr_y1"][0]))
    return tor.sort_values("range"), pd.DataFrame(grid)


def build():
    deal = Deal()
    proc = rent_process("DAL")
    fin = forecast_inputs("DAL", "ensemble")
    print("  rent process:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in proc.items()})
    print("  DAL 12m forecast (log %):", round(fin["point_log"], 2), "80% conf:", round(fin["lo"], 2), round(fin["hi"], 2))
    base = run(deal, g=base_paths(deal, proc, fin))
    cf = cashflow_table(deal, base)
    sc, flows = scenarios(deal, proc, fin)
    mc = simulate(deal, n=10_000, proc=proc, fin=fin)
    keys = ["irr_levered", "irr_unlevered", "npv_levered", "equity_multiple", "dscr_min", "exit_cap"]
    qs = [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95]
    mcs = pd.DataFrame([dict(metric=k, mean=np.nanmean(mc[k]), **{f"p{int(q * 100)}": np.nanquantile(mc[k], q) for q in qs})
                        for k in keys])
    mcs = pd.concat([mcs, pd.DataFrame([dict(metric="prob_irr_ge_hurdle", mean=np.mean(mc["irr_levered"] >= deal.hurdle)),
                                        dict(metric="prob_irr_lt_0", mean=np.mean(mc["irr_levered"] < 0)),
                                        dict(metric="prob_dscr_lt_1", mean=np.mean(mc["dscr_min"] < 1.0)),
                                        dict(metric="prob_npv_ge_0", mean=np.mean(mc["npv_levered"] >= 0))])])
    draws = pd.DataFrame({"irr_levered": mc["irr_levered"], "irr_unlevered": mc["irr_unlevered"],
                          "equity_multiple": mc["equity_multiple"], "dscr_min": mc["dscr_min"],
                          "npv_levered": mc["npv_levered"], **mc["_draws"]}).sample(3000, random_state=1)
    prices = price_solutions(deal, proc, fin)
    offer = prices.loc[(prices.hurdle == deal.hurdle) & prices.rule.str.startswith("Monte Carlo:"), "max_price"].iloc[0]
    offer = float(np.floor(offer / 1e5) * 1e5)  # rounded down to $0.1M
    by_price = price_chances(deal, proc, fin, offer)
    checks = simulation_checks(deal, proc, fin, offer, recent_bias())
    tor, grid = sensitivity(deal, proc, fin)
    assumptions = pd.DataFrame([dict(item=k, value=v) for k, v in asdict(deal).items()] +
                               [dict(item=f"mc_{k}", value=v) for k, v in MC.items()] +
                               [dict(item="offer_price", value=offer), dict(item="unlevered_discount", value=UNLEV_DISCOUNT),
                                dict(item="rent_ar1_rho", value=proc["rho"]), dict(item="rent_ar1_sigma", value=proc["sigma"]),
                                dict(item="rent_long_run_mu", value=proc["mu"]),
                                dict(item="y1_forecast_log_pct", value=fin["point_log"]),
                                dict(item="y1_forecast_model", value=fin["model"]),
                                dict(item="forecast_anchor_month", value=fin["anchor"])])
    assumptions["value"] = assumptions.value.astype(str)
    base_metrics = pd.DataFrame([{k: float(v[0]) for k, v in base.items() if not k.startswith("_")}])
    cf_long = cf.reset_index(names="line").melt(id_vars="line", var_name="year", value_name="value")
    sc_flows = pd.concat([t.reset_index(names="line").melt(id_vars="line", var_name="year").assign(scenario=n)
                          for n, t in flows.items()])
    out = {"uw_assumptions": assumptions, "uw_base_metrics": base_metrics, "uw_cashflows": cf_long,
           "uw_scenarios": sc, "uw_scenario_flows": sc_flows, "uw_mc_summary": mcs, "uw_mc_draws": draws,
           "uw_max_price": prices, "uw_price_chances": by_price, "uw_simulation_checks": checks,
           "uw_tornado": tor, "uw_grid": grid}
    for k, v in out.items():
        v.to_parquet(PROCESSED / f"{k}.parquet", index=False)
    print(base_metrics.T.round(4).to_string())
    print(sc[["scenario", "irr_levered", "equity_multiple", "dscr_y1", "npv_levered"]].round(3).to_string())
    print(mcs.round(3).to_string())
    print(prices.round(3).to_string())
    print(by_price.round(3).to_string())
    print(checks.round(3).to_string())
    return out


if __name__ == "__main__":
    build()
