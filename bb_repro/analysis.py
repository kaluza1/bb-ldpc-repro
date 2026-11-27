"""Recalculate the paper tables from numeric inputs and archived outcomes."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import binom

DATA = Path(__file__).resolve().parents[1] / "data"
OPS = "IUMC"
WGRID = np.arange(1801)
PGRID = np.geomspace(1e-9, .005, 1500)
SATURATION = 1 - 2.**-23
FAMILIES = ("loglogistic", "weibull", "broken_low9", "broken_low18")
ETAS = (None, 0., .01, .1, 1.)


def load_json(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def load_csv(filename):
    with (DATA / filename).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mixture_log_e(n, k, null, alternatives):
    values = [k * math.log(a / null) + (n - k) * math.log((1 - a) / (1 - null))
              for a in alternatives]
    hi = max(values)
    return hi + math.log(math.fsum(math.exp(v - hi) for v in values) / len(values))


def first_lower_crossing(n, failure_positions, null, alpha, alternatives):
    """Re-evaluate the complete saved chronological prefix."""
    events = set(failure_positions)
    if len(events) != len(failure_positions) or any(not 1 <= i <= n for i in events):
        raise ValueError("Invalid chronological trial indices")
    k = 0
    for i in range(1, n + 1):
        k += i in events
        e = mixture_log_e(i, k, null, alternatives)
        if e >= -math.log(alpha):
            return i, k, e
    raise ValueError("Lower arm did not reject the null")


def binomial_tail(n, k, p):
    return math.fsum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def bracket_results():
    evidence = load_json("bracket_evidence.json")
    alpha, low0, high0 = (evidence[k] for k in ("per_arm_alpha", "target", "upper_target"))
    results = []
    for record in evidence["comparisons"]:
        result = {k: record[k] for k in ("code", "instruction")}
        for arch in ("long", "near"):
            lo, hi = record[f"{arch}_low"], record[f"{arch}_high"]
            n, k, e = first_lower_crossing(
                lo["n"], lo["failure_positions"], low0, alpha, evidence["lower_alternatives"])
            if n != lo["n"] or n > lo["available"]:
                raise ValueError("First stopping decision does not match the archived prefix")
            result.update({f"{arch}_low_p": lo["p"], f"{arch}_low_shots": n,
                           f"{arch}_low_failures": k, f"{arch}_low_log_e": e})
            if hi["test"] == "mixture":
                a = hi.get("fresh_alpha", alpha)
                prev = hi.get("prior_fixed_test")
                risk = a if prev is None else (
                    a + binomial_tail(prev["n"], prev["rejection_failures"], high0))
                score = mixture_log_e(hi["n"], hi["failures"], high0, hi["alternatives"])
                passed = score >= -math.log(a)
                test = "log_e"
            elif hi["test"] == "exact_binomial":
                risk = alpha
                score = binomial_tail(hi["n"], hi["failures"], high0)
                passed = score <= alpha
                test = "one_sided_p_value"
            else:
                raise ValueError("Unknown upper-arm evidence")
            if not passed or risk > alpha or not 0 < lo["p"] < hi["p"]:
                raise ValueError("Insufficient upper evidence or unordered bracket")
            result.update({f"{arch}_high_p": hi["p"], f"{arch}_high_shots": hi["n"],
                           f"{arch}_high_failures": hi["failures"], f"{arch}_high_test": test,
                           f"{arch}_high_score": score, f"{arch}_high_risk_bound": risk})
        result["ratio_low"] = result["long_low_p"] / result["near_high_p"]
        result["ratio_high"] = result["long_high_p"] / result["near_low_p"]
        result["per_comparison_confidence"] = 1 - 4 * alpha
        results.append(result)
    return results


def ibm_spectrum(params):
    log_f0, gamma, w0, logical_rank, columns = params
    sat = 1 - 2.**-logical_rank
    f = -sat * np.expm1(-math.exp(log_f0) / sat * (WGRID / w0)**gamma)
    return columns, np.where(WGRID >= w0, f, 0.)


def reconstructed_spectrum(weights, theta, family):
    w = np.asarray(weights, dtype=float)
    logw = np.log(np.maximum(w, 1e-300))
    gamma = np.exp(theta[0])
    z = gamma * (logw - theta[1])
    if family.startswith("broken_low"):
        low, wc = float(family.removeprefix("broken_low")), theta[2]
        z = (low * (logw - theta[1]) + (gamma - low) / 2 * (
            np.logaddexp(0., 2 * (logw - wc))
            - np.logaddexp(0., 2 * (theta[1] - wc))))
    success = expit(z) if family == "loglogistic" else -np.expm1(-np.exp(np.clip(z, -745, 40)))
    return np.where(w >= 9, SATURATION * success, 0.)


def refit_family(observations, family):
    w, n, k = np.asarray(observations, dtype=float).T
    bounds = [(math.log(.2), math.log(100.)), (math.log(10.), math.log(2000.))]
    starts = [[math.log(gamma), math.log(float(np.median(w)))] for gamma in (8., 20., 40.)]
    if family.startswith("broken_low"):
        bounds.append((math.log(20.), math.log(1600.)))
        starts = [theta + [math.log(wc)] for theta in starts for wc in (100., 400., 1000.)]

    def objective(theta):
        f = np.clip(reconstructed_spectrum(w, theta, family), 1e-15, 1 - 1e-15)
        return float(-np.sum(k * np.log(f) + (n - k) * np.log1p(-f)))

    fits = [minimize(objective, start, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 500, "ftol": 1e-11}) for start in starts]
    valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not valid:
        raise RuntimeError(f"None of the fixed optimizer starts converged: {family}")
    fit = min(valid, key=lambda item: item.fun)
    return {"theta": fit.x.tolist(), "negative_log_likelihood": float(fit.fun)}


def refit_mc(obs=None):
    if obs is None:
        rows = load_csv("two_gross_fixed_weight.csv")
        obs = {op: [(int(r["weight"]), int(r["shots"]), int(r["failures"]))
                    for r in rows if r["instruction"] == op] for op in "MC"}
        if {op: sum(n for _, n, _ in points) for op, points in obs.items()} != {"M": 723, "C": 1532}:
            raise ValueError("Recorded sample cohorts were changed")
    return {op: {family: refit_family(points, family) for family in FAMILIES}
            for op, points in obs.items()}


def convolve(n, fraction, p):
    maximum = float(np.max(p))
    if binom.sf(WGRID[-1], n, maximum / 15) > 1e-85:
        raise ValueError("Insufficient weight cutoff for the requested physical rates")
    return binom.pmf(WGRID, n, np.asarray(p)[..., None] / 15) @ fraction


def shapes(data, code, near):
    counts = data["route_counts"][code]
    idle = data["opportunity_types"].index("idle")
    values = {}
    for op, route in counts.items():
        long, short = (route[k] for k in ("long", "near"))
        if len(long) != len(data["opportunity_types"]) or len(long) != len(short):
            raise ValueError("Invalid opportunity inventory")
        total = sum(long)
        extra = short[idle] - long[idle] if near else 0
        base = sum(short) - extra if near else total
        if total <= 0 or extra < 0 or base < 0:
            raise ValueError("Invalid opportunity counts")
        if code == "Two-Gross" and op in "MC" and (
            15 * total != data["two_gross_reconstructed_MC_fault_columns"][op]
        ):
            raise ValueError("Two-Gross M/C decoder columns do not agree with the circuit count")
        values[op] = (total, base, extra)
    values["U"] = values["I"]  # No measured U routing spectrum.
    return values


def effective_p(p, shape, eta):
    n, b, d = shape
    if n == b and not d:
        return p
    return -15 * math.expm1((b * math.log1p(-p / 15) + d * math.log1p(-eta * p / 15)) / n)


def counts_for(data, code):
    return dict(zip(data["instructions"], data["instruction_counts"][code], strict=True))


def weighted_budget(counts, rates):
    return {op: n * rates["C" if op == "T" else op] for op, n in counts.items()}


def root_for_budget(counts, rate, scheme, eta, upper):
    def eval_p(p):
        return weighted_budget(counts, {op: rate(op, effective_p(p, scheme[op], eta))
                                        for op in OPS})

    scale = max((b + eta * d) / n for n, b, d in scheme.values())
    x = brentq(lambda z: math.fsum(eval_p(math.exp(z)).values()) - .01,
               math.log(1e-12), math.log(upper / max(1., scale)), xtol=1e-13)
    p = math.exp(x)
    contributions = eval_p(p)
    if not math.isclose(math.fsum(contributions.values()), .01, rel_tol=1e-9):
        raise RuntimeError("The root did not satisfy the requested budget")
    return p, contributions


def interpolate_ibm_999(data, spectra):
    """Table 10 power-law interpolation using IBM's own Two-Gross assumptions."""
    values = []
    for code in ("Gross", "Two-Gross"):
        counts = counts_for(data, code)

        def budget(p):
            rates = {op: float(convolve(n, f, p)) for op, (n, f) in spectra[code].items()}
            if code == "Two-Gross":
                for op, ((ph, rh), (pl, rl)) in data["IBM_two_gross_MC_assumptions"].items():
                    rates[op] = rh * (p / ph)**(math.log(rh / rl) / math.log(ph / pl))
            return math.fsum(weighted_budget(counts, rates).values())

        ph, pl = data["IBM_interpolation_p"][code]
        bh, bl = budget(ph), budget(pl)
        slope = math.log(bh / bl) / math.log(ph / pl)
        p = ph * (.001 / bh)**(1 / slope)
        th, tl = data["IBM_printed_table10_budgets"][code]
        table_slope = math.log(th / tl) / math.log(ph / pl)
        table_p = ph * (.001 / th)**(1 / table_slope)
        values.append({"code": code, "p_TFIM999_from_printed_table10": table_p,
                       "p_TFIM999_from_table6_and_assumptions": p, "p_high": ph, "p_low": pl,
                       "calculated_budget_high": bh, "calculated_budget_low": bl,
                       "printed_budget_high": th, "printed_budget_low": tl})
    return values


def recompute(*, refit=False, fresh_mc=None):
    """Return manuscript values, operation contributions and fit diagnostics."""
    data = load_json("inputs.json")
    spectra = {code: {op: ibm_spectrum(model) for op, model in models.items()}
               for code, models in data["table6"].items()}
    fitted = refit_mc(fresh_mc) if refit or fresh_mc is not None else None
    theta = data["two_gross_fitted_theta"] if fitted is None else {
        op: {family: fit["theta"] for family, fit in fits.items()} for op, fits in fitted.items()
    }
    gross, tg = (counts_for(data, key) for key in ("Gross", "Two-Gross"))
    grs = spectra["Gross"]
    tgs = spectra["Two-Gross"]
    tg_curves = {op: convolve(n, f, PGRID) for op, (n, f) in tgs.items()}
    for op, n in data["two_gross_reconstructed_MC_fault_columns"].items():
        f = np.column_stack([reconstructed_spectrum(WGRID, theta[op][family], family)
                             for family in FAMILIES])
        tg_curves[op] = convolve(n, f, PGRID)
    log_grid = np.log(PGRID)
    log_curves = {op: np.log(np.maximum(v, 1e-300)) for op, v in tg_curves.items()}

    def gross_rate(op, p):
        n, f = grs[op]
        return float(convolve(n, f, p))

    def tg_rate(op, p, family_index):
        if p > PGRID[-1]:
            raise ValueError("Requested rate beyond archived interpolation grid")
        curve = log_curves[op]
        if curve.ndim == 2:
            curve = curve[:, family_index]
        return math.exp(float(np.interp(math.log(max(p, PGRID[0])), log_grid, curve)))

    rows, budgets = [], []
    for x in ETAS:
        near = x is not None
        eta = 0. if x is None else x
        scheme = shapes(data, "Gross", near)
        a, a_terms = root_for_budget(gross, gross_rate, scheme, eta, .001)
        scheme = shapes(data, "Two-Gross", near)
        b = {family: root_for_budget(tg, lambda op, p: tg_rate(op, p, i), scheme, eta, .0049)
             for i, family in enumerate(FAMILIES)}
        primary = b["loglogistic"][0]
        if x is None:
            long_a, long_b = a, primary
        arch = "nearest-neighbour" if near else "long-range"
        rows.append(dict(architecture=arch, extra_idle_over_gate=x, gross_p_TFIM99=a,
                         gross_long_over_p=long_a / a,
                         two_gross_p_TFIM99_loglogistic=primary,
                         two_gross_long_over_p=long_b / primary,
                         two_gross_p_TFIM99_family_min=min(v[0] for v in b.values()),
                         two_gross_p_TFIM99_family_max=max(v[0] for v in b.values())))
        budgets.append({"architecture": arch, "extra_idle_over_gate": x, "Gross": a_terms,
                        "Two-Gross": {f: {"p_TFIM99": p, "terms": t} for f, (p, t) in b.items()}})
    return {"tfim99": rows, "budget_details": budgets,
            "ibm_999": interpolate_ibm_999(data, spectra),
            "one_percent": bracket_results(),
            "fit_mode": ("fresh_redecoded_MC" if fresh_mc is not None
                         else ("refit" if refit else "archived_coefficients")),
            "refitted_MC": fitted}


def read_fresh_mc(paths):
    """Use only complete, independent, baseline-matched fixed-weight runs."""
    result = {}
    reference = load_json("inputs.json")["two_gross_reconstructed_MC_fault_columns"]
    for op, path in zip("MC",paths,strict=True):
        r = json.loads(path.read_text(encoding="utf-8"))
        config = r["config"]
        m = config["model_receipt"]
        if (not r["complete"] or r["decoded_shots"] != config["shots"]
                or config.get("replay") or config["physical_p"] is not None
                or (m["code"],m["architecture"],m["instruction"],m["raw_faults"]) != (
                    "two-gross","long-range",op,reference[op])
                or m["count_match_saved_inventory"] is not True):
            raise ValueError("Use completed fresh fixed-weight Two-Gross M and C long-range runs")
        points = sorted((int(w),int(v["shots"]),int(v["failures"]))
                        for w,v in r["by_weight"].items())
        if ([(w,n) for w,n,_ in points] != sorted(map(tuple,config["weight_plan"]))
                or len(points)<4 or any(not 0<=k<=n for _,n,k in points)
                or sum(n for _,n,_ in points)!=r["decoded_shots"]
                or not 0<sum(k for _,_,k in points)<r["decoded_shots"]):
            raise ValueError("Need the full planned cohort, at least four weights, and both failures and successes")
        result[op] = points
    return result


def check_reference(rows):
    expected = load_csv("expected_tfim99.csv")
    maximum = 0.
    for row, reference in zip(rows, expected, strict=True):
        if set(row) != set(reference):
            raise ValueError("Columns differ from the archival check")
        for key, value in row.items():
            target = reference[key]
            if key == "architecture" or value is None:
                if (value or "") != target:
                    raise ValueError(f"Unexpected scenario key: {row}")
            elif value == float(target) == 0.:
                continue
            else:
                error = abs(value / float(target) - 1)
                maximum = max(maximum, error)
                if error > 2e-8:
                    raise ValueError(f"Reference mismatch for {key}/{target}: {value}")
    return maximum
