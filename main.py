# Math VI: Convexity and Optimization - group assignment 2026-2027
# Team 07, data file wind_network_07.csv
#
# Step 1: transmission problem, its dual, dual values, sensitivity analysis
# Step 2: robust problem for Gamma = 3, worst-case losses
# Step 3: robust problem for Gamma between 0 and 8, two plots

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
# read the link data: one row per arc (link) of the network
data = pd.read_csv("data/wind_network_07.csv")

# nominal loss fraction (average of smallest and largest recorded value) and maximal deviation d_ij
data["l_nom"] = (data["loss_min"] + data["loss_max"]) / 2   # nominal loss fraction
data["d"] = (data["loss_max"] - data["loss_min"]) / 2       # maximal deviation

# arcs are numbered 0, 1, ..., 792 (the row numbers); nodes are N001, ..., N096
arcs = list(data.index)
nodes = sorted(set(data["start_node"]) | set(data["end_node"]))

# the columns as dictionaries (arc -> value), quicker to use in loops than data.loc
start = data["start_node"].to_dict()
end = data["end_node"].to_dict()
kind = data["link_type"].to_dict()
cost = data["cost_eur_per_mwh"].to_dict()
capacity = data["capacity_mwh"].to_dict()
l_nom = data["l_nom"].to_dict()
d = data["d"].to_dict()

# arcs leaving and entering each node
out_arcs = {i: [a for a in arcs if start[a] == i] for i in nodes}
in_arcs = {i: [a for a in arcs if end[a] == i] for i in nodes}

# supply at the wind farms and demand at the substations (Table 1 of the assignment)
SUPPLY = {"N001": 280, "N002": 250, "N003": 240, "N004": 230}
DEMAND = {"N093": 260, "N094": 240, "N095": 230, "N096": 270}
# the three corridors (named as in the column link_type) and their balancing reserves R_k
CORRIDORS = ["north_export", "central_export", "south_export"]
RESERVE = {"north_export": 5, "central_export": 36, "south_export": 10}
# short names for printing
NAME = {"north_export": "North", "central_export": "Central",
        "south_export": "South", "shared_interconnector": "Interconnector"}


def arcs_of(link_type):
    """All arcs of one type, e.g. arcs_of('central_export')."""
    return [a for a in arcs if kind[a] == link_type]


def link(link_id):
    """Index of the arc with a given link id, e.g. link('A0395')."""
    return data.index[data["link_id"] == link_id][0]


def route_flows(f):
    """Total flow through the three corridors and the interconnector."""
    routes = CORRIDORS + ["shared_interconnector"]
    return {NAME[t]: sum(f[a] for a in arcs_of(t)) for t in routes}


# ------------------------------------------------------------------
# Transmission problem (nominal if gamma is None, robust otherwise)
# ------------------------------------------------------------------
def solve(gamma=None, supply=SUPPLY, demand=DEMAND, cap=None):
    # supply, demand and cap can be changed for the sensitivity analysis in Step 1(d)
    if cap is None:
        cap = capacity
    D = sum(supply.values())                                       # total energy D
    s = {i: supply.get(i, 0) - demand.get(i, 0) for i in nodes}   # net supply s_i (0 at transit nodes)

    # introduce a gurobipy model (OutputFlag = 0 hides the solver log)
    m = gp.Model()
    m.Params.OutputFlag = 0

    # add variables: flow f_ij >= 0 on every arc
    f = m.addVars(arcs, lb=0, name="f")

    # set the objective function: total transmission cost
    m.setObjective(gp.quicksum(cost[a] * f[a] for a in arcs), GRB.MINIMIZE)

    # flow balance: outflow - inflow = s_i
    flow = {}
    for i in nodes:
        flow[i] = m.addConstr(gp.quicksum(f[a] for a in out_arcs[i]) - gp.quicksum(f[a] for a in in_arcs[i]) == s[i])

    # capacities as constraints (not as bounds), so that we get their dual values
    cap_con = {a: m.addConstr(f[a] <= cap[a]) for a in arcs}

    # transmission agreements: at least 5% through North, at most 3% through the interconnector
    north = m.addConstr(gp.quicksum(f[a] for a in arcs_of("north_export")) >= 0.05 * D)
    inter = m.addConstr(gp.quicksum(f[a] for a in arcs_of("shared_interconnector")) <= 0.03 * D)

    # reserve constraints: energy lost in corridor k must not exceed its reserve R_k
    res = {}
    for k in CORRIDORS:
        nominal_loss = gp.quicksum(l_nom[a] * f[a] for a in arcs_of(k))
        if gamma is None:
            # nominal version: every loss fraction equals its nominal value
            res[k] = m.addConstr(nominal_loss <= RESERVE[k])
        else:
            # robust version obtained with LP duality (report, Step 2(a)),
            # lam and v are the dual variables of the inner problem (like lambda and u in practical 2)
            lam = m.addVar(lb=0)               # lambda_k >= 0, one per corridor
            v = m.addVars(arcs_of(k), lb=0)    # v_ij >= 0, one per corridor link
            for a in arcs_of(k):
                m.addConstr(lam + v[a] >= d[a] * f[a])
            res[k] = m.addConstr(nominal_loss + gamma * lam + v.sum() <= RESERVE[k])

    # optimize the model and return the model, variables and constraints (needed for the dual values)
    m.optimize()
    return {"model": m, "f": f, "flow": flow, "cap": cap_con, "north": north, "inter": inter, "res": res}


# ------------------------------------------------------------------
# Dual of the nominal problem (report, Step 1(a))
# ------------------------------------------------------------------
def solve_dual():
    D = sum(SUPPLY.values())
    s = {i: SUPPLY.get(i, 0) - DEMAND.get(i, 0) for i in nodes}

    m = gp.Model()
    m.Params.OutputFlag = 0

    # add variables: one dual variable per primal constraint, with the sign from Step 1(a)
    pi = m.addVars(nodes, lb=-GRB.INFINITY)              # flow balance (=): free
    mu = m.addVars(arcs, lb=-GRB.INFINITY, ub=0)         # capacity (<=): mu <= 0
    alpha = m.addVar(lb=0)                               # North agreement (>=): alpha >= 0
    beta = m.addVar(lb=-GRB.INFINITY, ub=0)              # interconnector agreement (<=): beta <= 0
    gam = m.addVars(CORRIDORS, lb=-GRB.INFINITY, ub=0)   # reserves (<=): gamma_k <= 0

    # set the objective function: right-hand sides times dual variables
    m.setObjective(gp.quicksum(s[i] * pi[i] for i in nodes)
                   + gp.quicksum(capacity[a] * mu[a] for a in arcs)
                   + 0.05 * D * alpha + 0.03 * D * beta
                   + gp.quicksum(RESERVE[k] * gam[k] for k in CORRIDORS), GRB.MAXIMIZE)

    # add constraints: one dual constraint per arc (primal variable f_ij >= 0 gives a "<= c_ij" constraint)
    for a in arcs:
        t = kind[a]
        lhs = pi[start[a]] - pi[end[a]] + mu[a]   # every arc appears in two flow balances and one capacity
        # extra terms depending on the type of arc
        if t == "north_export":
            lhs += alpha
        if t == "shared_interconnector":
            lhs += beta
        if t in CORRIDORS:
            lhs += l_nom[a] * gam[t]
        m.addConstr(lhs <= cost[a])

    m.optimize()
    return m, pi, mu, alpha, beta, gam


# ------------------------------------------------------------------
# Worst-case loss of a fixed plan f in corridor k (report, Step 2(d))
# The inner LP  max sum d f xi  s.t. sum xi <= gamma, 0 <= xi <= 1
# is solved by giving xi = 1 to the largest terms d*f (and a fraction to the next one).
# ------------------------------------------------------------------
def worst_case_loss(f, k, gamma):
    nominal = sum(l_nom[a] * f[a] for a in arcs_of(k))
    # sort the terms d_ij * f_ij from large to small and spend the budget gamma on the largest ones
    terms = sorted([d[a] * f[a] for a in arcs_of(k)], reverse=True)
    extra, budget = 0, gamma
    for w in terms:
        take = min(1, budget)      # xi_ij is at most 1
        extra += take * w
        budget -= take
        if budget <= 0:
            break
    return nominal, extra


# ------------------------------------------------------------------
# Largest flow corridor k can carry with its capacities and robust reserve (report, Step 3)
# ------------------------------------------------------------------
def corridor_max(k, gamma):
    m = gp.Model()
    m.Params.OutputFlag = 0
    A = arcs_of(k)
    # same robust reserve constraint as in solve(), but only for the links of corridor k
    f = m.addVars(A, lb=0)
    lam = m.addVar(lb=0)
    v = m.addVars(A, lb=0)
    for a in A:
        m.addConstr(f[a] <= capacity[a])
        m.addConstr(lam + v[a] >= d[a] * f[a])
    m.addConstr(gp.quicksum(l_nom[a] * f[a] for a in A) + gamma * lam + v.sum() <= RESERVE[k])
    # maximize the total flow through the corridor
    m.setObjective(f.sum(), GRB.MAXIMIZE)
    m.optimize()
    return m.ObjVal


def first_gamma_where(condition, lo, hi):
    """Bisection: smallest gamma in [lo, hi] for which condition(gamma) is True."""
    # condition is False at lo and True at hi; halve the interval 30 times
    for _ in range(30):
        mid = (lo + hi) / 2
        if condition(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ==================================================================
# STEP 1
# ==================================================================
print("STEP 1(b)")
# solve the nominal problem and its dual
P = solve()
f_nom = {a: P["f"][a].X for a in arcs}
cost_nom = P["model"].ObjVal
dual, pi, mu, alpha, beta, gam = solve_dual()
# optimal values (equal by strong duality) and the flow per route
print("optimal cost primal:", round(cost_nom, 4))
print("optimal value dual :", round(dual.ObjVal, 4))
for r, v in route_flows(f_nom).items():
    print("  flow", r, round(v, 3))
for k in CORRIDORS:
    print("  nominal loss", NAME[k], round(sum(l_nom[a] * f_nom[a] for a in arcs_of(k)), 4))
# which corridor and interconnector links carry flow
for t in CORRIDORS + ["shared_interconnector"]:
    print("  links used", NAME[t], [(data.loc[a, "link_id"], round(f_nom[a], 2)) for a in arcs_of(t) if f_nom[a] > 1e-6])

# complementary slackness, using the solution of the dual model:
# f_ij * (c_ij - left-hand side of its dual constraint) = 0 and mu_ij * (u_ij - f_ij) = 0 for every arc
largest = 0
for a in arcs:
    t = kind[a]
    lhs = pi[start[a]].X - pi[end[a]].X + mu[a].X
    if t == "north_export":
        lhs += alpha.X
    if t == "shared_interconnector":
        lhs += beta.X
    if t in CORRIDORS:
        lhs += l_nom[a] * gam[t].X
    largest = max(largest, abs(f_nom[a] * (cost[a] - lhs)),
                  abs(mu[a].X * (capacity[a] - f_nom[a])))
print("  largest complementary slackness product:", largest)
# arcs with positive flow need a tight dual constraint; saturated arcs may have mu < 0
print("  arcs with positive flow:", sum(f_nom[a] > 1e-6 for a in arcs))
print("  saturated arcs:", sum(abs(f_nom[a] - capacity[a]) < 1e-6 for a in arcs),
      " arcs with mu < 0:", sum(mu[a].X < -1e-6 for a in arcs))

# the dual model and Gurobi's duals (Pi) are two optimal dual solutions; compare potentials (relative to N096)
differ = [i for i in nodes
          if abs((pi[i].X - pi["N096"].X) - (P["flow"][i].Pi - P["flow"]["N096"].Pi)) > 1e-6]
# nodes that some flow passes through
carry_flow = set(start[a] for a in arcs if f_nom[a] > 1e-6) | \
             set(end[a] for a in arcs if f_nom[a] > 1e-6)
print("  potentials that differ:", differ, "- carry flow:", [i for i in differ if i in carry_flow])

# dual values from Gurobi (attribute Pi); for a minimisation problem Pi >= 0 for ">=" and Pi <= 0 for "<="
print("\nSTEP 1(c)  (dual value, slack)")
print("  North agreement:", P["north"].Pi, P["north"].Slack)
print("  Interconnector :", P["inter"].Pi, P["inter"].Slack)
for k in CORRIDORS:
    print("  Reserve", NAME[k], ":", P["res"][k].Pi, round(P["res"][k].Slack, 4))

print("\nSTEP 1(d)")
# (i) supply N001 +1 and demand N096 +1, so also D = 1001
# changed right-hand sides: s_N001 +1, s_N096 -1, 0.05 D +0.05, 0.03 D +0.03
# predicted change = sum of (dual value * change of right-hand side)
pred = (P["flow"]["N001"].Pi * 1 + P["flow"]["N096"].Pi * (-1)
        + P["north"].Pi * 0.05 + P["inter"].Pi * 0.03)
print("  (i) pi_N001 =", P["flow"]["N001"].Pi, " pi_N096 =", P["flow"]["N096"].Pi)
print("      predicted change:", round(pred, 4))
# re-solve with the change to compare with the prediction
sup = dict(SUPPLY); sup["N001"] += 1
dem = dict(DEMAND); dem["N096"] += 1
new = solve(supply=sup, demand=dem)
print("      new cost:", round(new["model"].ObjVal, 4), " actual change:", round(new["model"].ObjVal - cost_nom, 4))
# the same change in the other direction (-1 MWh), to check the slope on both sides
sup = dict(SUPPLY); sup["N001"] -= 1
dem = dict(DEMAND); dem["N096"] -= 1
print("      change for -1 MWh instead:", round(solve(supply=sup, demand=dem)["model"].ObjVal - cost_nom, 4))

# (ii) capacity of Central link A0395 +1
print("  (ii) Central links: flow, capacity, dual mu")
for a in arcs_of("central_export"):
    print("      ", data.loc[a, "link_id"], round(f_nom[a], 2), capacity[a], P["cap"][a].Pi)
# we choose A0395 (largest |mu|); predicted change = mu * (+1)
a395 = link("A0395")
cap = dict(capacity)
cap[a395] += 1
new = solve(cap=cap)
print("      predicted change:", P["cap"][a395].Pi,
      " new cost:", round(new["model"].ObjVal, 4), " actual change:", round(new["model"].ObjVal - cost_nom, 4))


# ==================================================================
# STEP 2
# ==================================================================
print("\nSTEP 2(b)  Gamma = 3")
# solve the robust problem for Gamma = 3 and compare with the nominal solution
R = solve(gamma=3)
f_rob = {a: R["f"][a].X for a in arcs}
print("  robust cost:", round(R["model"].ObjVal, 4), " increase:", round(R["model"].ObjVal - cost_nom, 4),
      " (", round(100 * (R["model"].ObjVal / cost_nom - 1), 2), "% )")
nom_routes, rob_routes = route_flows(f_nom), route_flows(f_rob)
for r in rob_routes:
    print("  flow", r, " robust", round(rob_routes[r], 3), " nominal", round(nom_routes[r], 3))
# dual values of the robust reserve constraints: only binding ones are nonzero
for k in CORRIDORS:
    print("  robust reserve dual", NAME[k], round(R["res"][k].Pi, 4))
print("  agreement duals robust: north", R["north"].Pi, " inter", R["inter"].Pi)
# flow per corridor link in both plans, to see which links lose flow
print("  corridor links (link, d, nominal flow, robust flow):")
for t in CORRIDORS + ["shared_interconnector"]:
    for a in arcs_of(t):
        if f_nom[a] > 1e-6 or f_rob[a] > 1e-6:
            print("      ", data.loc[a, "link_id"], round(d[a], 4), round(f_nom[a], 2), round(f_rob[a], 2))

# worst-case loss per corridor for both plans, compared with the reserve
print("\nSTEP 2(d)  worst-case loss over Lambda(3)")
for plan, f in [("nominal", f_nom), ("robust", f_rob)]:
    for k in CORRIDORS:
        nominal, extra = worst_case_loss(f, k, 3)
        status = "EXCEEDED" if nominal + extra > RESERVE[k] + 1e-6 else "ok"
        print(f"  {plan:8s} {NAME[k]:8s} nominal {nominal:.4f} + extra {extra:.4f} = {nominal + extra:.4f}"
              f"  (reserve {RESERVE[k]})  {status}")


# ==================================================================
# STEP 3
# ==================================================================
print("\nSTEP 3")
# solve the robust problem for Gamma = 0, 0.05, ..., 8 and store cost and flows
rows = []
for g in np.arange(0, 8.0001, 0.05):
    S = solve(gamma=g)
    if S["model"].Status == GRB.OPTIMAL:        # feasible: store cost and flow per route
        fl = route_flows({a: S["f"][a].X for a in arcs})
        rows.append([g, True, S["model"].ObjVal] + list(fl.values()))
    else:                                        # infeasible: no cost or flows
        rows.append([g, False, np.nan, np.nan, np.nan, np.nan, np.nan])
study = pd.DataFrame(rows, columns=["gamma", "feasible", "cost", "North", "Central", "South", "Interconnector"])
study.to_csv("results/gamma_study.csv", index=False)   # all results, also used for the plots
# print every 10th row (Gamma = 0, 0.5, 1, ...)
print(study[study["gamma"].round(2).isin(np.arange(0, 8.01, 0.5).round(2))].round(3).to_string(index=False))

# where things change (bisection on Gamma); each function says whether something holds at gamma = g
def cost_rises(g):
    S = solve(gamma=g)
    return S["model"].ObjVal > cost_nom + 1e-6

def south_reserve_binds(g):
    S = solve(gamma=g)
    return S["res"]["south_export"].Pi < -1e-6

def north_reserve_binds(g):
    S = solve(gamma=g)
    return S["res"]["north_export"].Pi < -1e-6

def north_above_50(g):
    S = solve(gamma=g)
    return sum(S["f"][a].X for a in arcs_of("north_export")) > 50 + 1e-6

def infeasible(g):
    S = solve(gamma=g)
    return S["model"].Status != GRB.OPTIMAL

# the grid shows feasible at 6.05 and infeasible at 6.10, so we search the threshold in between
g_star = first_gamma_where(infeasible, 6.0, 6.1)
print("  infeasible from Gamma =", round(g_star, 6))
print("  cost starts rising at   ", round(first_gamma_where(cost_rises, 1, 1.5), 4))
print("  South reserve binds from", round(first_gamma_where(south_reserve_binds, 3, 5), 4))
print("  North flow > 50 from    ", round(first_gamma_where(north_above_50, 4.5, 5), 4))
print("  North reserve binds from", round(first_gamma_where(north_reserve_binds, 5, 6), 4))
# dual values just before the threshold
for g in [6.05]:
    S = solve(gamma=g)
    print("  duals at Gamma", g, ": Central reserve", round(S["res"]["central_export"].Pi, 3),
          " interconnector", round(S["inter"].Pi, 3))

# largest flow per corridor (explains the infeasibility): when the corridor maxima plus the
# 30 MWh interconnector cap are below 1000 MWh, the total supply cannot be transmitted
print("  corridor maxima (North, Central, South, total incl. 30 MWh interconnector):")
for g in [0, 3, 6, 6.0658, 8]:
    mx = [corridor_max(k, g) for k in CORRIDORS]
    print("   Gamma", g, [round(v, 2) for v in mx], round(sum(mx) + 30, 2))

# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------
# split the results into feasible and infeasible values of Gamma
feas = study[study["feasible"]]
infeas = study[~study["feasible"]]

# figure 1: optimal cost against Gamma; the infeasible part is shaded and marked with crosses
plt.figure(figsize=(7, 4))
plt.plot(feas["gamma"], feas["cost"], color="#257de0", lw=2, label="optimal robust cost")
plt.axhline(cost_nom, color="#9c9c9c", lw=1, ls="--", label="nominal cost")
plt.axvspan(g_star, 8, color="#d9d9d9", alpha=0.6, label=f"infeasible (Γ > {g_star:.3f})")
plt.plot(infeas["gamma"], [cost_nom - 60] * len(infeas), "x", color="#6b6b6b", ms=4)
plt.xlabel("budget of uncertainty Γ")
plt.ylabel("optimal total cost (€)")
plt.xlim(0, 8)
plt.title("Optimal total cost of the robust problem against Γ")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("results/fig_cost_vs_gamma.png", dpi=200)

# figure 2: flow per route against Gamma; dotted lines are the flows of the nominal solution
plt.figure(figsize=(7, 4))
colors = {"North": "#257de0", "Central": "#f47230", "South": "#00b894", "Interconnector": "#f2a600"}
for r, c in colors.items():
    plt.plot(feas["gamma"], feas[r], color=c, lw=2, label=r)
    plt.axhline(nom_routes[r], color=c, lw=1, ls=":")
plt.axvspan(g_star, 8, color="#d9d9d9", alpha=0.6, label="infeasible")
plt.xlabel("budget of uncertainty Γ")
plt.ylabel("total flow (MWh)")
plt.xlim(0, 8)
plt.title("Flow per corridor against Γ (dotted: nominal solution)")
plt.legend(frameon=False, loc="center right")
plt.tight_layout()
plt.savefig("results/fig_flows_vs_gamma.png", dpi=200)
print("plots saved")
