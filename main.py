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
import os
import matplotlib.pyplot as plt

# Firstly, we prepare all the data needed for the assignment.
data = pd.read_csv("data/wind_network_07.csv")

#  Preparing nominal loss fraction and max deviation
data["l_nom"] = (data["loss_min"] + data["loss_max"]) / 2   
data["d"] = (data["loss_max"] - data["loss_min"]) / 2      

# Define the arcs and nodes
arcs = list(data.index)
nodes = sorted(set(data["start_node"]) | set(data["end_node"]))

# Transform data to dictionaries so that we can work with the data in a mathematical way with key and value
start = data["start_node"].to_dict()
end = data["end_node"].to_dict()
kind = data["link_type"].to_dict()
cost = data["cost_eur_per_mwh"].to_dict()
capacity = data["capacity_mwh"].to_dict()
l_nom = data["l_nom"].to_dict()
d = data["d"].to_dict()

# Defining the arcs leaving and entering each node and put them in a dictionary
out_arcs = {i: [a for a in arcs if start[a] == i] for i in nodes}
in_arcs = {i: [a for a in arcs if end[a] == i] for i in nodes}

# Taking over the constants supply, demand, corridors and reserves from the assignment
SUPPLY = {"N001": 280, "N002": 250, "N003": 240, "N004": 230}
DEMAND = {"N093": 260, "N094": 240, "N095": 230, "N096": 270}

CORRIDORS = ["north_export", "central_export", "south_export"]
RESERVE = {"north_export": 5, "central_export": 36, "south_export": 10}

NAME = {"north_export": "North", "central_export": "Central",
        "south_export": "South", "shared_interconnector": "Interconnector"}

# Function to find all arcs of one type, e.g. arcs_of('central_export').
def arcs_of(link_type):
    return [a for a in arcs if kind[a] == link_type]

# Function to find index of the arc with a given link id, e.g. link('A0395').
def link(link_id):
    return data.index[data["link_id"] == link_id][0]

# Total flow through the three corridors and the interconnector.
def route_flows(f):
    routes = CORRIDORS + ["shared_interconnector"]
    return {NAME[t]: sum(f[a] for a in arcs_of(t)) for t in routes}


# Solve nominal or robust transmission problem
def solve(gamma=None, supply=SUPPLY, demand=DEMAND, cap=capacity):
    D = sum(supply.values())                                       
    s = {i: supply.get(i, 0) - demand.get(i, 0) for i in nodes}  

    m = gp.Model()
    m.Params.OutputFlag = 0

    f = m.addVars(arcs, lb=0, name="f")

   # Objective: minimize total transmission cost
    m.setObjective(gp.quicksum(cost[a] * f[a] for a in arcs), GRB.MINIMIZE)

    # Flow balance
    flow = {}
    for i in nodes:
        flow[i] = m.addConstr(gp.quicksum(f[a] for a in out_arcs[i]) - gp.quicksum(f[a] for a in in_arcs[i]) == s[i])

   # Arc capacities
    cap_con = {a: m.addConstr(f[a] <= cap[a]) for a in arcs}

    # Transmission agreements
    north = m.addConstr(gp.quicksum(f[a] for a in arcs_of("north_export")) >= 0.05 * D)
    inter = m.addConstr(gp.quicksum(f[a] for a in arcs_of("shared_interconnector")) <= 0.03 * D)

    # Reserve constraints
    res = {}
    for k in CORRIDORS:
        nominal_loss = gp.quicksum(l_nom[a] * f[a] for a in arcs_of(k))
        if gamma is None:
            res[k] = m.addConstr(nominal_loss <= RESERVE[k])
        else:
            lam = m.addVar(lb=0)               
            u = m.addVars(arcs_of(k), lb=0)   
            for a in arcs_of(k):
                m.addConstr(lam + u[a] >= d[a] * f[a])
            res[k] = m.addConstr(nominal_loss + gamma * lam + u.sum() <= RESERVE[k])

    m.optimize()
    return {"model": m, "f": f, "flow": flow, "cap": cap_con, "north": north, "inter": inter, "res": res}


# Dual of the nominal problem (Step 1(a))
def solve_dual():
    D = sum(SUPPLY.values())
    s = {i: SUPPLY.get(i, 0) - DEMAND.get(i, 0) for i in nodes}

    m = gp.Model()
    m.Params.OutputFlag = 0

    # dual variables
    pi = m.addVars(nodes, lb=-GRB.INFINITY)              
    mu = m.addVars(arcs, lb=-GRB.INFINITY, ub=0)        
    alpha = m.addVar(lb=0)                               
    beta = m.addVar(lb=-GRB.INFINITY, ub=0)             
    gam = m.addVars(CORRIDORS, lb=-GRB.INFINITY, ub=0)  

    m.setObjective(gp.quicksum(s[i] * pi[i] for i in nodes)
                   + gp.quicksum(capacity[a] * mu[a] for a in arcs)
                   + 0.05 * D * alpha + 0.03 * D * beta
                   + gp.quicksum(RESERVE[k] * gam[k] for k in CORRIDORS), GRB.MAXIMIZE)

    # dual constraints
    for a in arcs:
        t = kind[a]
        lhs = pi[start[a]] - pi[end[a]] + mu[a]   
        if t == "north_export":
            lhs += alpha
        if t == "shared_interconnector":
            lhs += beta
        if t in CORRIDORS:
            lhs += l_nom[a] * gam[t]
        m.addConstr(lhs <= cost[a])

    m.optimize()
    return m, pi, mu, alpha, beta, gam


# STEP 1(b): Compute
# Solve Primal and Dual
P = solve()
f_nom = {a: P["f"][a].X for a in arcs}
cost_nom = P["model"].ObjVal
dual, pi, mu, alpha, beta, gam = solve_dual()

# Check complementary slackness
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

# STEP 1(b): Print Results
print("\nSTEP 1(b)")
print("optimal cost primal:", round(cost_nom, 4))
print("optimal value dual :", round(dual.ObjVal, 4))
for r, v in route_flows(f_nom).items():
    print("  flow", r, round(v, 3))

print("  largest complementary slackness product:", largest)
for k in CORRIDORS:
    print("  nominal loss", NAME[k], round(sum(l_nom[a] * f_nom[a] for a in arcs_of(k)), 4))
for t in CORRIDORS + ["shared_interconnector"]:
    print("  links used", NAME[t], [(data.loc[a, "link_id"], round(f_nom[a], 2)) for a in arcs_of(t) if f_nom[a] > 1e-6])
print("  arcs with positive flow:", sum(f_nom[a] > 1e-6 for a in arcs))
print("  saturated arcs:", sum(abs(f_nom[a] - capacity[a]) < 1e-6 for a in arcs),
      " arcs with mu < 0:", sum(mu[a].X < -1e-6 for a in arcs))


# STEP 1(c): Dual values and slacks 
print("\nSTEP 1(c)")
print("  North agreement:", P["north"].Pi, P["north"].Slack)
print("  Interconnector :", P["inter"].Pi, P["inter"].Slack)
for k in CORRIDORS:
    print("  Reserve", NAME[k], ":", P["res"][k].Pi, round(P["res"][k].Slack, 4))


# STEP 1(d)(i) supply N001 +1 and demand N096 +1 => D = 1001
print("\nSTEP 1(d)")
pred = (P["flow"]["N001"].Pi * 1 + P["flow"]["N096"].Pi * (-1)
        + P["north"].Pi * 0.05 + P["inter"].Pi * 0.03)
print("  (i) pi_N001 =", P["flow"]["N001"].Pi, " pi_N096 =", P["flow"]["N096"].Pi)
print("      predicted change:", round(pred, 4))
sup = dict(SUPPLY); sup["N001"] += 1
dem = dict(DEMAND); dem["N096"] += 1
new = solve(supply=sup, demand=dem)
print("      new cost:", round(new["model"].ObjVal, 4), " actual change:", round(new["model"].ObjVal - cost_nom, 4))


# STEP 1(d)(ii) capacity of Central link A0395 +1
print("  (ii) Central links: flow, capacity, dual mu")
for a in arcs_of("central_export"):
    print("      ", data.loc[a, "link_id"], round(f_nom[a], 2), capacity[a], P["cap"][a].Pi)
a395 = link("A0395")
cap = dict(capacity)
cap[a395] += 1
new = solve(cap=cap)
print("      predicted change:", P["cap"][a395].Pi,
      " new cost:", round(new["model"].ObjVal, 4), " actual change:", round(new["model"].ObjVal - cost_nom, 4))


# STEP 2: Robust problem (Gamma = 3) and worst-case losses

# Nominal and worst-case extra loss for a fixed flow f
def worst_case_loss(f, k, gamma):
    nominal = sum(l_nom[a] * f[a] for a in arcs_of(k))
    terms = sorted([d[a] * f[a] for a in arcs_of(k)], reverse=True)
    extra, budget = 0, gamma
    for w in terms:
        take = min(1, budget)      
        extra += take * w
        budget -= take
        if budget <= 0:
            break
    return nominal, extra


# STEP 2(b): Solve robust problem for Gamma = 3 
print("\nSTEP 2(b)  Gamma = 3")
R = solve(gamma=3)
f_rob = {a: R["f"][a].X for a in arcs}
print("  robust cost:", round(R["model"].ObjVal, 4), " increase:", round(R["model"].ObjVal - cost_nom, 4),
      " (", round(100 * (R["model"].ObjVal / cost_nom - 1), 2), "% )")
nom_routes, rob_routes = route_flows(f_nom), route_flows(f_rob)
for r in rob_routes:
    print("  flow", r, " robust", round(rob_routes[r], 3), " nominal", round(nom_routes[r], 3))

# STEP 2(c): Print duals and link flows to compare robust vs nominal solution
for k in CORRIDORS:
    print("  robust reserve dual", NAME[k], round(R["res"][k].Pi, 4))
print("  agreement duals robust: north", R["north"].Pi, " inter", R["inter"].Pi)
print("  corridor links (link, d, nominal flow, robust flow):")
for t in CORRIDORS + ["shared_interconnector"]:
    for a in arcs_of(t):
        if f_nom[a] > 1e-6 or f_rob[a] > 1e-6:
            print("      ", data.loc[a, "link_id"], round(d[a], 4), round(f_nom[a], 2), round(f_rob[a], 2))


# STEP 2(d): Compute worst-case losses over Lambda(3) and check reserves
print("\nSTEP 2(d)  worst-case loss over Lambda(3)")
for plan, f in [("nominal", f_nom), ("robust", f_rob)]:
    for k in CORRIDORS:
        nominal, extra = worst_case_loss(f, k, 3)
        status = "EXCEEDED" if nominal + extra > RESERVE[k] + 1e-6 else "ok"
        print(f"  {plan:8s} {NAME[k]:8s} nominal {nominal:.4f} + extra {extra:.4f} = {nominal + extra:.4f}"
              f"  (reserve {RESERVE[k]})  {status}")


# STEP 3: Numerical study for Gamma between 0 and 8
print("\nSTEP 3")

# Make an map called results
os.makedirs("results", exist_ok=True)

# Solve robust problem across grid of Gamma values
rows = []
for g in np.arange(0, 8.0001, 0.05):
    S = solve(gamma=g)
    if S["model"].Status == GRB.OPTIMAL:        
        fl = route_flows({a: S["f"][a].X for a in arcs})
        rows.append([g, True, S["model"].ObjVal] + list(fl.values()))
    else:                                       
        rows.append([g, False, np.nan, np.nan, np.nan, np.nan, np.nan])
study = pd.DataFrame(rows, columns=["gamma", "feasible", "cost", "North", "Central", "South", "Interconnector"])
study.to_csv("results/gamma_study.csv", index=False)  
print(study[study["gamma"].round(2).isin(np.arange(0, 8.01, 0.5).round(2))].round(3).to_string(index=False))

# Check binding duals just before the problem becomes infeasible (Gamma = 6.05)
S = solve(gamma=6.05)
print("  duals at Gamma 6.05 : Central reserve", round(S["res"]["central_export"].Pi, 3),
      " interconnector", round(S["inter"].Pi, 3))

# Split feasible and infeasible solutions
feas = study[study["feasible"]]
infeas = study[~study["feasible"]]

# STEP 3(a): Plot optimal total cost against Gamma
plt.figure(figsize=(7, 4))
plt.plot(feas["gamma"], feas["cost"], color="#257de0", lw=2, label="optimal robust cost")
plt.axhline(cost_nom, color="#9c9c9c", lw=1, ls="--", label="nominal cost")
plt.axvspan(6.05, 8, color="#d9d9d9", alpha=0.6, label=f"infeasible (Γ > 6.05)")
plt.plot(infeas["gamma"], [cost_nom - 60] * len(infeas), "x", color="#6b6b6b", ms=4)
plt.xlabel("budget of uncertainty Γ")
plt.ylabel("optimal total cost (€)")
plt.xlim(0, 8)
plt.title("Optimal total cost of the robust problem against Γ")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("results/fig_cost_vs_gamma.png", dpi=200)

# STEP 3(b): Plot total flow per corridor and interconnector against Gamma
plt.figure(figsize=(7, 4))
colors = {"North": "#257de0", "Central": "#f47230", "South": "#00b894", "Interconnector": "#f2a600"}
for r, c in colors.items():
    plt.plot(feas["gamma"], feas[r], color=c, lw=2, label=r)
    plt.axhline(nom_routes[r], color=c, lw=1, ls=":")
plt.axvspan(6.05, 8, color="#d9d9d9", alpha=0.6, label="infeasible")
plt.xlabel("budget of uncertainty Γ")
plt.ylabel("total flow (MWh)")
plt.xlim(0, 8)
plt.title("Flow per corridor against Γ (dotted: nominal solution)")
plt.legend(frameon=False, loc="center right")
plt.tight_layout()
plt.savefig("results/fig_flows_vs_gamma.png", dpi=200)
print("plots saved")