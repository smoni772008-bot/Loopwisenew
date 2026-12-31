"""LoopWise: ward-wise waste forecast and circular action planner.
Run:  pip install streamlit pandas numpy scikit-learn
      streamlit run app.py
All data, costs and prices below are SIMULATED for demonstration."""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

# name: (population, wet share, dry share)
WARDS = {"Market": (40000, .65, .22), "Office area": (25000, .35, .50),
         "Old town": (55000, .55, .28), "New suburb": (30000, .50, .35)}
FEATURES = ["ward_id", "population", "month", "weekday", "temp", "rain", "festival"]
# name: (waste type, cost in lakh rupees, tonnes/day it can handle)
COMPOST = [("No compost unit", "wet", 0, 0), ("Small compost unit", "wet", 4, 3),
           ("Large compost unit", "wet", 9, 8)]
RECYCLE = [("No recycling centre", "dry", 0, 0), ("Recycling centre", "dry", 5, 3),
           ("Recovery facility", "dry", 11, 7)]
CAPTURE = 0.7                        # assumed share of a waste type people segregate
VALUE = {"wet": 1500, "dry": 6000}   # assumed rupees earned per tonne

def make_data(days=730, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2025-01-01", periods=days):
        temp = 28 + 6*np.sin((d.dayofyear-60)/365*2*np.pi) + rng.normal(0, 2)
        rain = int(rng.random() < (.55 if d.month in (6, 7, 8, 9) else .08))
        fest = int(d.month in (10, 11) and rng.random() < .15)
        for i, (ward, (pop, _, _)) in enumerate(WARDS.items()):
            tonnes = pop*0.00045 * (1 + .30*fest + .08*rain + .10*(d.weekday() >= 5))
            rows.append([d, ward, i, pop, d.month, d.weekday(), temp, rain, fest,
                         tonnes*rng.normal(1, .05)])
    return pd.DataFrame(rows, columns=["date", "ward"] + FEATURES[:1] +
                        FEATURES[1:] + ["tonnes"])

def train(df):
    cut = df.date.max() - pd.Timedelta(days=90)   # test on the last 90 days
    old, new = df[df.date <= cut], df[df.date > cut]
    models = {"Linear (Ridge)": Ridge(),
              "Random Forest": RandomForestRegressor(200, min_samples_leaf=3, random_state=1),
              "Gradient Boosting": HistGradientBoostingRegressor(random_state=1)}
    scores = []
    for name, m in models.items():
        pred = m.fit(old[FEATURES], old.tonnes).predict(new[FEATURES])
        scores.append({"Model": name, "MAE (t)": mean_absolute_error(new.tonnes, pred),
                       "R²": r2_score(new.tonnes, pred)})
    scores = pd.DataFrame(scores).sort_values("MAE (t)")
    best = models[scores.iloc[0].Model]
    # second model estimates a high-side value (90th percentile)
    upper = HistGradientBoostingRegressor(loss="quantile", quantile=0.9,
                                          random_state=1).fit(old[FEATURES], old.tonnes)
    return best, upper, scores

def forecast(model, month, weekday, temp, rain, festival):
    X = pd.DataFrame([[i, v[0], month, weekday, temp, rain, festival]
                      for i, v in enumerate(WARDS.values())], columns=FEATURES)
    return dict(zip(WARDS, model.predict(X)))

def optimise(waste, budget):
    """Best actions within budget (lakh): keeps the most tonnes out of landfill."""
    best = {0: (0.0, [])}            # spent -> (tonnes diverted, plan)
    for ward, total in waste.items():
        share = {"wet": WARDS[ward][1], "dry": WARDS[ward][2]}
        new = {}
        for spent, (saved, plan) in best.items():
            for combo in itertools.product(COMPOST, RECYCLE):
                cost = spent + sum(a[2] for a in combo)
                if cost > budget:
                    continue
                got = {kind: min(cap, total*share[kind]*CAPTURE)
                       for _, kind, _, cap in combo}
                gain = saved + sum(got.values())
                if cost not in new or gain > new[cost][0]:
                    row = {"Ward": ward, "Waste (t/day)": round(float(total), 1),
                           "Compost": combo[0][0], "Recycling": combo[1][0],
                           "Cost (lakh)": combo[0][2] + combo[1][2],
                           "Diverted (t/day)": round(float(sum(got.values())), 1),
                           "Loop score": round(float(100*sum(got.values())/total)),
                           "Value (Rs/day)": round(float(sum(VALUE[k]*v for k, v in got.items())))}
                    new[cost] = (gain, plan + [row])
        best = new
    cost = max(best, key=lambda c: (best[c][0], -c))
    return pd.DataFrame(best[cost][1]), cost

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def sidebar(st):
    """Collect the planning inputs from the user."""
    s = st.sidebar
    s.header("Planning inputs")
    budget = s.slider("Budget (lakh rupees)", 0, 80, 30)
    month = MONTHS.index(s.selectbox("Month", MONTHS, index=9)) + 1
    day = DAYS.index(s.selectbox("Day", DAYS))
    temp = s.slider("Temperature (°C)", 15, 45, 29)
    rain = int(s.checkbox("Rainy day"))
    fest = int(s.checkbox("Festival day"))
    safe = s.checkbox("Plan for a busy day (high estimate)")
    return budget, month, day, temp, rain, fest, safe


def forecast_table(model, upper, month, day, temp, rain, fest):
    """Per-ward forecast with the effect of rain and festival."""
    normal = forecast(model, month, day, temp, 0, 0)
    wet_day = forecast(model, month, day, temp, rain, 0)
    today = forecast(model, month, day, temp, rain, fest)
    high = forecast(upper, month, day, temp, rain, fest)
    rows = []
    for ward in WARDS:
        rows.append({
            "Ward": ward,
            "Ordinary (t)": round(float(normal[ward]), 1),
            "Rain effect (t)": round(float(wet_day[ward] - normal[ward]), 1),
            "Festival effect (t)": round(float(today[ward] - wet_day[ward]), 1),
            "Selected day (t)": round(float(today[ward]), 1),
            "High estimate (t)": round(float(max(high[ward], today[ward])), 1),
        })
    return pd.DataFrame(rows)


def budget_curve(waste):
    """Tonnes diverted at each budget level."""
    rows = []
    for budget in range(0, 81, 5):
        plan, _ = optimise(waste, budget)
        rows.append({"Budget (lakh)": budget,
                     "Diverted (t/day)": plan["Diverted (t/day)"].sum()})
    return pd.DataFrame(rows).set_index("Budget (lakh)")


def yearly_forecast(model, day, temp):
    """Ordinary-day forecast for every month."""
    rows = [forecast(model, m, day, temp, 0, 0) for m in range(1, 13)]
    return pd.DataFrame(rows, index=pd.Index(range(1, 13), name="Month"))


def main():
    import streamlit as st
    st.set_page_config(page_title="LoopWise", page_icon="♻️", layout="wide")
    st.title("♻️ LoopWise: test before you spend")
    st.caption("Demo with simulated data, costs and prices.")

    # Train once and reuse the models on every screen refresh
    @st.cache_resource
    def load():
        data = make_data()
        return (data,) + train(data)

    data, model, upper, scores = load()
    budget, month, day, temp, rain, fest, safe = sidebar(st)

    table = forecast_table(model, upper, month, day, temp, rain, fest)
    source = upper if safe else model
    waste = forecast(source, month, day, temp, 0, 0)
    plan, spent = optimise(waste, budget)

    # Headline numbers
    total = sum(waste.values())
    diverted = plan["Diverted (t/day)"].sum()
    a, b, c, d = st.columns(4)
    a.metric("Planned waste", f"{total:.1f} t/day")
    b.metric("Kept out of landfill", f"{diverted:.1f} t/day")
    c.metric("Budget used", f"{spent} of {budget} lakh")
    d.metric("Recovery value", f"Rs {plan['Value (Rs/day)'].sum():,}/day")
    st.progress(min(float(diverted / total), 1.0),
                text=f"City loop score: {100 * diverted / total:.0f}/100")

    t1, t2, t3, t4 = st.tabs(["Forecast", "Action plan", "Insights", "Model"])

    with t1:
        st.bar_chart(table.set_index("Ward")[["Ordinary (t)", "Selected day (t)"]],
                     stack=False)
        st.dataframe(table, hide_index=True)
        for _, row in table.iterrows():
            if row["Selected day (t)"] > row["Ordinary (t)"] * 1.05:
                st.warning(f"{row['Ward']}: higher waste expected. "
                           "Arrange extra collection.")

    with t2:
        st.dataframe(plan, hide_index=True)
        st.bar_chart(plan.set_index("Ward")["Loop score"])
        st.download_button("Download plan (CSV)", plan.to_csv(index=False),
                           "loopwise_plan.csv", "text/csv")

    with t3:
        st.subheader("What more money buys")
        st.line_chart(budget_curve(waste))
        st.subheader("Waste forecast through the year")
        st.line_chart(yearly_forecast(model, day, temp))

    with t4:
        st.subheader("Model comparison on the last 90 simulated days")
        st.dataframe(scores.round(2), hide_index=True)
        st.subheader("Sample of the training data")
        st.dataframe(data.tail(20), hide_index=True)


if __name__ == "__main__":
    main()
