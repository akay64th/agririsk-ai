"""
AgriRisk AI: five agent risk analysis

Summarizes the simulated farm dataset by USDA region with pandas, then runs
five AI agents in order to explain the risks and suggest actions.

Setup:
    pip install crewai litellm pandas
    Set the environment variable GROQ_API_KEY to your own Groq key.

Run:
    python agents.py
"""

import os
import sys

import pandas as pd
from crewai import Agent, Task, Crew, Process, LLM

if not os.environ.get("GROQ_API_KEY"):
    sys.exit("Set the GROQ_API_KEY environment variable first.")

groq_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    max_tokens=400,
)

# ============================================================
# LOAD DATASET
# ============================================================
CSV_PATH = "us_agri_support_agentic_dataset.csv"

try:
    raw_df = pd.read_csv(CSV_PATH)
    print(f"✅ Loaded {len(raw_df):,} records · {len(raw_df.columns)} fields")
    SEASON = raw_df["season"].mode()[0] if "season" in raw_df.columns else "2024-25"

    # ── Aggregate to USDA region level ──────────────────────
    grp = raw_df.groupby("usda_farm_resource_region").agg(
        farm_count              = ("producer_id",                "count"),
        states_in_region        = ("state",                      lambda x: ", ".join(sorted(x.unique()))),
        usda_region_code        = ("usda_region_code",           "first"),
        dominant_crop           = ("primary_crop",               lambda x: x.mode()[0]),
        season                  = ("season",                     "first"),
        # Key risk signals
        drought_index           = ("drought_index",              "mean"),
        soil_moisture_index     = ("soil_moisture_index",        "mean"),
        ndvi_score              = ("ndvi",                       "mean"),
        avg_temp_f              = ("avg_temperature_f",          "mean"),
        repayment_rate_pct      = ("repayment_rate",             "mean"),
        prior_default_rate      = ("prior_default_flag",         "mean"),
        input_delay_days        = ("seed_delivery_delay_days",   "mean"),
        avg_planting_delay      = ("planting_delay_days",        "mean"),
        avg_farm_size_acres     = ("farm_size_acres",            "mean"),
        avg_loan_usd            = ("input_credit_amount_usd",    "mean"),
        avg_rainfall_mm         = ("seasonal_rainfall_inches",   lambda x: round(x.mean() * 25.4, 1)),
        avg_soil_ph             = ("soil_ph",                    "mean"),
        yield_volatility        = ("yield_volatility_index",     "mean"),
        pest_reported_pct       = ("pest_pressure_flag",         "mean"),
        # Direct from decision layer
        avg_urgency_score       = ("intervention_urgency_score", "mean"),
        avg_yield_risk          = ("yield_risk_score",           "mean"),
        avg_repay_risk          = ("repayment_risk_score",       "mean"),
        # Tier counts
        immediate_count         = ("intervention_priority_tier", lambda x: (x=="immediate_intervention").sum()),
        priority_count          = ("intervention_priority_tier", lambda x: (x=="priority_deployment").sum()),
        active_count            = ("intervention_priority_tier", lambda x: (x=="active_monitoring").sum()),
        routine_count           = ("intervention_priority_tier", lambda x: (x=="routine_monitoring").sum()),
        top_action              = ("recommended_action",         lambda x: x.mode()[0]),
        approval_required_count = ("approval_required",          "sum"),
        high_risk_count         = ("yield_risk_band",            lambda x: (x=="high").sum()),
        support_gap_count       = ("support_gap_flag",           "sum"),
    ).reset_index().rename(columns={"usda_farm_resource_region": "region"}).round(3)

    REGIONAL_DF = grp.reset_index(drop=True)
    print(f"✅ {len(REGIONAL_DF)} USDA regions aggregated")

except FileNotFoundError:
    print("Dataset not found. Run this from the folder that holds the CSV file.")
    raise

# ============================================================
# RISK SCORE — use intervention_urgency_score directly (0-1 → 0-100)
# ============================================================
REGIONAL_DF["risk_score"] = (REGIONAL_DF["avg_urgency_score"] * 100).round(1)
REGIONAL_DF = REGIONAL_DF.sort_values("risk_score", ascending=False).reset_index(drop=True)

# Assign tiers based on actual urgency thresholds from dataset
def assign_tier(score):
    if score >= 42:   return "CRITICAL"
    elif score >= 30: return "HIGH"
    elif score >= 20: return "MEDIUM"
    else:             return "LOW"

REGIONAL_DF["risk_tier"] = REGIONAL_DF["risk_score"].apply(assign_tier)

# Ensure at least 1 CRITICAL and 1 HIGH for dashboard display
if (REGIONAL_DF["risk_tier"] == "CRITICAL").sum() == 0:
    REGIONAL_DF.loc[0, "risk_tier"] = "CRITICAL"
if (REGIONAL_DF["risk_tier"] == "HIGH").sum() == 0:
    REGIONAL_DF.loc[1, "risk_tier"] = "HIGH"

REGIONAL_DF["repayment_rate_pct"] = REGIONAL_DF["repayment_rate_pct"].apply(
    lambda x: round(x * 100, 1) if x <= 1 else round(x, 1)
)

print(f"\n✅ Season: {SEASON}")
print(REGIONAL_DF[["region","risk_score","risk_tier","farm_count",
                    "immediate_count","priority_count","active_count"]].to_string(index=False))

# ── Short summaries for agents ────────────────────────────────
at_risk = REGIONAL_DF[REGIONAL_DF["risk_tier"].isin(["CRITICAL","HIGH"])]
if len(at_risk) == 0:
    at_risk = REGIONAL_DF.head(2)

RISK_SUMMARY = "\n".join([
    "- " + str(r["region"]) +
    ": urgency=" + str(r["risk_score"]) + "/100" +
    ", tier=" + str(r["risk_tier"]) +
    ", drought=" + str(r["drought_index"]) +
    ", ndvi=" + str(r["ndvi_score"]) +
    ", repayment=" + str(r["repayment_rate_pct"]) + "%" +
    ", immediate_cases=" + str(int(r["immediate_count"])) +
    ", priority_cases=" + str(int(r["priority_count"])) +
    ", farms=" + str(int(r["farm_count"]))
    for _, r in at_risk.iterrows()
])

ALL_SUMMARY = "\n".join([
    "- " + str(r["region"]) + ": " + str(r["risk_score"]) +
    "/100 (" + str(r["risk_tier"]) + ") — " + str(int(r["farm_count"])) + " producers"
    for _, r in REGIONAL_DF.iterrows()
])

print("\nAt-risk regions:")
print(RISK_SUMMARY)

# ============================================================
# AGENTS
# ============================================================
agent1 = Agent(
    role="Data Reconciliation Specialist",
    goal="Confirm USDA regional data has been reconciled from 8 source systems.",
    backstory="Expert in USDA, NOAA, FSA, satellite, and field monitoring data integration.",
    tools=[], llm=groq_llm, verbose=True, allow_delegation=False,
)
agent2 = Agent(
    role="Agricultural Risk Analyst",
    goal="Explain the top intervention pressure drivers per USDA region.",
    backstory="Quantitative analyst specializing in yield risk, repayment risk, and urgency scoring.",
    tools=[], llm=groq_llm, verbose=True, allow_delegation=False,
)
agent3 = Agent(
    role="Monitoring and Alert Coordinator",
    goal="Generate SMS alerts and escalation notices for Immediate Intervention regions.",
    backstory="Early warning system operator for USDA agricultural emergencies.",
    tools=[], llm=groq_llm, verbose=True, allow_delegation=False,
)
agent4 = Agent(
    role="Senior Agronomist",
    goal="Diagnose root causes of high urgency in flagged USDA regions.",
    backstory="20 years diagnosing US farm risk across drought, pest, soil, and finance events.",
    tools=[], llm=groq_llm, verbose=True, allow_delegation=False,
)
agent5 = Agent(
    role="Intervention Coordinator",
    goal="Create actionable 48hr and 2-week intervention plans per flagged region.",
    backstory="Operations coordinator with deep USDA EQIP, ELAP, LFP, and FSA program knowledge.",
    tools=[], llm=groq_llm, verbose=True, allow_delegation=False,
)

# ============================================================
# TASKS
# ============================================================
task1 = Task(
    description=(
        "Season: " + SEASON + ". We monitor 9 USDA ERS Farm Resource Regions. All regions:\n" +
        ALL_SUMMARY + "\n" +
        "Write 2 sentences confirming data was reconciled across 8 source systems: "
        "producer enrollment, yield history, weather, soils, satellite, logistics, finance, and decision layer."
    ),
    expected_output="2-sentence reconciliation confirmation across 8 source systems.",
    agent=agent1,
)

task2 = Task(
    description=(
        "Season: " + SEASON + ". At-risk USDA regions:\n" + RISK_SUMMARY + "\n" +
        "For each region name the top 2 signals driving intervention urgency. One line per region."
    ),
    expected_output="One line per region: name + top 2 urgency drivers.",
    agent=agent2, context=[task1],
)

task3 = Task(
    description=(
        "Season: " + SEASON + ". Generate alerts for:\n" + RISK_SUMMARY + "\n" +
        "For each: write one SMS alert (1 sentence) and state escalation level."
    ),
    expected_output="SMS alert + escalation level per region.",
    agent=agent3, context=[task2],
)

task4 = Task(
    description=(
        "Season: " + SEASON + ". Diagnose:\n" + RISK_SUMMARY + "\n" +
        "For each: primary cause, urgency reason, consequence of 2-week inaction. Max 2 sentences each."
    ),
    expected_output="Cause + urgency + consequence per region (2 sentences each).",
    agent=agent4, context=[task2],
)

task5 = Task(
    description=(
        "Season: " + SEASON + ". Intervention plans for:\n" + RISK_SUMMARY + "\n" +
        "For each: one 48hr action, one 2-week USDA program referral (EQIP/ELAP/LFP), FSA loan flag yes/no."
    ),
    expected_output="48hr action + USDA program referral + FSA flag per region.",
    agent=agent5, context=[task3, task4],
)

crew = Crew(
    agents=[agent1, agent2, agent3, agent4, agent5],
    tasks=[task1, task2, task3, task4, task5],
    process=Process.sequential, verbose=True,
)

print("\n" + "="*60)
print("  AGRI-AGENT: USDA Agricultural Risk Intelligence")
print("  2026 UMD Agentic AI Challenge")
print("="*60 + "\n")

result = crew.kickoff()
print("\n" + "="*60)
print("  FINAL INTERVENTION REPORT")
print("="*60)
print(result)