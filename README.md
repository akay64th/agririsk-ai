# AgriRisk AI

A prototype that finds which US farm regions need help first, explains why, and suggests what to do next.

Built in April 2026 as a team project for the UMD Agentic AI Challenge at the University of Maryland. I wrote the prototype and the dashboard.

> **The data is simulated.** The state, county, and USDA region names are real places, but the farm records were generated for this project. Do not use the results to make decisions about real farms.

![AgriRisk AI dashboard](dashboard.png)

## What it does

1. **Summarizes the data.** pandas groups 6,500 simulated farm records with 78 fields into 9 USDA farm resource regions. It covers drought, soil, crop health, delivery delays, loans, and repayment.
2. **Ranks the regions.** Each region gets a score from 0 to 100, which is the average urgency score of its farms.
3. **Explains the results.** Five AI agents run in order: data reconciliation, risk analysis, alerts, diagnosis, and intervention planning.
4. **Shows it in a dashboard.** You can compare regions, see the suggested actions, and look at the most urgent farms in each region.

## Results for the 2024-25 season

| Region | Farms | Score | Level |
|---|---:|---:|---|
| Basin and Range | 650 | 42.6 | Critical |
| Northern Great Plains | 350 | 38.6 | High |
| Prairie Gateway | 850 | 38.4 | High |
| Fruitful Rim | 500 | 32.3 | High |
| Southern Seaboard | 800 | 31.1 | High |
| Heartland | 1,350 | 30.3 | High |
| Eastern Uplands | 700 | 30.2 | High |
| Mississippi Portal | 400 | 29.8 | Medium |
| Northern Crescent | 900 | 29.5 | Medium |

Levels: Critical is 42 or more, High is 30 or more, Medium is 20 or more, and Low is below 20.

In this dataset, the three highest scoring regions also have the worst average drought and the lowest average loan repayment rates.

## Run the dashboard

You need Python 3.10 or newer.

```
git clone https://github.com/akay64th/agririsk-ai.git
cd agririsk-ai
pip install -r requirements.txt
streamlit run dashboard.py
```

The dashboard does not need an API key.

## Run the AI agents

The agents use Llama 3.3 through Groq, so you need your own Groq API key. Never save the key in the code.

```
pip install crewai litellm pandas
export GROQ_API_KEY=your_key_here
python agents.py
```

On Windows, use `set GROQ_API_KEY=your_key_here` instead of `export`.

## Files

| File | Purpose |
|---|---|
| `dashboard.py` | The Streamlit dashboard |
| `agents.py` | The regional summary and the five AI agents |
| `us_agri_support_agentic_dataset.csv` | The simulated dataset |
| `requirements.txt` | Packages for the dashboard |

## Limits

* The urgency scores come with the simulated dataset. This project averages and ranks them, and does not predict them with a trained model.
* If no region reaches the Critical or High level, the code still labels one region at that level so the demo has an example.
* The agents write their explanations with a language model, so a person should check them.

## Next steps

* Replace the simulated records with public USDA data.
* Test whether the scores match real crop losses and loan defaults.

## Tools

Python, pandas, Streamlit, Plotly, CrewAI, Groq
