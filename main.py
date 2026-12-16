from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

chase_model = pickle.load(open("cricket_model.pkl", "rb"))
prematch_model = pickle.load(open("prematch_model.pkl", "rb"))
first_inn_model = pickle.load(open("first_innings_model.pkl", "rb"))

class PreMatchInput(BaseModel):
    team1: str
    team2: str
    city: str
    toss_winner: str
    toss_decision: str

class FirstInningsInput(BaseModel):
    batting_team: str
    bowling_team: str
    city: str
    current_score: int
    overs_completed: float
    wickets_fallen: int

class ChaseInput(BaseModel):
    batting_team: str
    bowling_team: str
    city: str
    target_runs: int
    current_score: int
    overs_completed: float
    wickets_fallen: int

@app.get("/")
def home():
    return {"status": "Cricket Predictor API (All 3 Modes) is Live!"}

@app.post("/predict-prematch")
def predict_prematch(data: PreMatchInput):
    input_df = pd.DataFrame([{
        "team1": data.team1,
        "team2": data.team2,
        "city": data.city,
        "toss_winner": data.toss_winner,
        "toss_decision": data.toss_decision
    }])
    probs = prematch_model.predict_proba(input_df)[0]
    return {
        "team1_win_prob": round(float(probs[1]) * 100, 1),
        "team2_win_prob": round(float(probs[0]) * 100, 1)
    }

@app.post("/predict-first-innings")
def predict_first_innings(data: FirstInningsInput):
    full_overs = int(data.overs_completed)
    balls = round((data.overs_completed - full_overs) * 10)
    balls_bowled = max(1, (full_overs * 6) + balls)
    balls_left = max(0, 120 - balls_bowled)
    wickets_left = max(0, 10 - data.wickets_fallen)
    crr = (data.current_score * 6) / balls_bowled

    input_df = pd.DataFrame([{
        "batting_team": data.batting_team,
        "bowling_team": data.bowling_team,
        "city": data.city,
        "current_score": data.current_score,
        "balls_bowled": balls_bowled,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "crr": crr
    }])
    pred_score = round(float(first_inn_model.predict(input_df)[0]))
    pred_score = max(data.current_score, pred_score)
    return {
        "projected_score": pred_score,
        "min_score": max(data.current_score, pred_score - 10),
        "max_score": pred_score + 10
    }

@app.post("/predict")
def predict_win(data: ChaseInput):
    runs_left = max(0, data.target_runs - data.current_score)
    full_overs = int(data.overs_completed)
    balls = round((data.overs_completed - full_overs) * 10)
    balls_bowled = max(1, (full_overs * 6) + balls)

    balls_left = max(1, 120 - balls_bowled)
    wickets_left = max(0, 10 - data.wickets_fallen)
    crr = (data.current_score * 6) / balls_bowled
    rrr = (runs_left * 6) / balls_left

    input_df = pd.DataFrame([{
        "batting_team": data.batting_team,
        "bowling_team": data.bowling_team,
        "city": data.city,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "target_runs": data.target_runs,
        "crr": crr,
        "rrr": rrr
    }])

    probs = chase_model.predict_proba(input_df)[0]
    return {
        "batting_win_prob": round(float(probs[1]) * 100, 1),
        "bowling_win_prob": round(float(probs[0]) * 100, 1)
    }
