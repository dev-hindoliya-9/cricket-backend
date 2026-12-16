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

model = pickle.load(open("cricket_model.pkl", "rb"))

class MatchInput(BaseModel):
    batting_team: str
    bowling_team: str
    city: str
    target_runs: int
    current_score: int
    overs_completed: float
    wickets_fallen: int

@app.get("/")
def home():
    return {"status": "Cricket Predictor API is Live!"}

@app.post("/predict")
def predict_win(data: MatchInput):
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

    probs = model.predict_proba(input_df)[0]
    return {
        "batting_win_prob": round(float(probs[1]) * 100, 1),
        "bowling_win_prob": round(float(probs[0]) * 100, 1)
    }