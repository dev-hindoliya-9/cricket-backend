import json
import pickle
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
    META = json.load(f)

with open(BASE_DIR / "prematch_model.pkl", "rb") as f:
    PREMATCH_MODEL = pickle.load(f)

with open(BASE_DIR / "first_innings_model.pkl", "rb") as f:
    FIRST_INN_MODEL = pickle.load(f)

with open(BASE_DIR / "cricket_model.pkl", "rb") as f:
    CHASE_MODEL = pickle.load(f)

LEAGUES = META["leagues"]
PM_FEATS = META["features"]["prematch"]
F1_FEATS = META["features"]["first_innings"]
F2_FEATS = META["features"]["chase"]
TEAM_LOOKUP = META["team_lookup"]
CITY_LOOKUP = META["city_lookup"]
MAE_BY_PHASE = META.get("mae_by_phase", {"ov_1_6": 21.3, "ov_7_12": 16.5, "ov_13_20": 11.0})

app = FastAPI(title="AI Cricket Predictor API v3", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- HELPERS --------------------
def resolve_gender(league: str, is_women: int) -> int:
    lg = (league or "").strip().upper()
    if lg in ("WPL", "WBBL"):
        return 1
    return 1 if int(is_women or 0) == 1 else 0


def resolve_league(league: str) -> str:
    lg = (league or "T20I").strip().upper()
    return lg if lg in LEAGUES else "OTHER"


def resolve_team(raw: str) -> tuple[str, bool]:
    clean = (raw or "").strip()
    hit = TEAM_LOOKUP.get(clean.lower())
    return (hit, True) if hit else (clean, False)


def resolve_city(raw: str) -> tuple[str, bool]:
    clean = (raw or "").strip()
    hit = CITY_LOOKUP.get(clean.lower())
    return (hit, True) if hit else (clean, False)


def parse_overs(overs_val: float) -> tuple[int, str]:
    """Converts cricket overs (e.g. 5.6 -> 6.0 / 36 balls, 18.6 -> 19.0 / 114 balls)."""
    if overs_val is None or overs_val < 0:
        return 0, "0.0"
    whole = int(overs_val)
    balls = int(round((overs_val - whole) * 10))
    if balls >= 6:
        whole += balls // 6
        balls = balls % 6
    total_balls = min(120, max(0, whole * 6 + balls))
    norm_str = f"{total_balls // 6}.{total_balls % 6}"
    return total_balls, norm_str


def get_stats(team_a: str, team_b: str, city: str, league: str, is_women: int):
    g = resolve_gender(league, is_women)
    lg = resolve_league(league)
    ta, ta_ok = resolve_team(team_a)
    tb, tb_ok = resolve_team(team_b)
    ct, ct_ok = resolve_city(city)

    g_key = "women" if g == 1 else "men"
    g_avg = float(META["globals"][g_key]["avg_score"])
    g_ch = float(META["globals"][g_key]["chase_pct"])
    elo_def = float(META["globals"]["elo_default"])
    form_def = float(META["globals"]["form_default"])

    e_a = float(META["elo"].get(f"{ta}|{g}", elo_def))
    e_b = float(META["elo"].get(f"{tb}|{g}", elo_def))
    f_a = float(META["team_form"].get(f"{ta}|{g}", form_def))
    f_b = float(META["team_form"].get(f"{tb}|{g}", form_def))
    v_avg = float(META["venue_avg_score"].get(f"{ct.lower()}|{g}", g_avg))
    v_ch = float(META["venue_chase_pct"].get(f"{ct.lower()}|{g}", g_ch))

    warnings = []
    if not ta_ok:
        warnings.append(f"Team '{team_a}' dataset mein nahi mili (default Elo 1500 use hua).")
    if not tb_ok:
        warnings.append(f"Team '{team_b}' dataset mein nahi mili (default Elo 1500 use hua).")
    if not ct_ok:
        warnings.append(f"City '{city}' dataset mein nahi mili (global avg score {g_avg:.0f} use hua).")

    return {
        "g": g, "lg": lg,
        "ta": ta, "tb": tb, "ct": ct,
        "e_a": e_a, "e_b": e_b, "f_a": f_a, "f_b": f_b,
        "v_avg": v_avg, "v_ch": v_ch,
        "warnings": warnings,
    }


def add_league_flags(row: dict, lg: str) -> dict:
    for item in LEAGUES:
        row[f"lg_{item}"] = 1.0 if item == lg else 0.0
    return row


def decision_badge(prob_pct: float) -> str:
    if prob_pct >= 80.0 or prob_pct <= 20.0:
        return "HIGH CONFIDENCE"
    if 40.0 < prob_pct < 60.0:
        return "WAIT / COIN-FLIP"
    return "TRADEABLE ZONE"


def dynamic_mae(balls_bowled: int) -> float:
    if balls_bowled <= 36:
        return float(MAE_BY_PHASE.get("ov_1_6", 21.3))
    if balls_bowled <= 72:
        return float(MAE_BY_PHASE.get("ov_7_12", 16.5))
    return float(MAE_BY_PHASE.get("ov_13_20", 11.0))


# -------------------- SCHEMAS --------------------
class PreMatchReq(BaseModel):
    team1: str
    team2: str
    city: str
    toss_winner: str
    toss_decision: str = "field"
    league: str = "T20I"
    is_women: int = 0


class FirstInnReq(BaseModel):
    batting_team: str
    bowling_team: str
    city: str
    current_score: int = Field(..., ge=0)
    overs: float = Field(..., ge=0.0, le=20.0)
    wickets_out: int = Field(..., ge=0, le=10)
    league: str = "T20I"
    is_women: int = 0
    runs_last_12: Optional[float] = Field(default=None, ge=0)
    runs_last_18: Optional[float] = Field(default=None, ge=0)
    wkts_last_12: Optional[float] = Field(default=None, ge=0, le=10)


class ChaseReq(BaseModel):
    batting_team: str
    bowling_team: str
    city: str
    target_runs: int = Field(..., ge=1)
    current_score: int = Field(..., ge=0)
    overs: float = Field(..., ge=0.0, le=20.0)
    wickets_out: int = Field(..., ge=0, le=10)
    league: str = "T20I"
    is_women: int = 0
    runs_last_12: Optional[float] = Field(default=None, ge=0)
    runs_last_18: Optional[float] = Field(default=None, ge=0)
    wkts_last_12: Optional[float] = Field(default=None, ge=0, le=10)


# -------------------- ENDPOINTS --------------------
@app.get("/")
def health():
    return {"status": "ok", "version": "3.0.0", "versions": META.get("versions", {})}


@app.get("/meta")
def get_meta():
    return {
        "leagues": [lg for lg in LEAGUES if lg != "OTHER"],
        "teams_by_league": META.get("teams_by_league", {}),
        "cities_by_league": META.get("cities_by_league", {}),
        "mae_by_phase": MAE_BY_PHASE,
    }


@app.post("/predict/prematch")
def predict_prematch(req: PreMatchReq):
    ctx = get_stats(req.team1, req.team2, req.city, req.league, req.is_women)
    tw_canon, _ = resolve_team(req.toss_winner)
    td = "bat" if (req.toss_decision or "").strip().lower() == "bat" else "field"

    t1_won_toss = 1.0 if tw_canon.lower() == ctx["ta"].lower() else 0.0
    t1_bats_first = 1.0 if ((t1_won_toss == 1.0 and td == "bat") or (t1_won_toss == 0.0 and td == "field")) else 0.0

    row = add_league_flags({
        "is_women": float(ctx["g"]),
        "elo_t1": ctx["e_a"], "elo_t2": ctx["e_b"], "elo_diff": ctx["e_a"] - ctx["e_b"],
        "form_t1": ctx["f_a"], "form_t2": ctx["f_b"], "form_diff": ctx["f_a"] - ctx["f_b"],
        "t1_won_toss": t1_won_toss, "t1_bats_first": t1_bats_first,
        "venue_avg_score": ctx["v_avg"], "venue_chase_pct": ctx["v_ch"],
    }, ctx["lg"])

    df = pd.DataFrame([row])[PM_FEATS].astype(np.float64)
    probs = PREMATCH_MODEL.predict_proba(df)[0]
    t1_pct = round(float(probs[1]) * 100.0, 1)
    t2_pct = round(100.0 - t1_pct, 1)

    return {
        "team1": ctx["ta"], "team2": ctx["tb"], "city": ctx["ct"],
        "league": ctx["lg"], "is_women": ctx["g"],
        "team1_win_pct": t1_pct, "team2_win_pct": t2_pct,
        "elo_team1": round(ctx["e_a"], 1), "elo_team2": round(ctx["e_b"], 1),
        "venue_avg_score": round(ctx["v_avg"], 1),
        "venue_chase_pct": round(ctx["v_ch"] * 100.0, 1),
        "badge": decision_badge(t1_pct),
        "warnings": ctx["warnings"],
    }


@app.post("/predict/first-innings")
def predict_first_innings(req: FirstInnReq):
    ctx = get_stats(req.batting_team, req.bowling_team, req.city, req.league, req.is_women)
    balls_bowled, norm_overs = parse_overs(req.overs)
    balls_left = max(0, 120 - balls_bowled)
    wickets_left = max(0, 10 - req.wickets_out)
    warnings = list(ctx["warnings"])

    if balls_bowled == 0 or wickets_left == 0 or balls_left == 0:
        proj = int(round(ctx["v_avg"] if balls_bowled == 0 else req.current_score))
        err = 0 if balls_bowled >= 120 or wickets_left == 0 else int(round(dynamic_mae(0)))
        if balls_bowled == 0:
            warnings.append("0.0 overs par venue par score dikhaya gaya hai.")
        return {
            "batting_team": ctx["ta"], "bowling_team": ctx["tb"], "city": ctx["ct"],
            "league": ctx["lg"], "is_women": ctx["g"], "normalized_overs": norm_overs,
            "projected_score": proj, "range_low": max(req.current_score, proj - err),
            "range_high": proj + err, "error_margin": err,
            "crr": 0.0, "venue_avg_score": round(ctx["v_avg"], 1),
            "warnings": warnings,
        }

    crr = (req.current_score * 6.0) / balls_bowled
    r12 = float(req.runs_last_12) if req.runs_last_12 is not None else crr * (min(12, balls_bowled) / 6.0)
    r18 = float(req.runs_last_18) if req.runs_last_18 is not None else crr * (min(18, balls_bowled) / 6.0)
    w12 = float(req.wkts_last_12) if req.wkts_last_12 is not None else (float(req.wickets_out) if balls_bowled <= 12 else 0.0)

    row = add_league_flags({
        "is_women": float(ctx["g"]),
        "current_score": float(req.current_score),
        "balls_bowled": float(balls_bowled),
        "balls_left": float(balls_left),
        "wickets_left": float(wickets_left),
        "crr": crr,
        "runs_last_12": r12, "runs_last_18": r18, "wkts_last_12": w12,
        "resources_ratio": (balls_left * wickets_left) / 1200.0,
        "elo_bat": ctx["e_a"], "elo_bowl": ctx["e_b"], "elo_diff": ctx["e_a"] - ctx["e_b"],
        "form_bat": ctx["f_a"], "form_bowl": ctx["f_b"],
        "venue_avg_score": ctx["v_avg"],
    }, ctx["lg"])

    df = pd.DataFrame([row])[F1_FEATS].astype(np.float64)
    proj = max(req.current_score, int(round(float(FIRST_INN_MODEL.predict(df)[0]))))
    err = int(round(dynamic_mae(balls_bowled)))

    return {
        "batting_team": ctx["ta"], "bowling_team": ctx["tb"], "city": ctx["ct"],
        "league": ctx["lg"], "is_women": ctx["g"], "normalized_overs": norm_overs,
        "projected_score": proj,
        "range_low": max(req.current_score, proj - err),
        "range_high": proj + err,
        "error_margin": err,
        "crr": round(crr, 2),
        "venue_avg_score": round(ctx["v_avg"], 1),
        "warnings": warnings,
    }


@app.post("/predict/chase")
def predict_chase(req: ChaseReq):
    ctx = get_stats(req.batting_team, req.bowling_team, req.city, req.league, req.is_women)
    balls_bowled, norm_overs = parse_overs(req.overs)
    balls_left = max(0, 120 - balls_bowled)
    runs_left = max(0, req.target_runs - req.current_score)
    wickets_left = max(0, 10 - req.wickets_out)
    warnings = list(ctx["warnings"])

    if req.lg if False else (ctx["lg"] in ("BBL", "WBBL") and 60 <= balls_bowled <= 108):
        warnings.append("BBL/WBBL note: agar Power Surge active hai toh 2-over surging advantage manually factor karein.")

    # Instant terminal states
    if runs_left == 0:
        return {
            "batting_team": ctx["ta"], "bowling_team": ctx["tb"], "city": ctx["ct"],
            "league": ctx["lg"], "is_women": ctx["g"], "normalized_overs": norm_overs,
            "batting_win_pct": 100.0, "bowling_win_pct": 0.0,
            "runs_left": 0, "balls_left": balls_left, "crr": 0.0, "rrr": 0.0,
            "badge": "HIGH CONFIDENCE", "warnings": warnings,
        }
    if wickets_left == 0 or (balls_left == 0 and runs_left > 0):
        return {
            "batting_team": ctx["ta"], "bowling_team": ctx["tb"], "city": ctx["ct"],
            "league": ctx["lg"], "is_women": ctx["g"], "normalized_overs": norm_overs,
            "batting_win_pct": 0.0, "bowling_win_pct": 100.0,
            "runs_left": runs_left, "balls_left": balls_left, "crr": 0.0, "rrr": 99.9,
            "badge": "HIGH CONFIDENCE", "warnings": warnings,
        }

    # 0/0 over bug fix: realistic neutral starting CRR instead of 0.00
    if balls_bowled == 0:
        crr = min(max(ctx["v_avg"] / 20.0, 5.5), 10.5)
        rrr = (runs_left * 6.0) / 120.0
        r12, r18, w12 = crr * 2.0, crr * 3.0, 0.0
        warnings.append("0.0 overs par pre-ball estimate hai — sabse bharosemand signal 6.0 overs ke baad milega.")
    else:
        crr = (req.current_score * 6.0) / balls_bowled
        rrr = (runs_left * 6.0) / max(1, balls_left)
        r12 = float(req.runs_last_12) if req.runs_last_12 is not None else crr * (min(12, balls_bowled) / 6.0)
        r18 = float(req.runs_last_18) if req.runs_last_18 is not None else crr * (min(18, balls_bowled) / 6.0)
        w12 = float(req.wkts_last_12) if req.wkts_last_12 is not None else (float(req.wickets_out) if balls_bowled <= 12 else 0.0)
        if req.wkts_last_12 is None and balls_bowled > 12 and req.wickets_out >= 3:
            warnings.append("Recent collapse ke liye 'Wkts Last 12 Balls' daalna better accuracy dega.")

    row = add_league_flags({
        "is_women": float(ctx["g"]),
        "runs_left": float(runs_left),
        "balls_left": float(max(1, balls_left)),
        "wickets_left": float(wickets_left),
        "target_runs": float(req.target_runs),
        "crr": crr, "rrr": rrr,
        "pressure_gap": rrr - crr,
        "resources_ratio": (max(1, balls_left) * wickets_left) / 1200.0,
        "runs_per_wkt_left": runs_left / max(1, wickets_left),
        "target_vs_venue": float(req.target_runs) - ctx["v_avg"],
        "runs_last_12": r12, "runs_last_18": r18, "wkts_last_12": w12,
        "elo_bat": ctx["e_a"], "elo_bowl": ctx["e_b"], "elo_diff": ctx["e_a"] - ctx["e_b"],
        "form_bat": ctx["f_a"], "form_bowl": ctx["f_b"],
        "venue_avg_score": ctx["v_avg"], "venue_chase_pct": ctx["v_ch"],
    }, ctx["lg"])

    df = pd.DataFrame([row])[F2_FEATS].astype(np.float64)
    p_bat = float(CHASE_MODEL.predict_proba(df)[0][1])
    bat_pct = round(p_bat * 100.0, 1)
    bowl_pct = round(100.0 - bat_pct, 1)

    return {
        "batting_team": ctx["ta"], "bowling_team": ctx["tb"], "city": ctx["ct"],
        "league": ctx["lg"], "is_women": ctx["g"], "normalized_overs": norm_overs,
        "batting_win_pct": bat_pct, "bowling_win_pct": bowl_pct,
        "runs_left": runs_left, "balls_left": balls_left,
        "crr": round(crr, 2), "rrr": round(rrr, 2),
        "elo_bat": round(ctx["e_a"], 1), "elo_bowl": round(ctx["e_b"], 1),
        "venue_avg_score": round(ctx["v_avg"], 1),
        "badge": decision_badge(bat_pct),
        "warnings": warnings,
    }


@app.get("/weather")
def live_dew_weather(city: str = Query(..., min_length=2)):
    """Free Open-Meteo API se live Temp, Dew Point gap, Wind & Dew Alert."""
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(city.strip())
            + "&count=1&format=json"
        )
        with urllib.request.urlopen(geo_url, timeout=6) as resp:
            geo = json.loads(resp.read().decode("utf-8"))
        if not geo.get("results"):
            raise HTTPException(status_code=404, detail=f"City '{city}' weather API mein nahi mili.")

        loc = geo["results"][0]
        lat, lon = loc["latitude"], loc["longitude"]
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,dew_point_2m,cloud_cover,wind_speed_10m,wind_gusts_10m"
            "&timezone=auto"
        )
        with urllib.request.urlopen(wx_url, timeout=6) as resp:
            wx = json.loads(resp.read().decode("utf-8"))["current"]

        temp = float(wx["temperature_2m"])
        dew_pt = float(wx["dew_point_2m"])
        hum = float(wx["relative_humidity_2m"])
        cloud = float(wx["cloud_cover"])
        wind = float(wx["wind_speed_10m"])
        gust = float(wx["wind_gusts_10m"])
        gap = round(temp - dew_pt, 1)

        if gap <= 3.0 and wind <= 12.0 and hum >= 75.0:
            dew_risk, note = "HIGH DEW ALERT", "Geeli ball — bowling grip mushkil, chasing advantage."
        elif gap <= 7.0 and cloud <= 45.0 and wind <= 18.0:
            dew_risk, note = "LIGHT DEW POSSIBLE", "Halki nami aa sakti hai, par heavy wet outfield kam."
        else:
            dew_risk, note = "LOW / DRY", "Outfield mostly dry rehne ka chance — grip normal."

        return {
            "city": loc.get("name", city),
            "temp_c": round(temp, 1),
            "dew_point_c": round(dew_pt, 1),
            "temp_dew_gap_c": gap,
            "humidity_pct": round(hum),
            "cloud_cover_pct": round(cloud),
            "wind_kmh": round(wind, 1),
            "gusts_kmh": round(gust, 1),
            "dew_risk": dew_risk,
            "note": note,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather fetch failed: {exc}")
