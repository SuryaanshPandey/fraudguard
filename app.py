"""
FraudGuard — Deploy version
Runs on Render.com (free tier).
The transaction generator runs as a background thread — no separate process needed.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import os, random, time, threading
from datetime import datetime, timezone
from contextlib import asynccontextmanager

# ── In-memory store (Render free tier has ephemeral disk) ──────────
# We keep everything in memory so the dashboard always works even
# if the filesystem resets between requests.
transactions_store: list[dict] = []
store_lock = threading.Lock()

# ── Feature columns ────────────────────────────────────────────────
FEATURE_COLS = ["amount", "time_of_day", "is_new_device", "velocity_1min", "velocity_5min"]

# ── Train Isolation Forest ─────────────────────────────────────────
np.random.seed(42)

normal_data = np.column_stack([
    np.random.lognormal(mean=7, sigma=1.2, size=2000),
    np.random.randint(6, 23, size=2000),
    np.random.choice([0, 1], size=2000, p=[0.85, 0.15]),
    np.random.randint(1, 4, size=2000),
    np.random.randint(1, 6, size=2000),
])
fraud_data = np.column_stack([
    np.random.randint(30000, 80000, size=200),
    np.random.choice([0, 1, 2, 23], size=200),
    np.ones(200),
    np.random.randint(4, 10, size=200),
    np.random.randint(8, 20, size=200),
])
train_data   = np.vstack([normal_data, fraud_data])
scaler       = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
model        = IsolationForest(n_estimators=200, contamination=0.09,
                                max_samples="auto", random_state=42)
model.fit(train_scaled)
train_scores    = model.decision_function(train_scaled)
FRAUD_THRESHOLD = float(np.percentile(train_scores, 10))

# ── Generator constants ────────────────────────────────────────────
LOCATIONS  = ["Delhi","Mumbai","Bangalore","Kolkata","Hyderabad",
               "Chennai","Pune","Jaipur","Ahmedabad","Surat","Lucknow","Chandigarh"]
MERCHANTS  = ["Swiggy","Amazon","BigBasket","MakeMyTrip","Myntra","IRCTC",
               "Zomato","Flipkart","PhonePe","Paytm","Ola","Uber",
               "BookMyShow","Nykaa","Grofers","Dunzo"]
CATEGORIES = {"Swiggy":"Food","Zomato":"Food","Amazon":"Shopping","Flipkart":"Shopping",
               "Myntra":"Shopping","Nykaa":"Shopping","BigBasket":"Grocery",
               "Grofers":"Grocery","Dunzo":"Grocery","MakeMyTrip":"Travel",
               "IRCTC":"Travel","Ola":"Travel","Uber":"Travel",
               "PhonePe":"Finance","Paytm":"Finance","BookMyShow":"Entertainment"}

# ── Helpers ────────────────────────────────────────────────────────
def compute_shap(features_raw: dict) -> dict:
    means = {"amount":3000,"time_of_day":14,"is_new_device":0.15,
             "velocity_1min":2,"velocity_5min":3}
    base  = float(model.decision_function(
        scaler.transform(np.array([[features_raw[f] for f in FEATURE_COLS]])))[0])
    out   = {}
    for feat in FEATURE_COLS:
        p = {**features_raw, feat: means[feat]}
        s = float(model.decision_function(
            scaler.transform(np.array([[p[f] for f in FEATURE_COLS]])))[0])
        out[feat] = round(base - s, 4)
    return out

def build_explanation(tx: dict) -> list[str]:
    r = []
    if tx["amount"] > 20000:        r.append(f"High amount Rs{int(tx['amount']):,}")
    if tx["is_new_device"] == 1:    r.append("Unrecognised device")
    if tx["velocity_1min"] > 3:     r.append(f"{tx['velocity_1min']} tx in 1 min")
    if tx["velocity_5min"] > 7:     r.append(f"{tx['velocity_5min']} tx in 5 min")
    if tx["time_of_day"] < 5 or tx["time_of_day"] > 22:
                                    r.append(f"Unusual hour {tx['time_of_day']}:00")
    return r or ["Minor anomaly"]

def score_tx(features_raw: dict):
    vec   = np.array([[features_raw[f] for f in FEATURE_COLS]])
    score = float(model.decision_function(scaler.transform(vec))[0])
    fraud = bool(score < FRAUD_THRESHOLD)
    level = "FRAUD" if fraud else ("HIGH" if score < FRAUD_THRESHOLD + 0.1 else "NORMAL")
    return score, fraud, level

# ── Background transaction generator ──────────────────────────────
def _generator_loop():
    """Runs forever in a daemon thread, generating synthetic UPI transactions."""
    time.sleep(3)  # let uvicorn finish starting up
    print("[generator] started")
    while True:
        try:
            merchant  = random.choice(MERCHANTS)
            is_fraud  = random.random() < 0.10
            pattern   = random.choice(["high_value","velocity_burst","new_device_night","combined"])

            tx = {
                "transaction_id":    "TX" + str(random.randint(10000, 99999)),
                "user_id":           random.randint(1000, 5000),
                "amount":            round(random.lognormvariate(6.5, 1.0)),
                "merchant":          merchant,
                "merchant_category": CATEGORIES.get(merchant, "Other"),
                "location":          random.choice(LOCATIONS),
                "time_of_day":       random.randint(7, 22),
                "is_new_device":     1 if random.random() < 0.12 else 0,
                "velocity_1min":     random.randint(1, 3),
                "velocity_5min":     random.randint(1, 5),
            }

            if is_fraud:
                if pattern == "high_value":
                    tx["amount"] = random.randint(35000, 90000)
                elif pattern == "velocity_burst":
                    tx["velocity_1min"] = random.randint(5, 10)
                    tx["velocity_5min"] = random.randint(10, 20)
                elif pattern == "new_device_night":
                    tx["is_new_device"] = 1
                    tx["time_of_day"]   = random.choice([0, 1, 2, 3, 23])
                else:
                    tx["amount"]        = random.randint(25000, 75000)
                    tx["is_new_device"] = 1
                    tx["velocity_1min"] = random.randint(4, 8)
                    tx["velocity_5min"] = random.randint(8, 16)
                    tx["time_of_day"]   = random.choice([0, 1, 2, 3, 23])

            features = {k: tx[k] for k in FEATURE_COLS}
            score, fraud, level = score_tx(features)
            explanation = build_explanation(tx)

            row = {**tx,
                   "risk_score":  round(score, 4),
                   "fraud_flag":  1 if fraud else 0,
                   "explanation": "~~".join(explanation),
                   "timestamp":   datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

            with store_lock:
                transactions_store.append(row)
                # Keep last 5000 in memory
                if len(transactions_store) > 5000:
                    transactions_store.pop(0)

        except Exception as e:
            print(f"[generator] error: {e}")

        time.sleep(0.3)   # ~3 tx/sec


# ── Startup: launch generator thread ──────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    t = threading.Thread(target=_generator_loop, daemon=True)
    t.start()
    yield

app = FastAPI(title="FraudGuard API", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


# ── Request schema (for manual /analyze calls) ─────────────────────
class Transaction(BaseModel):
    transaction_id:    str
    user_id:           int
    amount:            float
    device_id:         str = "unknown"
    location:          str = "Unknown"
    merchant:          str = "Unknown"
    merchant_category: str = "Other"
    time_of_day:       int
    is_new_device:     int
    velocity_1min:     int
    velocity_5min:     int


# ── /analyze  (still works for SHAP lookups from dashboard) ────────
@app.post("/analyze")
def analyze_transaction(tx: Transaction):
    features_raw = {k: getattr(tx, k) for k in FEATURE_COLS}
    score, fraud, level = score_tx(features_raw)
    return {
        "fraud":       fraud,
        "risk_score":  round(score, 4),
        "risk_level":  level,
        "explanation": build_explanation(tx.model_dump()),
        "shap_values": {k: float(v) for k, v in compute_shap(features_raw).items()},
    }


# ── /stats ─────────────────────────────────────────────────────────
@app.get("/stats")
def get_stats():
    with store_lock:
        snap = list(transactions_store)
    if not snap:
        return {"total":0,"fraud_count":0,"fraud_rate":0,
                "avg_risk_score":0,"highest_amount":0}
    total       = len(snap)
    fraud_count = sum(r["fraud_flag"] for r in snap)
    scores      = [r["risk_score"] for r in snap]
    amounts     = [r["amount"]     for r in snap]
    return {
        "total":          total,
        "fraud_count":    fraud_count,
        "fraud_rate":     round(fraud_count / total * 100, 2),
        "avg_risk_score": round(sum(scores) / total, 4),
        "highest_amount": max(amounts),
    }


# ── /transactions ──────────────────────────────────────────────────
@app.get("/transactions")
def get_transactions(limit: int = 50, after: int = 0):
    with store_lock:
        snap = list(transactions_store)
    return snap[after: after + limit]


# ── /health ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    with store_lock:
        count = len(transactions_store)
    return {"ok": True, "transactions": count}


# ── /reset ─────────────────────────────────────────────────────────
@app.post("/reset")
def reset():
    with store_lock:
        transactions_store.clear()
    return {"ok": True}