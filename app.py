from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import random, time, threading
from datetime import datetime, timezone

# ── In-memory transaction store ────────────────────────────────────
store: list[dict] = []
lock  = threading.Lock()

# ── Feature columns ────────────────────────────────────────────────
COLS = ["amount", "time_of_day", "is_new_device", "velocity_1min", "velocity_5min"]

# ── Train model at import time ─────────────────────────────────────
np.random.seed(42)
normal = np.column_stack([
    np.random.lognormal(7, 1.2, 2000),
    np.random.randint(6, 23, 2000),
    np.random.choice([0,1], 2000, p=[0.85,0.15]),
    np.random.randint(1, 4, 2000),
    np.random.randint(1, 6, 2000),
])
fraud = np.column_stack([
    np.random.randint(30000, 80000, 200),
    np.random.choice([0,1,2,23], 200),
    np.ones(200),
    np.random.randint(4, 10, 200),
    np.random.randint(8, 20, 200),
])
train   = np.vstack([normal, fraud])
scaler  = StandardScaler()
scaled  = scaler.fit_transform(train)
model   = IsolationForest(n_estimators=200, contamination=0.09,
                           max_samples="auto", random_state=42)
model.fit(scaled)
THRESHOLD = float(np.percentile(model.decision_function(scaled), 10))

# ── Generator data ─────────────────────────────────────────────────
LOCATIONS = ["Delhi","Mumbai","Bangalore","Kolkata","Hyderabad",
             "Chennai","Pune","Jaipur","Ahmedabad","Surat","Lucknow","Chandigarh"]
MERCHANTS = ["Swiggy","Amazon","BigBasket","MakeMyTrip","Myntra","IRCTC",
             "Zomato","Flipkart","PhonePe","Paytm","Ola","Uber",
             "BookMyShow","Nykaa","Grofers","Dunzo"]
CATS      = {"Swiggy":"Food","Zomato":"Food","Amazon":"Shopping","Flipkart":"Shopping",
             "Myntra":"Shopping","Nykaa":"Shopping","BigBasket":"Grocery",
             "Grofers":"Grocery","Dunzo":"Grocery","MakeMyTrip":"Travel",
             "IRCTC":"Travel","Ola":"Travel","Uber":"Travel",
             "PhonePe":"Finance","Paytm":"Finance","BookMyShow":"Entertainment"}

# ── Helpers ────────────────────────────────────────────────────────
def get_score(f):
    v = np.array([[f[c] for c in COLS]])
    return float(model.decision_function(scaler.transform(v))[0])

def classify(score):
    fraud = score < THRESHOLD
    level = "FRAUD" if fraud else ("HIGH" if score < THRESHOLD+0.1 else "NORMAL")
    return fraud, level

def explain(tx):
    r = []
    if tx["amount"]       > 20000: r.append(f"High amount Rs{int(tx['amount']):,}")
    if tx["is_new_device"]== 1:    r.append("Unrecognised device")
    if tx["velocity_1min"]> 3:     r.append(f"{tx['velocity_1min']} tx in 1 min")
    if tx["velocity_5min"]> 7:     r.append(f"{tx['velocity_5min']} tx in 5 min")
    if tx["time_of_day"]  < 5 or tx["time_of_day"] > 22:
                                   r.append(f"Unusual hour {tx['time_of_day']}:00")
    return r or ["Minor anomaly"]

def shap(f):
    base  = get_score(f)
    means = {"amount":3000,"time_of_day":14,"is_new_device":0.15,
             "velocity_1min":2,"velocity_5min":3}
    out   = {}
    for c in COLS:
        p   = {**f, c: means[c]}
        out[c] = round(base - get_score(p), 4)
    return out

# ── Background generator ───────────────────────────────────────────
def generator():
    time.sleep(2)
    print("generator started", flush=True)
    while True:
        try:
            m  = random.choice(MERCHANTS)
            tx = {
                "transaction_id":    "TX"+str(random.randint(10000,99999)),
                "user_id":           random.randint(1000,5000),
                "amount":            round(random.lognormvariate(6.5,1.0)),
                "merchant":          m,
                "merchant_category": CATS.get(m,"Other"),
                "location":          random.choice(LOCATIONS),
                "time_of_day":       random.randint(7,22),
                "is_new_device":     1 if random.random()<0.12 else 0,
                "velocity_1min":     random.randint(1,3),
                "velocity_5min":     random.randint(1,5),
            }
            if random.random() < 0.10:
                p = random.choice(["amt","vel","night","combo"])
                if p=="amt":
                    tx["amount"]=random.randint(35000,90000)
                elif p=="vel":
                    tx["velocity_1min"]=random.randint(5,10)
                    tx["velocity_5min"]=random.randint(10,20)
                elif p=="night":
                    tx["is_new_device"]=1
                    tx["time_of_day"]=random.choice([0,1,2,3,23])
                else:
                    tx["amount"]=random.randint(25000,75000)
                    tx["is_new_device"]=1
                    tx["velocity_1min"]=random.randint(4,8)
                    tx["velocity_5min"]=random.randint(8,16)
                    tx["time_of_day"]=random.choice([0,1,2,3,23])

            f     = {c: tx[c] for c in COLS}
            sc    = get_score(f)
            fr,lv = classify(sc)
            row   = {**tx,
                     "risk_score":  round(sc,4),
                     "fraud_flag":  1 if fr else 0,
                     "explanation": "~~".join(explain(tx)),
                     "timestamp":   datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            with lock:
                store.append(row)
                if len(store) > 5000:
                    store.pop(0)
        except Exception as e:
            print(f"generator error: {e}", flush=True)
        time.sleep(0.3)

# ── App ────────────────────────────────────────────────────────────
app = FastAPI(title="FraudGuard API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Start generator thread when module loads — works on all FastAPI versions
threading.Thread(target=generator, daemon=True).start()

# ── Routes ─────────────────────────────────────────────────────────
@app.get("/health")
def health():
    with lock: n = len(store)
    return {"ok": True, "transactions": n}

@app.get("/stats")
def stats():
    with lock: snap = list(store)
    if not snap:
        return {"total":0,"fraud_count":0,"fraud_rate":0,
                "avg_risk_score":0,"highest_amount":0}
    total = len(snap)
    fc    = sum(r["fraud_flag"] for r in snap)
    return {
        "total":          total,
        "fraud_count":    fc,
        "fraud_rate":     round(fc/total*100, 2),
        "avg_risk_score": round(sum(r["risk_score"] for r in snap)/total, 4),
        "highest_amount": max(r["amount"] for r in snap),
    }

@app.get("/transactions")
def transactions(limit: int=50, after: int=0):
    with lock: snap = list(store)
    return snap[after: after+limit]

@app.post("/reset")
def reset():
    with lock: store.clear()
    return {"ok": True}

class Tx(BaseModel):
    transaction_id: str;  user_id: int;       amount: float
    location: str="—";    merchant: str="—";  merchant_category: str="Other"
    time_of_day: int;     is_new_device: int; velocity_1min: int; velocity_5min: int
    device_id: str="unknown"

@app.post("/analyze")
def analyze(tx: Tx):
    f     = {c: getattr(tx,c) for c in COLS}
    sc    = get_score(f)
    fr,lv = classify(sc)
    return {
        "fraud":       fr,
        "risk_score":  round(sc,4),
        "risk_level":  lv,
        "explanation": explain(tx.model_dump()),
        "shap_values": {k:float(v) for k,v in shap(f).items()},
    }
