from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List, Optional
import datetime
import joblib
import pandas as pd

from database import engine, Base, get_db, SessionLocal
import models

# Initialize database
Base.metadata.create_all(bind=engine)

app = FastAPI(title="AKRAB API", description="API untuk Sistem Deteksi Anemia dan Monitoring TTD")

@app.on_event("startup")
def create_default_admin():
    db = SessionLocal()
    admin = db.query(models.User).filter(models.User.username == "admin").first()
    if not admin:
        new_admin = models.User(
            username="admin",
            password="password",
            role="admin",
            full_name="Administrator UKS"
        )
        db.add(new_admin)
        db.commit()
    db.close()

# Allow all origins for dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model if exists
MODEL_PATH = "anemia_model.pkl"
FEATURE_INFO_PATH = "feature_info.pkl"
ml_model = None
feature_info = None

try:
    ml_model = joblib.load(MODEL_PATH)
    feature_info = joblib.load(FEATURE_INFO_PATH)
    print("Machine Learning Model loaded successfully.")
except:
    print("ML Model not found. Predictions will return simulated results.")

# Pydantic Schemas
class UserCreate(BaseModel):
    username: str
    password: str
    role: str
    full_name: str
    age: Optional[int] = None

class UserLogin(BaseModel):
    username: str
    password: str

class TTDLogCreate(BaseModel):
    user_id: int
    is_consumed: bool
    notes: Optional[str] = None

class SettingUpdate(BaseModel):
    ttd_target_date: str
    ttd_deadline_time: str

class PredictionRequest(BaseModel):
    user_id: int
    # We accept arbitrary features as a dict since we don't know exact dataset columns yet
    features: dict
    raw_answers: dict = None


# Endpoints
@app.get("/")
def read_root():
    return {"message": "Welcome to AKRAB API. Go to /docs for API documentation."}

@app.post("/register")
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(models.User).filter(models.User.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    
    new_user = models.User(
        username=user.username,
        password=user.password,
        role=user.role,
        full_name=user.full_name,
        age=user.age
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "User registered successfully", "user_id": new_user.id}

@app.post("/login")
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(models.User).filter(models.User.username == user.username, models.User.password == user.password).first()
    if not db_user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {
        "user_id": db_user.id,
        "username": db_user.username,
        "role": db_user.role,
        "full_name": db_user.full_name,
        "latest_risk_score": db_user.latest_risk_score,
        "latest_risk_label": db_user.latest_risk_label
    }

@app.post("/ttd/log")
def log_ttd(log: TTDLogCreate, db: Session = Depends(get_db)):
    # Validate TTD Schedule
    target_date_setting = db.query(models.Setting).filter_by(key="ttd_target_date").first()
    deadline_time_setting = db.query(models.Setting).filter_by(key="ttd_deadline_time").first()
    
    if not target_date_setting or not target_date_setting.value:
        raise HTTPException(status_code=400, detail="Jadwal TTD belum diatur oleh admin UKS.")
        
    target_date_str = target_date_setting.value
    deadline_time_str = deadline_time_setting.value if deadline_time_setting else "23:59"
    
    try:
        deadline_dt = datetime.datetime.strptime(f"{target_date_str} {deadline_time_str}", "%Y-%m-%d %H:%M")
        target_date_obj = datetime.datetime.strptime(target_date_str, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=500, detail="Format pengaturan tanggal/waktu admin salah.")

    now = datetime.datetime.utcnow() + datetime.timedelta(hours=7) # Assuming UTC+7 (WIB)
    
    # Restrict to only the target date
    if now.date() < target_date_obj:
        raise HTTPException(status_code=400, detail=f"Belum saatnya minum TTD. Jadwal berikutnya: {target_date_str}")
    
    # If reporting after deadline, it's rejected
    if now > deadline_dt:
        raise HTTPException(status_code=400, detail="Batas waktu pelaporan TTD sudah terlewat.")

    # Check if already logged for this schedule
    existing_log = db.query(models.TTDLog).filter(
        models.TTDLog.user_id == log.user_id,
        models.TTDLog.date_consumed >= datetime.datetime.combine(target_date_obj, datetime.time.min),
        models.TTDLog.date_consumed <= deadline_dt
    ).first()
    
    if existing_log:
        raise HTTPException(status_code=400, detail="Anda sudah melapor TTD untuk jadwal ini.")

    new_log = models.TTDLog(
        user_id=log.user_id,
        is_consumed=log.is_consumed,
        notes=log.notes,
        date_consumed=now
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)
    return {"message": "TTD consumption logged successfully", "log_id": new_log.id}

@app.get("/ttd/logs/{user_id}")
def get_ttd_logs(user_id: int, db: Session = Depends(get_db)):
    logs = db.query(models.TTDLog).filter(models.TTDLog.user_id == user_id).order_by(models.TTDLog.date_consumed.desc()).all()
    return logs

@app.post("/predict_anemia")
def predict_anemia(req: PredictionRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.id == req.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    now = datetime.datetime.utcnow() + datetime.timedelta(hours=7) # WIB
    if user.last_kuesioner_date and user.last_kuesioner_date.date() == now.date():
        raise HTTPException(status_code=400, detail="Kuesioner hanya dapat diisi satu kali sehari.")

    risk_score = 0.0
    risk_label = "Rendah"

    if req.raw_answers:
        print(f"--- KUESIONER LENGKAP DARI USER {user.id} ---")
        print(req.raw_answers)
        print("---------------------------------------------")

    if ml_model and feature_info:
        try:
            input_df = pd.DataFrame([req.features])
            for col in feature_info['expected_columns']:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[feature_info['expected_columns']]
            prob = ml_model.predict_proba(input_df)[0]
            risk_score = float(prob[1]) if len(prob) > 1 else 0.0
        except Exception as e:
            print("Prediction error:", e)
            risk_score = 0.5
    else:
        import random
        risk_score = random.uniform(0.1, 0.9)
    
    if risk_score > 0.6:
        risk_label = "Tinggi"
    elif risk_score > 0.3:
        risk_label = "Sedang"
    else:
        risk_label = "Rendah"

    # Update user risk
    user.latest_risk_score = risk_score
    user.latest_risk_label = risk_label
    user.last_kuesioner_date = now # Update the date
    db.commit()
    
    return {
        "risk_score": risk_score,
        "risk_label": risk_label
    }

@app.get("/admin/dashboard")
def get_admin_dashboard(db: Session = Depends(get_db)):
    # Auto-resolve missed TTD before fetching dashboard
    resolve_missed_ttd(db)

    total_remaja = db.query(models.User).filter(models.User.role == "remaja").count()
    
    risk_rendah = db.query(models.User).filter(models.User.latest_risk_label == "Rendah").count()
    risk_sedang = db.query(models.User).filter(models.User.latest_risk_label == "Sedang").count()
    risk_tinggi = db.query(models.User).filter(models.User.latest_risk_label == "Tinggi").count()
    
    recent_logs = db.query(models.TTDLog).order_by(models.TTDLog.date_consumed.desc()).limit(10).all()
    
    logs_data = []
    for l in recent_logs:
        u = db.query(models.User).filter(models.User.id == l.user_id).first()
        logs_data.append({
            "id": l.id,
            "full_name": u.full_name if u else "Unknown",
            "date_consumed": l.date_consumed,
            "is_consumed": l.is_consumed
        })
        
    return {
        "total_remaja": total_remaja,
        "risk_stats": {
            "Rendah": risk_rendah,
            "Sedang": risk_sedang,
            "Tinggi": risk_tinggi
        },
        "recent_ttd_logs": logs_data
    }

@app.get("/admin/settings")
def get_settings(db: Session = Depends(get_db)):
    target_date = db.query(models.Setting).filter_by(key="ttd_target_date").first()
    deadline_time = db.query(models.Setting).filter_by(key="ttd_deadline_time").first()
    return {
        "ttd_target_date": target_date.value if target_date else "",
        "ttd_deadline_time": deadline_time.value if deadline_time else "14:00"
    }

@app.post("/admin/settings")
def update_settings(settings: SettingUpdate, db: Session = Depends(get_db)):
    for key, value in [("ttd_target_date", settings.ttd_target_date), ("ttd_deadline_time", settings.ttd_deadline_time)]:
        setting = db.query(models.Setting).filter_by(key=key).first()
        if setting:
            setting.value = value
        else:
            new_setting = models.Setting(key=key, value=value)
            db.add(new_setting)
    db.commit()
    return {"message": "Settings updated"}

def resolve_missed_ttd(db: Session):
    target_date_setting = db.query(models.Setting).filter_by(key="ttd_target_date").first()
    deadline_time_setting = db.query(models.Setting).filter_by(key="ttd_deadline_time").first()
    
    if not target_date_setting or not target_date_setting.value:
        return
        
    target_date_str = target_date_setting.value
    deadline_time_str = deadline_time_setting.value if deadline_time_setting else "23:59"
    
    try:
        deadline_dt = datetime.datetime.strptime(f"{target_date_str} {deadline_time_str}", "%Y-%m-%d %H:%M")
        target_date_obj = datetime.datetime.strptime(target_date_str, "%Y-%m-%d").date()
    except ValueError:
        return

    now = datetime.datetime.utcnow() + datetime.timedelta(hours=7) # WIB
    
    # If deadline has passed
    if now > deadline_dt:
        # Get all users (remaja)
        users = db.query(models.User).filter(models.User.role == "remaja").all()
        for user in users:
            # Check if user has a log for this target date
            existing_log = db.query(models.TTDLog).filter(
                models.TTDLog.user_id == user.id,
                models.TTDLog.date_consumed >= datetime.datetime.combine(target_date_obj, datetime.time.min),
                models.TTDLog.date_consumed <= deadline_dt
            ).first()
            
            if not existing_log:
                # Insert 'Tidak Minum' automatically
                missed_log = models.TTDLog(
                    user_id=user.id,
                    is_consumed=False,
                    notes="Otomatis (Tidak melapor sebelum batas waktu)",
                    date_consumed=deadline_dt + datetime.timedelta(seconds=1)
                )
                db.add(missed_log)
        db.commit()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
