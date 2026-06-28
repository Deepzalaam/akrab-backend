from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from database import Base
import datetime

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True)
    password = Column(String(100)) # Simple plain password for now, in prod should be hashed
    role = Column(String(20)) # "remaja", "orangtua", "admin"
    full_name = Column(String(100))
    age = Column(Integer, nullable=True)
    latest_risk_score = Column(Float, nullable=True) # Anemia probability
    latest_risk_label = Column(String(20), nullable=True) # "Rendah", "Sedang", "Tinggi"
    last_kuesioner_date = Column(DateTime, nullable=True)
    ttd_logs = relationship("TTDLog", back_populates="user")

class TTDLog(Base):
    __tablename__ = "ttd_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    date_consumed = Column(DateTime, default=datetime.datetime.utcnow)
    is_consumed = Column(Boolean, default=True)
    notes = Column(String(255), nullable=True)

    user = relationship("User", back_populates="ttd_logs")

class Setting(Base):
    __tablename__ = "settings"
    key = Column(String(50), primary_key=True, index=True)
    value = Column(String(255))
