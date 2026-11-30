import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID

from astronova_core.database import Base


class DynamicLog(Base):
    """Stores dynamic system logs, HTTP request trace logs, and DB queries for inspection via Postman/API."""
    __tablename__ = "dynamic_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    service_name = Column(String(50), nullable=False, index=True)
    level = Column(String(20), nullable=False, default="INFO", index=True)
    category = Column(String(50), nullable=False, default="HTTP_REQUEST", index=True)
    message = Column(Text, nullable=False)
    method = Column(String(10), nullable=True)
    path = Column(String(255), nullable=True)
    status_code = Column(Integer, nullable=True)
    duration_ms = Column(Float, nullable=True)
    sql_query = Column(Text, nullable=True)
    correlation_id = Column(String(100), nullable=True, index=True)
    extra_data = Column(Text, nullable=True)
