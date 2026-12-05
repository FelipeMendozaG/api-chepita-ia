import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import certifi
from dotenv import load_dotenv
from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection

load_dotenv()


class DetectionRepository:
    """Repositorio MongoDB Atlas para almacenar y consultar evaluaciones geolocalizadas."""

    def __init__(self) -> None:
        self.client: Optional[MongoClient] = None
        self.collection: Optional[Collection] = None
        self.is_connected: bool = False
        self.error: Optional[str] = None

    def connect(self) -> None:
        uri = os.getenv("MONGODB_URI", "").strip()
        db_name = os.getenv("MONGODB_DB_NAME", "chepita_beth").strip() or "chepita_beth"
        if not uri:
            self.is_connected = False
            self.error = "MONGODB_URI no está configurado en el entorno."
            return

        try:
            self.client = MongoClient(
                uri,
                tlsCAFile=certifi.where(),
                serverSelectionTimeoutMS=5000,
            )
            self.client.admin.command("ping")
            db = self.client[db_name]
            self.collection = db["detections"]
            self.collection.create_index([("created_at", DESCENDING)])
            self.collection.create_index([("severity", 1)])
            self.is_connected = True
            self.error = None
        except Exception as exc:
            self.is_connected = False
            self.error = f"Error conectando a MongoDB Atlas: {exc}"

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        self.collection = None
        self.is_connected = False

    def insert_detection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.collection is None:
            raise RuntimeError(self.error or "La base de datos MongoDB no está conectada.")

        doc = {
            **payload,
            "created_at": payload.get("created_at") or datetime.now(timezone.utc),
        }
        result = self.collection.insert_one(doc)
        doc["id"] = str(result.inserted_id)
        doc.pop("_id", None)
        if isinstance(doc["created_at"], datetime):
            doc["created_at"] = doc["created_at"].isoformat()
        return doc

    def list_detections(
        self,
        severity: Optional[str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        if self.collection is None:
            raise RuntimeError(self.error or "La base de datos MongoDB no está conectada.")

        query: Dict[str, Any] = {}
        if severity and severity != "all":
            query["severity"] = severity

        cursor = self.collection.find(query).sort("created_at", DESCENDING).limit(limit)
        items: List[Dict[str, Any]] = []
        for doc in cursor:
            created = doc.get("created_at")
            if isinstance(created, datetime):
                created_str = created.isoformat()
            else:
                created_str = str(created or "")
            items.append(
                {
                    "id": str(doc["_id"]),
                    "latitude": float(doc["latitude"]),
                    "longitude": float(doc["longitude"]),
                    "severity": doc.get("severity", "none"),
                    "pothole_area_pct": float(doc.get("pothole_area_pct", 0.0)),
                    "num_potholes_detected": int(doc.get("num_potholes_detected", 0)),
                    "max_confidence": float(doc.get("max_confidence", 0.0)),
                    "mean_pothole_confidence": float(doc.get("mean_pothole_confidence", 0.0)),
                    "mode": doc.get("mode", "single"),
                    "source": doc.get("source", "mobile"),
                    "created_at": created_str,
                }
            )

        summary = {"none": 0, "low": 0, "medium": 0, "high": 0, "total": 0}
        for agg in self.collection.aggregate(
            [{"$group": {"_id": "$severity", "count": {"$sum": 1}}}]
        ):
            sev = agg.get("_id")
            cnt = int(agg.get("count", 0))
            if sev in summary:
                summary[sev] = cnt
            summary["total"] += cnt

        return {"items": items, "summary": summary}
