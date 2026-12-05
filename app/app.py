from contextlib import asynccontextmanager
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.database import DetectionRepository
from app.inference import PotholeDetectorService

detector = PotholeDetectorService()
repo = DetectionRepository()


@asynccontextmanager
async def lifespan(_: FastAPI):
    detector.load()
    repo.connect()
    yield
    repo.close()


tags_metadata = [
    {
        "name": "Salud y Métricas",
        "description": "Estado del servicio, carga de artefactos U-Net, conexión a MongoDB Atlas y métricas de validación.",
    },
    {
        "name": "Segmentación de Baches",
        "description": "Inferencia en tiempo real sobre imágenes de vías para detectar baches, severidad y regiones.",
    },
    {
        "name": "Geolocalización y Mapa",
        "description": "Registro y consulta de evaluaciones geolocalizadas almacenadas en MongoDB Atlas.",
    },
]

app = FastAPI(
    title="Detector de Baches en Calles de Lima - API",
    description=(
        "Servicio FastAPI para segmentación de baches en tiempo real usando artefactos U-Net (SIST1504) "
        "y almacenamiento geoespacial en MongoDB Atlas."
    ),
    version="1.1.0",
    openapi_tags=tags_metadata,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:4174",
        "http://127.0.0.1:4174",
    ],
    allow_origin_regex=r"https://.*\.appspot\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DetectedRegion(BaseModel):
    x: float
    y: float
    width: float
    height: float
    area_pct: float


class PredictionResponse(BaseModel):
    has_pothole: bool
    severity: Literal["none", "low", "medium", "high"]
    pothole_area_pct: float
    pothole_pixels: int
    num_potholes_detected: int
    regions: List[DetectedRegion] = Field(default_factory=list)
    max_confidence: float
    mean_pothole_confidence: float
    threshold_used: float
    mode: Literal["single", "ensemble"]
    inference_ms: float
    mask_base64_png: Optional[str] = None


class DetectionCreate(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    severity: Literal["none", "low", "medium", "high"]
    pothole_area_pct: float = Field(..., ge=0.0, le=100.0)
    num_potholes_detected: int = Field(..., ge=0)
    max_confidence: float = Field(0.0, ge=0.0, le=1.0)
    mean_pothole_confidence: float = Field(0.0, ge=0.0, le=1.0)
    mode: Literal["single", "ensemble"] = "single"
    source: str = "mobile"


class DetectionRecord(DetectionCreate):
    id: str
    created_at: str


class DetectionListResponse(BaseModel):
    items: List[DetectionRecord]
    summary: Dict[str, int]


@app.get(
    "/health",
    tags=["Salud y Métricas"],
    summary="Estado del modelo y base de datos",
    description="Verifica si los modelos Keras y la conexión a MongoDB Atlas están listos para recibir peticiones.",
)
def health_check():
    return {
        "status": "ready" if detector.is_ready else "artifacts_missing",
        "img_size": detector.img_size,
        "optimal_threshold": detector.optimal_threshold,
        "ensemble_models_loaded": len(detector.ensemble_models),
        "error": detector.load_error,
        "db_connected": repo.is_connected,
        "db_error": repo.error,
        "metrics_sem7_ensemble_valid": detector.config.get("metrics_sem7_ensemble_valid"),
    }


@app.post(
    "/detections",
    response_model=DetectionRecord,
    status_code=201,
    tags=["Geolocalización y Mapa"],
    summary="Registrar detección geolocalizada",
    description="Guarda en MongoDB Atlas una evaluación de vía con coordenadas GPS, severidad y métricas.",
)
def create_detection(payload: DetectionCreate):
    if not repo.is_connected:
        raise HTTPException(
            status_code=503,
            detail=repo.error or "La base de datos MongoDB no está disponible.",
        )
    return repo.insert_detection(payload.model_dump())


@app.get(
    "/detections",
    response_model=DetectionListResponse,
    tags=["Geolocalización y Mapa"],
    summary="Listar detecciones geolocalizadas",
    description="Consulta los puntos evaluados en MongoDB Atlas, con filtro opcional por severidad y resumen agregado.",
)
def list_detections(
    severity: Optional[Literal["all", "none", "low", "medium", "high"]] = Query("all"),
    limit: int = Query(200, ge=1, le=1000),
):
    if not repo.is_connected:
        raise HTTPException(
            status_code=503,
            detail=repo.error or "La base de datos MongoDB no está disponible.",
        )
    return repo.list_detections(severity=severity, limit=limit)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Segmentación de Baches"],
    summary="Predecir baches y severidad en JSON",
    description="Segmenta la imagen de la vía y retorna severidad, porcentaje de área afectada, regiones normalizadas y confianza.",
)
async def predict_pothole(
    file: UploadFile = File(..., description="Imagen de la vía (JPG, PNG, WEBP)"),
    mode: Literal["single", "ensemble"] = Query(
        "single",
        description="'single' usa el mejor fold (menor latencia); 'ensemble' promedia los 3 folds.",
    ),
    threshold: Optional[float] = Query(
        None,
        ge=0.05,
        le=0.95,
        description="Umbral opcional; si se omite usa optimal_threshold de deployment_config.json.",
    ),
    min_area_pct: float = Query(
        0.5,
        ge=0.0,
        le=100.0,
        description="Porcentaje mínimo de área dañada para marcar has_pothole=true.",
    ),
    include_mask: bool = Query(
        False,
        description="Si es true, incluye la máscara binaria PNG codificada en base64.",
    ),
):
    if not detector.is_ready:
        raise HTTPException(status_code=503, detail=detector.load_error)

    image_bytes = await file.read()
    try:
        return detector.predict(
            image_bytes=image_bytes,
            mode=mode,
            threshold=threshold,
            min_area_pct=min_area_pct,
            include_mask=include_mask,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/predict/overlay",
    tags=["Segmentación de Baches"],
    summary="Generar imagen PNG con máscara superpuesta",
    description="Devuelve la imagen redimensionada con la máscara de baches en rojo semitransparente y contornos amarillos.",
    responses={200: {"content": {"image/png": {}}}},
)
async def predict_pothole_overlay(
    file: UploadFile = File(..., description="Imagen de la vía (JPG, PNG, WEBP)"),
    mode: Literal["single", "ensemble"] = Query("single"),
    threshold: Optional[float] = Query(None, ge=0.05, le=0.95),
):
    if not detector.is_ready:
        raise HTTPException(status_code=503, detail=detector.load_error)

    image_bytes = await file.read()
    try:
        png_bytes = detector.predict_overlay_png(
            image_bytes=image_bytes,
            mode=mode,
            threshold=threshold,
        )
        return Response(content=png_bytes, media_type="image/png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
