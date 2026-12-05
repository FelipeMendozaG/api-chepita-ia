# Servicio FastAPI — Detector de Baches en Calles de Lima (SIST1504)

## 1. Colocar los artefactos exportados de Colab
Descarga la carpeta `artifacts/` generada en la Sección 5 del notebook y ubícala en la raíz del proyecto (`./artifacts/`):

```text
artifacts/
├── deployment_config.json
├── unet_base_sem6.keras
├── unet_sem7_bce_dice_fold1.keras
├── unet_sem7_bce_dice_fold2.keras
└── unet_sem7_bce_dice_fold3.keras
```

## 2. Instalar dependencias (entorno virtual en `api/.venv`)
```powershell
cd api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
```

## 3. Levantar el servidor FastAPI
```powershell
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

## 4. Probar los endpoints
- **Swagger UI:** http://localhost:8000/docs
- **Estado del modelo:** `GET http://localhost:8000/health`
- **Predicción JSON:** `POST http://localhost:8000/predict` (parámetros opcionales: `mode=single|ensemble`, `threshold`, `min_area_pct`, `include_mask=true`)
- **Imagen con máscara superpuesta (PNG):** `POST http://localhost:8000/predict/overlay`
