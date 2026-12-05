import base64
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import tensorflow as tf


class PotholeDetectorService:
    """Carga los artefactos exportados desde Colab y ejecuta inferencia de segmentación."""

    def __init__(self, artifacts_dir: Path = Path("./artifacts")) -> None:
        self.artifacts_dir = artifacts_dir
        self.config_path = artifacts_dir / "deployment_config.json"
        self.config: Dict[str, Any] = {}
        self.img_size: int = 128
        self.optimal_threshold: float = 0.50
        self.single_model: Optional[tf.keras.Model] = None
        self.ensemble_models: List[tf.keras.Model] = []
        self.is_ready: bool = False
        self.load_error: Optional[str] = None

    def load(self) -> None:
        """Carga deployment_config.json y los modelos .keras en memoria."""
        if not self.config_path.exists():
            self.is_ready = False
            self.load_error = (
                f"No se encontró {self.config_path}. "
                "Descarga la carpeta artifacts/ desde Google Colab y colócala en la raíz del proyecto."
            )
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.img_size = int(self.config.get("img_size", 128))
        self.optimal_threshold = float(self.config.get("optimal_threshold", 0.50))

        single_rel = Path(self.config["best_single_fold_model"])
        single_path = single_rel if single_rel.exists() else self.artifacts_dir / single_rel.name
        if not single_path.exists():
            self.is_ready = False
            self.load_error = f"No se encontró el modelo principal en {single_path}."
            return

        # compile=False evita depender de funciones de pérdida/métricas personalizadas en inferencia
        self.single_model = tf.keras.models.load_model(str(single_path), compile=False)

        self.ensemble_models = []
        for raw_path in self.config.get("ensemble_models", []):
            p = Path(raw_path)
            resolved = p if p.exists() else self.artifacts_dir / p.name
            if resolved.exists():
                if resolved.resolve() == single_path.resolve():
                    self.ensemble_models.append(self.single_model)
                else:
                    self.ensemble_models.append(tf.keras.models.load_model(str(resolved), compile=False))

        # Warmup para estabilizar latencia de la primera petición
        dummy = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
        _ = self.single_model.predict(dummy, verbose=0)

        self.is_ready = True
        self.load_error = None

    def _preprocess(self, image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("No se pudo decodificar la imagen. Usa formato JPG, PNG o WEBP válido.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        x = rgb_resized.astype(np.float32) / 255.0
        return rgb_resized, np.expand_dims(x, axis=0)

    @staticmethod
    def _classify_severity(area_pct: float, num_regions: int) -> str:
        if num_regions == 0 or area_pct < 0.5:
            return "none"
        if area_pct < 5.0:
            return "low"
        if area_pct < 15.0:
            return "medium"
        return "high"

    def predict(
        self,
        image_bytes: bytes,
        mode: str = "single",
        threshold: Optional[float] = None,
        min_area_pct: float = 0.5,
        include_mask: bool = False,
    ) -> Dict[str, Any]:
        if not self.is_ready or self.single_model is None:
            raise RuntimeError(self.load_error or "El modelo no está cargado.")

        th = self.optimal_threshold if threshold is None else float(threshold)
        rgb_resized, x = self._preprocess(image_bytes)

        t0 = time.perf_counter()
        if mode == "ensemble" and len(self.ensemble_models) > 1:
            probs_list = [m.predict(x, verbose=0)[0, :, :, 0] for m in self.ensemble_models]
            prob_map = np.mean(probs_list, axis=0)
            used_mode = "ensemble"
        else:
            prob_map = self.single_model.predict(x, verbose=0)[0, :, :, 0]
            used_mode = "single"
        inference_ms = (time.perf_counter() - t0) * 1000.0

        binary_mask = (prob_map >= th).astype(np.uint8)
        pothole_pixels = int(binary_mask.sum())
        total_pixels = int(binary_mask.size)
        area_pct = (pothole_pixels / total_pixels) * 100.0

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= 4.0]
        num_potholes = len(valid_contours)

        img_dim = float(self.img_size)
        regions: List[Dict[str, float]] = []
        for contour in valid_contours:
            x_box, y_box, w_box, h_box = cv2.boundingRect(contour)
            contour_area_pct = (cv2.contourArea(contour) / total_pixels) * 100.0
            regions.append(
                {
                    "x": round(x_box / img_dim, 4),
                    "y": round(y_box / img_dim, 4),
                    "width": round(w_box / img_dim, 4),
                    "height": round(h_box / img_dim, 4),
                    "area_pct": round(contour_area_pct, 2),
                }
            )

        max_conf = float(prob_map.max())
        mean_pothole_conf = float(prob_map[binary_mask == 1].mean()) if pothole_pixels > 0 else 0.0
        has_pothole = area_pct >= min_area_pct and num_potholes > 0

        result: Dict[str, Any] = {
            "has_pothole": bool(has_pothole),
            "severity": self._classify_severity(area_pct, num_potholes),
            "pothole_area_pct": round(area_pct, 2),
            "pothole_pixels": pothole_pixels,
            "num_potholes_detected": num_potholes,
            "regions": regions,
            "max_confidence": round(max_conf, 4),
            "mean_pothole_confidence": round(mean_pothole_conf, 4),
            "threshold_used": round(th, 4),
            "mode": used_mode,
            "inference_ms": round(inference_ms, 2),
        }

        if include_mask:
            ok, encoded = cv2.imencode(".png", binary_mask * 255)
            if ok:
                result["mask_base64_png"] = base64.b64encode(encoded.tobytes()).decode("ascii")

        return result

    def predict_overlay_png(
        self,
        image_bytes: bytes,
        mode: str = "single",
        threshold: Optional[float] = None,
    ) -> bytes:
        if not self.is_ready or self.single_model is None:
            raise RuntimeError(self.load_error or "El modelo no está cargado.")

        th = self.optimal_threshold if threshold is None else float(threshold)
        rgb_resized, x = self._preprocess(image_bytes)

        if mode == "ensemble" and len(self.ensemble_models) > 1:
            prob_map = np.mean([m.predict(x, verbose=0)[0, :, :, 0] for m in self.ensemble_models], axis=0)
        else:
            prob_map = self.single_model.predict(x, verbose=0)[0, :, :, 0]

        binary_mask = (prob_map >= th).astype(np.uint8)
        overlay = rgb_resized.copy()
        red_tint = np.zeros_like(overlay)
        red_tint[:, :, 0] = 255
        mask_bool = binary_mask == 1
        overlay[mask_bool] = (0.55 * overlay[mask_bool] + 0.45 * red_tint[mask_bool]).astype(np.uint8)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), 1)

        bgr_out = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr_out)
        if not ok:
            raise RuntimeError("No se pudo codificar la imagen de salida en PNG.")
        return encoded.tobytes()
