import argparse
import base64
import io
import json
import mimetypes
import copy
import math
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage import measure


ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
(ROOT / "models").mkdir(exist_ok=True)
MODEL_PROFILES = {}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import MODELS
from framework import exports, constructor

SETTINGS_PATH = ROOT / "config" / "settings.json"
SETTINGS_TEMPLATE = ROOT / "config" / "settings.example.json"
if not SETTINGS_PATH.exists():
    SETTINGS_PATH.write_text(SETTINGS_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
SETTINGS = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

def resolve_weight(value):
    if not value:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

def refresh_profiles():
    MODEL_PROFILES.clear()
    for name, config in SETTINGS["models"].items():
        MODEL_PROFILES[name] = {**config, "name": name, "model": name,
                                "checkpoint": resolve_weight(config.get("weight", ""))}

refresh_profiles()

class Net(torch.nn.Module):
    def __init__(self, model_name, mode):
        super().__init__()
        config = SETTINGS['models'].get(model_name, {})
        self.model = constructor(SETTINGS['framework_root'], config['definition']) if config.get('definition') else MODELS[model_name]()
    def forward(self, image):
        return self.model(image)


def image_data_url(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class Detector:
    def __init__(self):
        requested = SETTINGS.get("device", "auto")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected, but no compatible GPU runtime is available")
        self.device = torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")
        self.models = {}
        self.lock = threading.Lock()

    def get_model(self, profile_id):
        if profile_id not in MODEL_PROFILES:
            raise ValueError("Unknown model profile")
        if profile_id not in self.models:
            profile = MODEL_PROFILES[profile_id]
            if profile["checkpoint"] is None:
                raise FileNotFoundError(f"No weight has been configured for {profile_id}. Open Environment Configuration first.")
            if not profile["checkpoint"].exists():
                raise FileNotFoundError(f"Checkpoint not found: {profile['checkpoint']}")
            model = Net(model_name=profile["model"], mode="test").to(self.device)
            payload = torch.load(profile["checkpoint"], map_location=self.device, weights_only=True)
            weights = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            weights = {key.removeprefix("module."): value for key, value in weights.items()}
            if not any(key.startswith("model.") for key in weights):
                weights = {"model." + key: value for key, value in weights.items()}
            model.load_state_dict(weights, strict=True)
            model.eval()
            self.models[profile_id] = model
        return self.models[profile_id]

    def predict(self, raw, threshold, min_area, profile_id):
        profile = MODEL_PROFILES[profile_id]
        model = self.get_model(profile_id)
        source = Image.open(io.BytesIO(raw))
        gray = source.convert("I")
        pixels = np.asarray(gray, dtype=np.float32)
        h, w = pixels.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        normalized = (pixels - profile["mean"]) / profile["std"]
        normalized = np.pad(normalized, ((0, pad_h), (0, pad_w)), mode="constant")
        tensor = torch.from_numpy(normalized[None, None]).to(self.device)

        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            probability = model(tensor)[0, 0, :h, :w].detach().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000

        binary = probability >= threshold
        labels = measure.label(binary, connectivity=2)
        regions = [r for r in measure.regionprops(labels, intensity_image=probability) if r.area >= min_area]
        regions.sort(key=lambda r: float(r.max_intensity), reverse=True)

        display = source.convert("RGB")
        overlay = display.copy()
        overlay_pixels = np.asarray(overlay).copy()
        overlay_pixels[binary] = (236, 74, 59)
        overlay = Image.blend(display, Image.fromarray(overlay_pixels), 0.38)
        draw = ImageDraw.Draw(overlay)
        detections = []
        for index, region in enumerate(regions, 1):
            y1, x1, y2, x2 = region.bbox
            margin = max(4, round(min(h, w) * 0.012))
            box = [max(0, x1 - margin), max(0, y1 - margin), min(w - 1, x2 + margin), min(h - 1, y2 + margin)]
            width = max(2, round(min(h, w) / 180))
            draw.rectangle(box, outline=(255, 73, 54), width=width)
            label = f"T{index}  {region.max_intensity * 100:.1f}%"
            text_box = draw.textbbox((box[0], box[1]), label, font=ImageFont.load_default())
            text_h = text_box[3] - text_box[1] + 6
            label_y = max(0, box[1] - text_h)
            draw.rectangle((box[0], label_y, box[0] + text_box[2] - text_box[0] + 8, box[1]), fill=(216, 48, 38))
            draw.text((box[0] + 4, label_y + 2), label, fill="white", font=ImageFont.load_default())
            detections.append({
                "id": index, "x": int(x1), "y": int(y1),
                "width": int(x2 - x1), "height": int(y2 - y1),
                "area": int(region.area), "confidence": round(float(region.max_intensity) * 100, 2),
            })

        mask = Image.fromarray((binary * 255).astype(np.uint8), mode="L")
        heat = Image.fromarray(np.clip(probability * 255, 0, 255).astype(np.uint8), mode="L")
        return {
            "width": w, "height": h, "elapsed_ms": round(elapsed_ms, 1),
            "device": str(self.device), "detections": detections, "model": profile["name"],
            "result": image_data_url(overlay), "mask": image_data_url(mask),
            "heatmap": image_data_url(heat),
        }


class Handler(SimpleHTTPRequestHandler):
    detector = None

    def translate_path(self, path):
        relative = urlparse(path).path.lstrip("/") or "index.html"
        candidate = (STATIC / relative).resolve()
        return str(candidate if candidate == STATIC.resolve() or STATIC.resolve() in candidate.parents else STATIC / "index.html")

    def send_json(self, value, status=200):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/api/health":
            return self.send_json({"ok": True, "root": str(ROOT), "device": str(self.detector.device)})
        if self.path == "/api/settings":
            models = {name: {**cfg, "configured": bool(cfg.get("weight") and resolve_weight(cfg["weight"]).is_file())} for name, cfg in SETTINGS["models"].items()}
            return self.send_json({"root": str(ROOT), "runtime": str(Path(sys.executable).parent), "code": str(Path(__file__).parent / "model"), "framework_root": SETTINGS.get('framework_root', ''), "device": SETTINGS.get("device", "auto"), "default_model": SETTINGS.get("default_model", "SeaTCFNet"), "models": models, "cuda_available": torch.cuda.is_available()})
        return super().do_GET()

    def do_POST(self):
        if self.path == '/api/framework':
            try:
                data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
                root = str(Path(data['root']).resolve())
                definitions = exports(root)
                SETTINGS['framework_root'] = root
                for name, definition in definitions.items():
                    SETTINGS['models'].setdefault(name, {'weight': '', 'mean': 87.4661865234375, 'std': 39.71953201293945})
                    SETTINGS['models'][name]['definition'] = definition
                SETTINGS_PATH.write_text(json.dumps(SETTINGS, ensure_ascii=False, indent=2), encoding='utf-8')
                self.detector.models.clear()
                refresh_profiles()
                return self.send_json({'ok': True, 'models': list(definitions)})
            except Exception as exc:
                return self.send_json({'error': str(exc)}, 400)
        if self.path.startswith("/api/weight?model="):
            try:
                name = self.path.split("=", 1)[1]
                if name not in MODEL_PROFILES:
                    raise ValueError("Unknown architecture")
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 512 * 1024 * 1024:
                    raise ValueError("Weight file must be below 512 MB")
                target = ROOT / "models" / (name + "_custom_" + str(time.time_ns()) + ".pth")
                remaining = length
                with target.open("wb") as stream:
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("Incomplete upload")
                        stream.write(chunk)
                        remaining -= len(chunk)
                probe = Net(name, "test")
                payload = torch.load(target, map_location="cpu", weights_only=True)
                weights = payload.get("state_dict", payload)
                weights = {k.removeprefix("module."): v for k, v in weights.items()}
                if not any(k.startswith("model.") for k in weights):
                    weights = {"model." + k: v for k, v in weights.items()}
                probe.load_state_dict(weights, strict=True)
                return self.send_json({"path": str(target.relative_to(ROOT))})
            except Exception as exc:
                if "target" in locals() and target.exists():
                    target.unlink()
                return self.send_json({"error": str(exc)}, 400)
        if self.path == "/api/settings":
            return self.save_settings()
        if self.path == "/api/report":
            return self.create_report()
        if self.path != "/api/detect":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 25 * 1024 * 1024:
                raise ValueError("Image is empty or larger than 25 MB")
            raw = self.rfile.read(length)
            threshold = float(self.headers.get("X-Threshold", "0.5"))
            min_area = int(self.headers.get("X-Min-Area", "1"))
            profile_id = self.headers.get("X-Model-Profile", "SeaTCFNet")
            if not 0.01 <= threshold <= 0.99 or not 1 <= min_area <= 10000:
                raise ValueError("Invalid threshold or minimum area")
            result = self.detector.predict(raw, threshold, min_area, profile_id)
            payload = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 400)

    def save_settings(self):
        global SETTINGS
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            updated = copy.deepcopy(SETTINGS)
            device = data.get("device", "auto")
            if device not in ("auto", "cpu", "cuda"):
                raise ValueError("Invalid device")
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is not available on this computer")
            for name in SETTINGS['models']:
                entry = data.get("models", {}).get(name, {})
                weight = str(entry.get("weight", "")).strip()
                if weight and not resolve_weight(weight).is_file():
                    raise ValueError(f"Weight file not found for {name}")
                mean, std = float(entry.get("mean")), float(entry.get("std"))
                if std <= 0 or not math.isfinite(mean) or not math.isfinite(std):
                    raise ValueError(f"Standard deviation must be positive for {name}")
                updated["models"][name] = {**updated['models'][name], "weight": weight, "mean": mean, "std": std}
            updated["device"] = device
            updated["default_model"] = data.get("default_model") if data.get("default_model") in SETTINGS['models'] else "SeaTCFNet"
            temporary = SETTINGS_PATH.with_suffix(".tmp")
            temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(SETTINGS_PATH)
            SETTINGS = updated
            refresh_profiles()
            self.detector.models.clear()
            requested = SETTINGS["device"]
            self.detector.device = torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")
            return self.send_json({"ok": True, "restart_required": False})
        except Exception as exc:
            return self.send_json({"error": str(exc)}, 400)

    def create_report(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            page = Image.new("RGB", (1240, 1754), "white")
            draw = ImageDraw.Draw(page)
            fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            def f(size, bold=False):
                try: return ImageFont.truetype(str(fonts / ("msyhbd.ttc" if bold else "msyh.ttc")), size)
                except OSError: return ImageFont.load_default()
            draw.rectangle((0, 0, 1240, 116), fill=(17, 28, 33))
            draw.text((60, 29), "SeaTCFNet Studio", fill="white", font=f(34, True))
            draw.text((60, 77), "Infrared Small Target Detection Report", fill=(110, 210, 205), font=f(18))
            fields = [("File", data.get("file")), ("Model", data.get("model")), ("Threshold", data.get("threshold")), ("Min. area", str(data.get("min_area")) + " px"), ("Image", f"{data.get('width')} x {data.get('height')}"), ("Inference", str(data.get("elapsed_ms")) + " ms"), ("Targets", len(data.get("detections", [])))]
            for i, (key, value) in enumerate(fields):
                x, y = 60 + (i % 2) * 560, 150 + (i // 2) * 45
                draw.text((x, y), key.upper(), fill=(90, 105, 113), font=f(14, True))
                draw.text((x + 150, y), str(value), fill=(25, 34, 39), font=f(17))
            image = Image.open(io.BytesIO(base64.b64decode(data["result"].split(",", 1)[1]))).convert("RGB")
            image.thumbnail((1120, 650)); y = 350; x = (1240 - image.width) // 2; page.paste(image, (x, y)); y += image.height + 40
            draw.text((60, y), "Detection details", fill=(17, 28, 33), font=f(22, True)); y += 40
            for d in data.get("detections", [])[:18]:
                line = f"T{d['id']}    confidence {d['confidence']}%    x {d['x']}    y {d['y']}    size {d['width']} x {d['height']}    area {d['area']} px"
                draw.text((70, y), line, fill=(30, 40, 45), font=f(15)); y += 34
            out = io.BytesIO(); page.save(out, "PDF", resolution=150); payload = out.getvalue()
            self.send_response(200); self.send_header("Content-Type", "application/pdf"); self.send_header("Content-Disposition", "attachment; filename=SeaTCFNet_report.pdf"); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)
        except Exception as exc:
            payload = json.dumps({"error": str(exc)}).encode(); self.send_response(400); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)
    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main():
    parser = argparse.ArgumentParser(description="SeaTCFNet local web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--root", help="Compatibility argument used by the portable launcher")
    args = parser.parse_args()
    Handler.detector = Detector()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SeaTCFNet demo: http://{args.host}:{args.port}")
    print("Profiles: " + ", ".join(MODEL_PROFILES))
    print(f"Device: {Handler.detector.device}")
    server.serve_forever()


if __name__ == "__main__":
    main()
