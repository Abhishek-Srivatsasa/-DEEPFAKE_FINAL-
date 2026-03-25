from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
import io
import uuid
import json

from camera_injection import CameraInjectionDetector
from rppg import RPPGExtractor
from deepfake_models import DeepfakeDetector

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models referencing existing weights dynamically
detector = DeepfakeDetector(mesonet_weights_path=r"C:\Users\guntu\OneDrive\Desktop\model\backend\models\weights\mesonet.pth")
_sessions = {}
_upload_db = {}
from datetime import datetime
_GLOBAL_HISTORY = []

class StartLiveSessionRequest(BaseModel):
    subject_name: str = ""

def flush_live_session(session_id: str):
    if session_id in _sessions:
        s_data = _sessions.pop(session_id)
        _GLOBAL_HISTORY.append({
            "id": session_id,
            "subject_name": s_data.get("subject_name", "Live Camera Feed"),
            "mode": "live",
            "status": "complete",
            "started_at": s_data.get("started_at", datetime.utcnow().isoformat()),
            "completed_at": datetime.utcnow().isoformat(),
            "risk_score": s_data.get("last_risk_score", 0.0),
            "verdict": s_data.get("last_verdict", "Authentic")
        })

@app.post("/api/v1/verify/start-live")
async def start_live(payload: StartLiveSessionRequest):
    session_id = str(uuid.uuid4())
    _sessions[session_id] = {
        "subject_name": payload.subject_name,
        "started_at": datetime.utcnow().isoformat(),
        "last_risk_score": 0.0,
        "last_verdict": "Authentic"
    }
    return {
        "session_id": session_id,
        "websocket_url": f"ws://localhost:8000/ws/live/{session_id}"
    }

@app.delete("/api/v1/verify/end-live/{session_id}")
async def end_live(session_id: str):
    flush_live_session(session_id)
    return {"status": "ended"}

@app.post("/api/v1/verify/upload")
async def upload_image(file: UploadFile = File(...), detection_mode: str = Form("faceswap")):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if detection_mode == "aigenerated":
        result = detector.analyze_ai_generated(frame)
        score = result.get("score", 0.0)
    else:
        result = detector.analyze_mesonet(frame)
        score = result.get("score", 0.0)
    
    sess_id = str(uuid.uuid4())
    started = datetime.utcnow().isoformat()
    
    final_risk = min(score * 100.0, 100.0)
    verdict = "Deepfake" if score > 0.5 else "Authentic"

    _upload_db[sess_id] = {
        "status": "complete",
        "result": {
            "xception_score": min(score, 1.0),
            "risk_score": final_risk,
            "suspicious_regions": [{"region_name": "Face Structure", "confidence": score*100, "description": "Detected by MesoNet"}] if score > 0.5 and detection_mode != "aigenerated" else [{"region_name": "Generation Artifacts", "confidence": score*100, "description": "Detected by AI Detector"}] if score > 0.5 else []
        }
    }
    
    _GLOBAL_HISTORY.append({
        "id": sess_id,
        "subject_name": file.filename,
        "mode": "upload",
        "status": "complete",
        "started_at": started,
        "completed_at": datetime.utcnow().isoformat(),
        "risk_score": final_risk,
        "verdict": verdict
    })
    
    return {"status": "queued", "session_id": sess_id}

@app.get("/api/v1/sessions")
async def list_sessions(page: int = 1, limit: int = 20):
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit
    sorted_history = sorted(_GLOBAL_HISTORY, key=lambda x: x["started_at"], reverse=True)
    return {"items": sorted_history[start_idx:end_idx], "total": len(sorted_history)}

@app.delete("/api/v1/sessions/{session_id}")
async def delete_session(session_id: str):
    global _GLOBAL_HISTORY
    _GLOBAL_HISTORY = [s for s in _GLOBAL_HISTORY if s["id"] != session_id]
    return {"status": "deleted"}

@app.get("/api/v1/sessions/{session_id}")
async def get_session(session_id: str):
    return _upload_db.get(session_id, {"status": "pending"})

@app.websocket("/ws/live/{session_id}")
async def live_feed(websocket: WebSocket, session_id: str):
    await websocket.accept()
    if session_id not in _sessions:
        _sessions[session_id] = {
            "subject_name": "Live Camera Feed",
            "started_at": datetime.utcnow().isoformat(),
            "last_risk_score": 0.0,
            "last_verdict": "Authentic"
        }
    _sessions[session_id]["rppg"] = RPPGExtractor()
    _sessions[session_id]["injection"] = CameraInjectionDetector()
    
    rppg = _sessions[session_id]["rppg"]
    injection = _sessions[session_id]["injection"]
    
    try:
        while True:
            # We expect raw byte streams of frames from JS WebSocket
            data = await websocket.receive_bytes()
            
            # Fast parsing tracking metadata strictly
            timestamp = 0.0
            newline_pos = data.find(b"\n")
            if newline_pos != -1:
                try:
                    meta_json = json.loads(data[:newline_pos].decode('utf-8'))
                    timestamp = float(meta_json.get("timestamp", 0.0))
                except Exception:
                    pass
                data = data[newline_pos + 1:]

            np_arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
            
            inj_res = injection.analyze(frame)
            if not inj_res.get("injection_detected"):
                rppg.add_frame(frame, timestamp_ms=timestamp)
            
            bpm_info = rppg.compute_bpm()
            meso_res = detector.analyze_mesonet(frame)
            
            # Risk Fusion
            score = meso_res["score"]
            risk_level = "safe"
            if inj_res.get("injection_detected"):
                risk_level = "critical"
            elif score > 0.6 or bpm_info.get("liveness_score", 1.0) < 0.5:
                risk_level = "high"
                
            await websocket.send_json({
                "mesonet_score": score,
                "rppg_bpm": bpm_info["bpm"],
                "rppg_ready": bpm_info["ready"],
                "rppg_history": bpm_info.get("signal", []),
                "injection_detected": inj_res.get("injection_detected"),
                "injection_reasons": inj_res.get("reasons"),
                "risk_level": risk_level,
                "risk_score": score * 100,
            })
            
            _sessions[session_id]["last_risk_score"] = score * 100.0
            _sessions[session_id]["last_verdict"] = "Deepfake" if risk_level in ["high", "critical"] else "Authentic"
            
    except WebSocketDisconnect:
        flush_live_session(session_id)
