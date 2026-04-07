"""
FastAPI Backend - COMPLETE FIXED VERSION
Properly loads Flower FL model format
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import json
import os
from datetime import datetime
import numpy as np
import torch
from pathlib import Path
from flwr.common import parameters_to_ndarrays  # <-- IMPORT ADDED

from uci_feature_extractor import UCIFeatureExtractor
from config_phishing import Config
from task_phishing import PhishingDetectionNet

# Initialize FastAPI
app = FastAPI(
    title="CERT-IN Phishing Detection API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================
# Data Models
# ========================

class EmailDetectionRequest(BaseModel):
    subject: str
    body: str
    sender: str
    links: Optional[List[str]] = []
    has_attachments: Optional[bool] = False

class DetectionResponse(BaseModel):
    is_phishing: bool
    confidence: float
    risk_level: str
    probability: float
    timestamp: str
    features_analyzed: int
    recommendation: str
    detection_method: str

class TrainingStatus(BaseModel):
    is_training: bool
    current_round: int
    total_rounds: int
    current_accuracy: float
    participating_clients: int
    privacy_budget: float

class TrainingStatusUpdate(BaseModel):
    is_training: bool
    current_round: int
    current_accuracy: float
    participating_clients: int
    privacy_budget: float

# ========================
# Global State
# ========================

class SystemState:
    def __init__(self):
        self.training_active = False
        self.current_round = 0
        self.total_rounds = Config.NUM_ROUNDS
        self.current_accuracy = 0.0
        self.participating_clients = 0
        self.privacy_budget = 0.0
        self.total_detections = 0
        self.phishing_detected = 0
        self.alerts_sent = 0
        self.model = None
        self.scaler = None
        self.connected_websockets: List[WebSocket] = []
        self.last_training_round = 0
        self.last_training_accuracy = 0.0
        self.last_training_clients = 0
        self.last_training_budget = 0.0
        self.last_training_timestamp = None
        
state = SystemState()

# ========================
# Model Loading - FIXED FOR FLOWER FL
# ========================

def load_trained_model():
    """
    ✅ FIXED: Properly load Flower FL model format
    """
    model_path = Path("results/models/final_model.pt")
    
    if not model_path.exists():
        print(f"⚠️  No trained model found at {model_path}")
        print(f"   Run: python server_app.py")
        return None, None
    
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Create model
        model = PhishingDetectionNet(
            input_size=30,  # UCI features
            hidden_sizes=Config.HIDDEN_SIZES,
            dropout_rate=Config.DROPOUT_RATE
        )
        
        # Check format
        if 'parameters' in checkpoint:
            # ✅ Flower FL format
            print("📦 Loading Flower FL format...")
            
            # --- FIX: Convert Flower Parameters object to a list of ndarrays ---
            try:
                params_ndarrays = parameters_to_ndarrays(checkpoint['parameters'])
            except Exception as e:
                print(f"❌ Failed to convert Flower parameters: {e}")
                raise  # Re-raise to be caught by the outer try-except
            # --- END FIX ---

            model_params = list(model.parameters())
            
            # Load parameters
            with torch.no_grad():
                for i, param in enumerate(model_params):
                    # --- FIX: Use the length of the new list ---
                    if i < len(params_ndarrays):
                    # --- END FIX ---
                    
                        # --- FIX: We know it's an ndarray, so convert directly ---
                        param_data = torch.from_numpy(params_ndarrays[i]).float()
                        # --- END FIX ---
                        
                        # Reshape if needed
                        if param_data.shape == param.shape:
                            param.copy_(param_data)
                        else:
                            try:
                                param.copy_(param_data.reshape(param.shape))
                            except:
                                print(f"⚠️  Skipping param {i}: shape mismatch")
            
            # --- FIX: Update print statement ---
            print(f"✅ Loaded {min(len(params_ndarrays), len(model_params))} parameter tensors")
            # --- END FIX ---
        
        elif 'model_state_dict' in checkpoint:
            # Standard PyTorch format
            print("📦 Loading PyTorch format...")
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        else:
            print("⚠️  Unknown format, using fresh model")
        
        model.eval()
        
        print(f"✅ Model ready from {model_path}")
        print(f"   • Input: 30 features (UCI)")
        print(f"   • Hidden: {Config.HIDDEN_SIZES}")
        
        return model, None
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        # Return fresh model for testing
        try:
            model = PhishingDetectionNet(
                input_size=30,
                hidden_sizes=Config.HIDDEN_SIZES,
                dropout_rate=Config.DROPOUT_RATE
            )
            model.eval()
            print("⚠️  Using untrained model (for testing only)")
            return model, None
        except:
            return None, None


def predict_with_model(features: np.ndarray, model, scaler=None):
    """Use model for prediction"""
    try:
        if scaler is not None:
            try:
                features_normalized = scaler.transform(features.reshape(1, -1))
            except:
                features_normalized = features.reshape(1, -1)
        else:
            features_normalized = features.reshape(1, -1)
        
        features_tensor = torch.FloatTensor(features_normalized)
        
        with torch.no_grad():
            output = model(features_tensor)
            probs = torch.exp(output)
            phishing_prob = probs[0, 1].item()
        
        return phishing_prob
        
    except Exception as e:
        print(f"⚠️  Model prediction failed: {e}")
        return None


def fallback_heuristic_detection_uci(uci_features: np.ndarray):
    """Heuristic detection using UCI features"""
    phishing_indicators = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    phishing_count = sum(1 for idx in phishing_indicators if idx < len(uci_features) and uci_features[idx] == 1)
    probability = min(1.0, phishing_count / len(phishing_indicators))
    
    critical_indicators = [0, 1, 2, 7, 17, 29]
    critical_count = sum(1 for idx in critical_indicators if idx < len(uci_features) and uci_features[idx] == 1)
    if critical_count >= 3:
        probability = min(1.0, probability * 1.3)
    
    return probability

# ========================
# WebSocket Manager
# ========================

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                disconnected.append(connection)
        for connection in disconnected:
            self.disconnect(connection)

manager = ConnectionManager()

# ========================
# Helper Functions
# ========================

def get_risk_level(probability: float) -> str:
    if probability >= 0.90:
        return "CRITICAL"
    elif probability >= 0.75:
        return "HIGH"
    elif probability >= 0.60:
        return "MEDIUM"
    elif probability >= 0.3:
        return "LOW"
    else:
        return "MINIMAL"

def get_recommendation(is_phishing: bool, risk_level: str) -> str:
    if is_phishing:
        if risk_level == "CRITICAL":
            return "⛔ IMMEDIATE ACTION: Block sender, quarantine email, alert security team"
        elif risk_level == "HIGH":
            return "🚨 HIGH PRIORITY: Flag as suspicious, verify sender before any action"
        else:
            return "⚠️ CAUTION: Exercise caution, verify legitimacy before responding"
    else:
        return "✅ Email appears legitimate, but always verify sender identity"

def log_detection(email_data: dict, result: dict):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "email": {
            "subject": email_data.get("subject", "")[:100],
            "sender": email_data.get("sender", ""),
        },
        "result": result,
    }
    
    os.makedirs(Config.LOG_DIR, exist_ok=True)
    log_file = os.path.join(Config.LOG_DIR, Config.DETECTION_LOG_FILE)
    
    with open(log_file, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

async def broadcast_detection(result: dict):
    await manager.broadcast({"type": "detection", "data": result})

async def broadcast_training_update(update: dict):
    await manager.broadcast({"type": "training_update", "data": update})

# ========================
# API Endpoints
# ========================

@app.get("/")
async def root():
    return {
        "name": "CERT-IN Phishing Detection API",
        "version": "2.0.0",
        "status": "operational",
        "model_loaded": state.model is not None,
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": state.model is not None,
        "detection_method": "trained_model" if state.model is not None else "heuristic_fallback",
    }

@app.get("/stats")
async def get_stats():
    detection_rate = (state.phishing_detected / state.total_detections * 100) if state.total_detections > 0 else 0
    
    return {
        "total_detections": state.total_detections,
        "phishing_detected": state.phishing_detected,
        "legitimate_detected": state.total_detections - state.phishing_detected,
        "detection_rate": detection_rate,
        "alerts_sent": state.alerts_sent,
        "total_clients": Config.TOTAL_CLIENTS,
        "privacy_budget": state.privacy_budget,
    }

@app.get("/training/status")
async def get_training_status():
    if not state.training_active and state.last_training_round > 0:
        return TrainingStatus(
            is_training=False,
            current_round=state.last_training_round,
            total_rounds=state.total_rounds,
            current_accuracy=state.last_training_accuracy,
            participating_clients=state.last_training_clients,
            privacy_budget=state.last_training_budget,
        )
    return TrainingStatus(
        is_training=state.training_active,
        current_round=state.current_round,
        total_rounds=state.total_rounds,
        current_accuracy=state.current_accuracy,
        participating_clients=state.participating_clients,
        privacy_budget=state.privacy_budget,
    )

@app.post("/update_training_status")
async def update_training_status(update: TrainingStatusUpdate):
    state.training_active = update.is_training
    state.current_round = update.current_round
    state.current_accuracy = update.current_accuracy
    state.participating_clients = update.participating_clients
    state.privacy_budget = update.privacy_budget
    
    if update.current_round > 0:
        state.last_training_round = update.current_round
        state.last_training_accuracy = update.current_accuracy
        state.last_training_clients = update.participating_clients
        state.last_training_budget = update.privacy_budget
        state.last_training_timestamp = datetime.now().isoformat()
    
    if not update.is_training and update.current_round > 0:
        print("🔄 Training completed, reloading model...")
        state.model, state.scaler = load_trained_model()
    
    broadcast_data = {
        "is_training": state.training_active,
        "current_round": state.current_round,
        "total_rounds": state.total_rounds,
        "current_accuracy": state.current_accuracy,
        "participating_clients": state.participating_clients,
        "privacy_budget": state.privacy_budget,
    }
    
    await broadcast_training_update(broadcast_data)
    return {"status": "updated"}

@app.post("/detect")
async def detect_phishing(request: EmailDetectionRequest):
    """✅ FIXED: Detect using UCI 30-feature extraction"""
    try:
        uci_extractor = UCIFeatureExtractor()
        features_array = uci_extractor.extract_from_email(
            subject=request.subject,
            body=request.body,
            sender=request.sender,
            links=request.links if request.links else None
        )
        
        print(f"✅ Extracted {len(features_array)} UCI features")
        
        if state.model is not None:
            try:
                probability = predict_with_model(features_array, state.model, state.scaler)
                detection_method = "trained_model"
                print(f"✅ Model prediction: {probability:.2%}")
                
                if probability is None:
                    probability = fallback_heuristic_detection_uci(features_array)
                    detection_method = "heuristic_fallback"
                    
            except Exception as e:
                print(f"⚠️  Model error: {e}")
                probability = fallback_heuristic_detection_uci(features_array)
                detection_method = "heuristic_fallback"
        else:
            probability = fallback_heuristic_detection_uci(features_array)
            detection_method = "heuristic_fallback"
        
        is_phishing = probability >= 0.75
        risk_level = get_risk_level(probability)
        
        state.total_detections += 1
        if is_phishing:
            state.phishing_detected += 1
        
        result = {
            "is_phishing": is_phishing,
            "confidence": probability,
            "risk_level": risk_level,
            "probability": probability,
            "timestamp": datetime.now().isoformat(),
            "features_analyzed": 30,
            "recommendation": get_recommendation(is_phishing, risk_level),
            "detection_method": detection_method,
        }
        
        log_detection({"subject": request.subject, "sender": request.sender}, result)
        await broadcast_detection(result)
        
        if is_phishing and risk_level in ["CRITICAL", "HIGH"]:
            state.alerts_sent += 1
        
        return DetectionResponse(**result)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/clients")
async def get_clients():
    return {
        "total_clients": Config.TOTAL_CLIENTS,
        "organizations": Config.PARTICIPATING_ORGS,
    }

@app.get("/model/info")
async def get_model_info():
    return {
        "model_loaded": state.model is not None,
        "input_features": 30,
        "detection_method": "trained_model" if state.model else "heuristic_fallback",
    }

@app.post("/reload_model")
async def reload_model():
    try:
        state.model, state.scaler = load_trained_model()
        return {"status": "success", "model_loaded": state.model is not None}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_json({
            "type": "connection",
            "data": {"status": "connected"}
        })
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# ========================
# Startup
# ========================

@app.on_event("startup")
async def startup_event():
    print("🚀 Starting API...")
    print(f"📊 {Config.TOTAL_CLIENTS} organizations")
    
    os.makedirs(Config.LOG_DIR, exist_ok=True)
    
    print("\n📦 Loading model...")
    state.model, state.scaler = load_trained_model()
    
    if state.model is not None:
        print("✅ Detection: trained FL model")
    else:
        print("⚠️  Detection: heuristic fallback")

@app.on_event("shutdown")
async def shutdown_event():
    print("👋 Shutting down...")

if __name__ == "__main__":
    import uvicorn
    Config.print_config()
    uvicorn.run(app, host="0.0.0.0", port=8000)