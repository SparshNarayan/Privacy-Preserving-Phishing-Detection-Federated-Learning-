"""
Dynamic Privacy-Preserving Phishing Detection System - Configuration
Supports ANY number of organizations with automatic data simulation
CERT-IN Compatible Architecture
✅ FIXED: Enhanced DP configuration with minimum sample requirements
"""

import os
import torch
from datetime import datetime

class DynamicPhishingFLConfig:
    # ========================
    # SYSTEM INFORMATION
    # ========================
    SYSTEM_NAME = "CERT-IN Privacy-Preserving Phishing Detection Platform"
    VERSION = "2.0.1"
    ORGANIZATION = "CERT-IN Compatible - Dynamic Multi-Organization"
    
    # ========================
    # DYNAMIC CLIENT CONFIGURATION
    # ========================
    # Simply change this number to train with any number of organizations!
    TOTAL_CLIENTS = 10  # Can be 5, 10, 20, 50, 100, etc.
    
    # Organization types for simulation (auto-generated based on TOTAL_CLIENTS)
    ORG_TYPES = [
        "Bank",
        "ISP", 
        "Hospital",
        "Government_Agency",
        "Telecom_Provider",
        "Insurance_Company",
        "E_Commerce_Platform",
        "Educational_Institution",
        "Financial_Services",
        "Healthcare_Network",
        "Retail_Chain",
        "Technology_Company",
        "Media_Organization",
        "Transportation_Company",
        "Energy_Provider"
    ]
    
    @classmethod
    def generate_client_names(cls):
        """Dynamically generate client names based on TOTAL_CLIENTS"""
        clients = []
        org_count = {}
        
        for i in range(cls.TOTAL_CLIENTS):
            org_type = cls.ORG_TYPES[i % len(cls.ORG_TYPES)]
            org_count[org_type] = org_count.get(org_type, 0) + 1
            clients.append(f"{org_type}_{org_count[org_type]}")
        
        return clients
    
    # Auto-generated participating organizations
    @property
    def PARTICIPATING_ORGS(self):
        return self.generate_client_names()
    
    # ========================
    # DATASET CONFIGURATION
    # ========================
    TRAIN_CSV_PATH = "Data/phishing_train.csv"
    VAL_CSV_PATH = "Data/phishing_val.csv"
    TEST_CSV_PATH = "Data/phishing_test.csv"
    TARGET_COLUMN = "is_phishing"
    
    # ========================
    # FEDERATED LEARNING SETUP
    # ========================
    NUM_ROUNDS = 15
    # Minimum clients needed (80% of total)
    MIN_FIT_CLIENTS = max(2, int(TOTAL_CLIENTS * 0.8))
    MIN_EVALUATE_CLIENTS = max(2, int(TOTAL_CLIENTS * 0.8))
    MIN_AVAILABLE_CLIENTS = max(2, int(TOTAL_CLIENTS * 0.8))
    
    # Data Distribution (Non-IID for realistic heterogeneous data)
    IID_DATA = False
    DIRICHLET_ALPHA = 0.60  # Lower = more heterogeneous
    
    # ========================
    # MODEL ARCHITECTURE
    # ========================
    HIDDEN_SIZES = [256, 128, 64]
    DROPOUT_RATE = 0.25
    
    # ========================
    # TRAINING PARAMETERS
    # ========================
    LOCAL_EPOCHS = 8
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005
    OPTIMIZER = "adam"
    
    # ========================
    # FEDERATED ALGORITHM
    # ========================
    ALGORITHM = "fedavg"
    FEDPROX_MU = 0.01
    
    # ========================
    # DIFFERENTIAL PRIVACY (✅ ENHANCED)
    # ========================
    USE_DIFFERENTIAL_PRIVACY = True
    DP_NOISE_MULTIPLIER = 1.2
    DP_MAX_GRAD_NORM = 1.5
    DP_TARGET_EPSILON = 3.0
    DP_TARGET_DELTA = 1e-5
    
    # ✅ NEW: Minimum samples required for stable DP training
    DP_MIN_SAMPLES = 64  # Opacus recommendation: at least 64 samples
    
    # ✅ NEW: Skip DP for small datasets automatically
    DP_SKIP_SMALL_DATASETS = True
    
    # ✅ NEW: Minimum number of batches for stable DP
    DP_MIN_BATCHES = 4  # Need at least 4 complete batches
    
    # ✅ NEW: Maximum batch size for DP (prevents memory issues)
    DP_MAX_BATCH_SIZE = 32
    
    # ✅ NEW: Minimum batch size for DP
    DP_MIN_BATCH_SIZE = 8
    
    # ========================
    # SYSTEM RESOURCES
    # ========================
    USE_GPU = torch.cuda.is_available()
    NUM_CPUS_PER_CLIENT = 1.0
    NUM_GPUS_PER_CLIENT = 0.1 if USE_GPU else 0.0
    RAY_DASHBOARD = False
    LOG_LEVEL = "INFO"
    
    # ========================
    # REAL-TIME DETECTION & API
    # ========================
    DETECTION_API_HOST = "0.0.0.0"
    DETECTION_API_PORT = 8000
    
    # WebSocket for real-time updates
    WEBSOCKET_PORT = 8001
    ENABLE_WEBSOCKET = True
    
    # Thresholds
    PHISHING_THRESHOLD = 0.75
    HIGH_CONFIDENCE_THRESHOLD = 0.90
    LOW_CONFIDENCE_THRESHOLD = 0.60
    
    # ========================
    # WEB FRONTEND CONFIGURATION
    # ========================
    ENABLE_FRONTEND = True
    FRONTEND_PORT = 3000  # React app port
    CORS_ORIGINS = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    
    # ========================
    # VECTOR DATABASE
    # ========================
    USE_VECTOR_DB = True
    VECTOR_DB_TYPE = "chromadb"
    VECTOR_DB_PATH = "vector_db/phishing_patterns"
    VECTOR_DIMENSION = 512
    STORE_NEW_PATTERNS = True
    PATTERN_SIMILARITY_THRESHOLD = 0.85
    MAX_STORED_PATTERNS = 100000
    
    # ========================
    # ALERT SYSTEM
    # ========================
    ENABLE_AUTO_ALERTS = True
    
    # Email
    ENABLE_EMAIL_ALERTS = True
    SMTP_SERVER = "smtp.gmail.com"
    SMTP_PORT = 587
    ALERT_EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM", "alerts@cert-in.gov.in")
    ALERT_EMAIL_PASSWORD = os.getenv("ALERT_EMAIL_PASSWORD", "")
    ALERT_EMAIL_TO = ["soc@organization.com", "cert-in@nic.in"]
    
    # SMS
    ENABLE_SMS_ALERTS = True
    SMS_API_KEY = os.getenv("SMS_API_KEY", "")
    SMS_PHONE_NUMBERS = ["+91-XXXXXXXXXX"]
    
    # Alert triggers
    ALERT_ON_HIGH_CONFIDENCE = True
    ALERT_ON_PATTERN_SPIKE = True
    ALERT_ON_NEW_CAMPAIGN = True
    
    # ========================
    # NCRP PORTAL INTEGRATION
    # ========================
    NCRP_INTEGRATION = True
    NCRP_API_ENDPOINT = "https://cybercrime.gov.in/api/report"
    NCRP_API_KEY = os.getenv("NCRP_API_KEY", "")
    AUTO_REPORT_TO_NCRP = True
    REPORT_THRESHOLD = 0.85
    
    # ========================
    # SECURITY & PRIVACY
    # ========================
    ENCRYPT_MODEL_UPDATES = True
    ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", "")
    USE_SECURE_AGGREGATION = True
    ENABLE_AUDIT_LOG = True
    AUDIT_LOG_FILE = "logs/audit.log"
    DELETE_RAW_DATA_AFTER_TRAINING = True
    ANONYMIZE_CLIENT_DATA = True
    
    # ========================
    # LOGGING & MONITORING
    # ========================
    LOG_DIR = "logs/phishing_detection"
    DETECTION_LOG_FILE = "detections.json"
    ALERT_LOG_FILE = "alerts.json"
    TRAINING_LOG_FILE = "training.log"
    METRICS_LOG_FILE = "metrics.json"
    
    ENABLE_PROMETHEUS = True
    PROMETHEUS_PORT = 9090
    
    # ========================
    # DATA GENERATION SETTINGS
    # ========================
    # For dynamic simulation
    DEFAULT_SAMPLES = 10000
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    PHISHING_RATIO = 0.3
    
    # Client data variance (simulate different org data distributions)
    CLIENT_DATA_VARIANCE = True
    MIN_CLIENT_SAMPLES = 500  # Minimum samples per client
    MAX_CLIENT_SAMPLES = 2000  # Maximum samples per client
    
    # ========================
    # PERFORMANCE
    # ========================
    ENABLE_MODEL_CACHING = True
    CACHE_DIR = "cache/models"
    ENABLE_BATCH_PREDICTION = True
    BATCH_PREDICTION_SIZE = 100
    
    # ========================
    # AI FEATURES
    # ========================
    ENABLE_ANOMALY_DETECTION = True
    ENABLE_CAMPAIGN_CLUSTERING = True
    ENABLE_THREAT_INTELLIGENCE = True
    ENABLE_SHAP_EXPLANATIONS = True
    ENABLE_FEATURE_IMPORTANCE = True
    ENABLE_CONTINUAL_LEARNING = True
    RETRAIN_INTERVAL_HOURS = 24
    
    # ========================
    # UTILITY METHODS
    # ========================
    @classmethod
    def validate_config(cls):
        """Validate configuration"""
        errors = []
        warnings = []
        
        if cls.TOTAL_CLIENTS < 2:
            errors.append("TOTAL_CLIENTS must be at least 2")
        
        if cls.MIN_FIT_CLIENTS > cls.TOTAL_CLIENTS:
            errors.append(f"MIN_FIT_CLIENTS ({cls.MIN_FIT_CLIENTS}) > TOTAL_CLIENTS ({cls.TOTAL_CLIENTS})")
        
        if cls.USE_DIFFERENTIAL_PRIVACY:
            if cls.DP_TARGET_EPSILON <= 0:
                errors.append("DP_TARGET_EPSILON must be > 0")
            if cls.DP_TARGET_EPSILON > 10:
                warnings.append(f"High epsilon ({cls.DP_TARGET_EPSILON}) may compromise privacy")
            
            # ✅ NEW: Validate DP batch settings
            if cls.DP_MIN_BATCH_SIZE > cls.DP_MAX_BATCH_SIZE:
                errors.append(f"DP_MIN_BATCH_SIZE ({cls.DP_MIN_BATCH_SIZE}) > DP_MAX_BATCH_SIZE ({cls.DP_MAX_BATCH_SIZE})")
            
            if cls.DP_MIN_SAMPLES < cls.DP_MIN_BATCH_SIZE * cls.DP_MIN_BATCHES:
                warnings.append(f"DP_MIN_SAMPLES ({cls.DP_MIN_SAMPLES}) may be too low for {cls.DP_MIN_BATCHES} batches")
        
        if not os.path.exists(cls.TRAIN_CSV_PATH):
            warnings.append(f"Training data not found: {cls.TRAIN_CSV_PATH}")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  ❌ {e}" for e in errors)
            raise ValueError(error_msg)
        
        if warnings:
            print("\n⚠️  Configuration warnings:")
            for w in warnings:
                print(f"  ⚠️  {w}")
        
        print("✅ Configuration validated successfully")
        return True
    
    @classmethod
    def get_client_config(cls):
        """Returns configuration for FL clients"""
        return {
            "epochs": cls.LOCAL_EPOCHS,
            "batch_size": cls.BATCH_SIZE,
            "learning_rate": cls.LEARNING_RATE,
            "prox_mu": cls.FEDPROX_MU if cls.ALGORITHM == "fedprox" else 0.0,
            "use_differential_privacy": cls.USE_DIFFERENTIAL_PRIVACY,
            "optimizer": cls.OPTIMIZER,
            "phishing_threshold": cls.PHISHING_THRESHOLD,
        }
    
    @classmethod
    def get_client_resources(cls):
        """Returns Ray resource allocation per client"""
        return {
            "num_cpus": cls.NUM_CPUS_PER_CLIENT,
            "num_gpus": cls.NUM_GPUS_PER_CLIENT if cls.USE_GPU else 0.0,
        }
    
    @classmethod
    def print_config(cls):
        """Print comprehensive configuration summary"""
        print("\n" + "=" * 80)
        print(f"🛡️  {cls.SYSTEM_NAME} v{cls.VERSION}")
        print("=" * 80)
        
        print(f"\n🏢 Dynamic Organization Setup:")
        print(f"  • Total Organizations: {cls.TOTAL_CLIENTS}")
        print(f"  • Min Participating (Training): {cls.MIN_FIT_CLIENTS}")
        print(f"  • Min Participating (Evaluation): {cls.MIN_EVALUATE_CLIENTS}")
        print(f"  • Organizations:")
        for i, org in enumerate(cls().PARTICIPATING_ORGS, 1):
            print(f"      {i}. {org}")
        
        print(f"\n📊 Dataset Configuration:")
        print(f"  • Train: {cls.TRAIN_CSV_PATH}")
        print(f"  • Distribution: {'IID' if cls.IID_DATA else f'Non-IID (α={cls.DIRICHLET_ALPHA})'}")
        print(f"  • Client Data Variance: {'✅ Enabled' if cls.CLIENT_DATA_VARIANCE else '❌ Disabled'}")
        
        print(f"\n🔐 Privacy Configuration:")
        print(f"  • Differential Privacy: {'✅ Enabled' if cls.USE_DIFFERENTIAL_PRIVACY else '❌ Disabled'}")
        if cls.USE_DIFFERENTIAL_PRIVACY:
            print(f"  • Target ε (epsilon): {cls.DP_TARGET_EPSILON}")
            print(f"  • Target δ (delta): {cls.DP_TARGET_DELTA}")
            print(f"  • Min Samples for DP: {cls.DP_MIN_SAMPLES}")
            print(f"  • Min Batches: {cls.DP_MIN_BATCHES}")
            print(f"  • Batch Size Range: {cls.DP_MIN_BATCH_SIZE}-{cls.DP_MAX_BATCH_SIZE}")
            print(f"  • Skip Small Datasets: {'✅' if cls.DP_SKIP_SMALL_DATASETS else '❌'}")
        print(f"  • Secure Aggregation: {'✅' if cls.USE_SECURE_AGGREGATION else '❌'}")
        
        print(f"\n🤖 Model Architecture:")
        print(f"  • Type: Deep Neural Network")
        print(f"  • Hidden Layers: {cls.HIDDEN_SIZES}")
        print(f"  • Training Rounds: {cls.NUM_ROUNDS}")
        
        print(f"\n🌐 Web Interface:")
        print(f"  • Frontend: React (Port {cls.FRONTEND_PORT})")
        print(f"  • Backend API: FastAPI (Port {cls.DETECTION_API_PORT})")
        print(f"  • WebSocket: {'✅ Enabled' if cls.ENABLE_WEBSOCKET else '❌ Disabled'} (Port {cls.WEBSOCKET_PORT})")
        
        print(f"\n🚨 Alert System:")
        print(f"  • Email: {'✅' if cls.ENABLE_EMAIL_ALERTS else '❌'}")
        print(f"  • SMS: {'✅' if cls.ENABLE_SMS_ALERTS else '❌'}")
        print(f"  • NCRP Auto-Report: {'✅' if cls.AUTO_REPORT_TO_NCRP else '❌'}")
        
        print(f"\n🏛️ CERT-IN Integration:")
        print(f"  • NCRP Portal: {'✅ Connected' if cls.NCRP_INTEGRATION else '❌ Not Connected'}")
        print(f"  • Dynamic Multi-Sector Support")
        
        print("=" * 80 + "\n")


# Create singleton instance
Config = DynamicPhishingFLConfig()

if __name__ == "__main__":
    Config.print_config()
    try:
        Config.validate_config()
    except ValueError as e:
        print(f"\n❌ Validation Error:\n{e}")