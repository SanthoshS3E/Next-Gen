"""
Configuration file for AI Surveillance System
Modify these settings to customize the surveillance system

IMPORTANT: Copy this file to config_final.py and fill in your actual values
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Twilio Configuration (for WhatsApp alerts)
TWILIO_SETTINGS = {
    'ACCOUNT_SID': os.getenv('TWILIO_ACCOUNT_SID', ''),  # Add your Twilio Account SID to .env
    'AUTH_TOKEN': os.getenv('TWILIO_AUTH_TOKEN', ''),   # Add your Twilio Auth Token to .env
    'WHATSAPP_NUMBER': os.getenv('TWILIO_WHATSAPP_NUMBER', 'whatsapp:+14155238886'),
    'RECEIVER_WHATSAPP_NUMBER': os.getenv('RECEIVER_WHATSAPP_NUMBER', '')  # Add recipient WhatsApp number to .env
}

# Email Configuration
EMAIL_SETTINGS = {
    'EMAIL_ADDRESS': os.getenv('EMAIL_ADDRESS', ''),
    'EMAIL_PASSWORD': os.getenv('EMAIL_PASSWORD', ''),  # app password
    'RECEIVER_EMAIL': os.getenv('RECEIVER_EMAIL', '')
}

# Video Configuration
VIDEO_SETTINGS = {
    'VIDEO_SOURCE': r"SCVD\SCVD_converted\Test\Weaponized\t_w011_converted.avi",
    'FRAME_WIDTH': 800,
    'FRAME_HEIGHT': 600,
    'FPS_LIMIT': 30,
    'FPS_TARGET': 20  # Target FPS for processing (can be overridden via --fps_target)
}

# Detection Configuration
DETECTION_SETTINGS = {
    'SUSPICIOUS_OBJECTS': {"__all__"},
    'LOITERING_TIME': 5,  # seconds
    'LOITERING_DISTANCE_THRESHOLD': 20,  # pixels
    'CONFIDENCE_THRESHOLD': 0.35,
    'FRAME_SKIP': 2,  # Process every nth frame
    'ALERT_COOLDOWN': 60  # seconds between alerts for same object
}

# Model Configuration
MODEL_SETTINGS = {
    'MODEL_SIZE': "data/best (1).onnx",
    'DATASET_YAML': "data.yaml",
    'RUN_NAME': "ai_theft_model",
    'TRAIN_MODE': False
}

# Alert Configuration
ALERT_SETTINGS = {
    'ALERT_SOUND_FILE': "siren-alert-96052.mp3",
    'ENABLE_EMAIL_ALERTS': True,
    'ENABLE_SOUND_ALERTS': True,
    'ENABLE_WEBSOCKET_ALERTS': True
}

# Web Application Configuration
WEB_SETTINGS = {
    'HOST': '0.0.0.0',
    'PORT': 5000,
    'DEBUG': True,
    'SECRET_KEY': os.getenv('SECRET_KEY', 'your-secret-key-here')
}

# Database Configuration
DATABASE_SETTINGS = {
    'DATABASE_FILE': 'detections.db',
    'MAX_LOG_ENTRIES': 1000,
    'CLEANUP_INTERVAL': 24  # hours
}
