# AI Surveillance System

An intelligent surveillance system using YOLOv8 for real-time object detection with WhatsApp/Email alerts.

## Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd required_files
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy the example environment file and fill in your credentials:
```bash
cp .env.example .env
```

Edit `.env` and add your:
- Twilio Account SID and Auth Token
- Email address and app password
- Receiver contact information

### 4. Create configuration file
```bash
cp config_template.py config_final.py
```

The config_final.py will automatically read from your .env file.

### 5. Run the application
```bash
python app_old.py
```

## Features
- Real-time object detection using YOLOv8
- WhatsApp alerts via Twilio
- Email notifications
- Web interface for monitoring
- Loitering detection
- Analytics dashboard

## Important Notes
- Never commit `config_final.py` or `.env` files - they contain sensitive credentials
- Use `.env.example` as a template for required environment variables
