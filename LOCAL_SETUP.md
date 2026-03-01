# 🚀 EcoScan Drone AI - Local Development Setup

## ⚡ Quick Start (5 minutes)

### 1️⃣ Start MySQL Database

```bash
# Check MySQL status
brew services list | grep mysql

# Start MySQL if not running
brew services start mysql
```

### 2️⃣ Setup Database (First Time Only)

```bash
# Create database and user
mysql -u root -e "CREATE DATABASE IF NOT EXISTS ecoscan_db CHARACTER SET utf8mb4;"
mysql -u root -e "CREATE USER IF NOT EXISTS 'ecoscan'@'localhost' IDENTIFIED BY 'ecoscan_password';"
mysql -u root -e "GRANT ALL PRIVILEGES ON ecoscan_db.* TO 'ecoscan'@'localhost';"
mysql -u root -e "FLUSH PRIVILEGES;"

# Test connection
mysql -u ecoscan -pecoscan_password ecoscan_db -e "SELECT 'Database ready!' as status;"
```

### 3️⃣ Start Backend API (Terminal 1)

```bash
cd backend

# Activate Python environment
source .venv/bin/activate

# Start FastAPI server
python -m uvicorn app.main:app --host 0.0.0.0 --port 5001 --reload
```

**Expected Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:5001
[OK] Database connected
[OK] Analysis Engine: Decision Engine + ML/LLM Orchestrator
[OK] Batch Processing: Available at /api/v1/batch
INFO:     Application startup complete
```

### 4️⃣ Start Frontend App (Terminal 2)

```bash
cd frontend

# Install dependencies (first time only)
npm install

# Start dev server
npm run dev
```

**Expected Output:**
```
VITE v5.x.x ready in xxx ms
Local: http://localhost:5173/
```

---

## 🌐 Access the Application

| URL | Purpose |
|-----|---------|
| http://localhost:5173 | **Frontend UI** - Analysis dashboard |
| http://localhost:5001/api/docs | **Swagger API Documentation** |
| http://localhost:5001/api/redoc | **ReDoc API Docs** |

---

## 📋 Configuration

### Backend Environment Variables (.env)

The `.env` file is already created with defaults. Update if needed:

```bash
# backend/.env

# Required: Get free API key from https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your-gemini-api-key-here

# Database (defaults shown)
DATABASE_URL=mysql+pymysql://ecoscan:ecoscan_password@localhost:3306/ecoscan_db

# API Server
HOST=0.0.0.0
PORT=5001

# Frontend URL
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
```

### Frontend Environment (Optional)

```bash
# frontend/.env (optional)
VITE_API_URL=http://localhost:5001/api/v1
```

---

## 🧪 Test the API

### 1. Check API Status
```bash
curl http://localhost:5001/api/health
```

### 2. Upload and Analyze an Image
```bash
curl -X POST http://localhost:5001/api/v1/analyze/image \
  -F "file=@path/to/your/image.jpg" \
  -H "Authorization: Bearer <token>"
```

### 3. View Swagger Docs
Visit: http://localhost:5001/api/docs

---

## 🛠️ Troubleshooting

### MySQL Connection Fails
```bash
# Check MySQL is running
brew services list | grep mysql

# Restart MySQL
brew services restart mysql

# Test connection
mysql -u root -e "SELECT VERSION();"
```

### Python Packages Missing
```bash
cd backend
source .venv/bin/activate
pip install -r requirements.txt
```

### Port Already in Use
```bash
# Change port in command:
python -m uvicorn app.main:app --port 5002  # Use 5002 instead

# Update CORS_ORIGINS in .env if changing port
```

### Frontend Dependencies Issue
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
npm run dev
```

---

## 📚 Project Structure

```
backend/
├── app/
│   ├── api/          # REST endpoints
│   ├── core/         # Smart Analysis Engine
│   ├── services/     # ML, LLM, Batch processing
│   └── main.py       # FastAPI entry point
├── database/         # SQL migrations
└── .env              # Configuration

frontend/
├── src/
│   ├── components/   # React components
│   ├── pages/        # Page layouts
│   └── services/     # API client
└── vite.config.ts    # Build configuration
```

---

## 🎯 Key Features to Try

### 1. **Image Analysis**
- Upload a wildlife or nature image
- Smart Analysis Engine auto-selects ML/LLM/Hybrid method
- View detection results

### 2. **Batch Processing**
- Upload multiple images
- Check batch job status via API
- Download analysis results

### 3. **API Integration**
- Use Swagger UI at `/api/docs`
- Test all endpoints interactively
- Copy API call examples

---

## 📖 Additional Resources

| Resource | Link |
|----------|------|
| **Gemini API Setup** | https://aistudio.google.com/app/apikey |
| **FastAPI Docs** | https://fastapi.tiangolo.com |
| **React Docs** | https://react.dev |
| **MySQL Docs** | https://dev.mysql.com/doc |

---

## ✨ Next Steps

1. ✅ Backend running on http://localhost:5001
2. ✅ Frontend running on http://localhost:5173
3. 📤 Upload your first image and test the analysis
4. 📊 Explore the dashboard and API

Happy analyzing! 🦁🚁
