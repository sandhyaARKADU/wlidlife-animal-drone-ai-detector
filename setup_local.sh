#!/bin/bash

# ====================================
# EcoScan Drone AI - Local Setup Script
# ====================================

echo "🚀 Starting EcoScan Drone AI Local Setup..."
echo ""

# Color codes for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# ====================================
# Step 1: Check and Start MySQL
# ====================================
echo "${BLUE}[1/5] Checking MySQL...${NC}"
if ! command -v mysql &> /dev/null; then
    echo "${RED}❌ MySQL not found. Install it with: brew install mysql${NC}"
    exit 1
fi

echo "${GREEN}✅ MySQL found${NC}"
echo "   • To start MySQL: brew services start mysql"
echo "   • To set password: mysql -u root -e \"ALTER USER 'root'@'localhost' IDENTIFIED BY 'password';\""
echo ""

# ====================================
# Step 2: Create Database & User
# ====================================
echo "${BLUE}[2/5] Setting up Database...${NC}"
echo "   📝 Running this command:"
echo "   mysql -u root -e \"CREATE DATABASE IF NOT EXISTS ecoscan_db CHARACTER SET utf8mb4;\""
echo "   mysql -u root -e \"CREATE USER IF NOT EXISTS 'ecoscan'@'localhost' IDENTIFIED BY 'ecoscan_password';\""
echo "   mysql -u root -e \"GRANT ALL PRIVILEGES ON ecoscan_db.* TO 'ecoscan'@'localhost';\""
echo "   mysql -u root -e \"FLUSH PRIVILEGES;\""
echo ""

# ====================================
# Step 3: Backend Setup
# ====================================
echo "${BLUE}[3/5] Installing Backend Dependencies...${NC}"
cd backend
echo "   🐍 Python Environment: $(python --version 2>&1 || echo 'Not found')"
echo ""

# ====================================
# Step 4: Frontend Setup
# ====================================
echo "${BLUE}[4/5] Frontend Dependencies...${NC}"
cd ../frontend
echo "   📦 Node.js: $(node --version 2>&1 || echo 'Not found')"
echo "   📦 npm: $(npm --version 2>&1 || echo 'Not found')"
echo ""

# ====================================
# Step 5: Running Instructions
# ====================================
echo "${BLUE}[5/5] Ready to Run!${NC}"
echo ""
echo "${YELLOW}📋 QUICK START GUIDE:${NC}"
echo ""
echo "1️⃣  Start MySQL (if not running):"
echo "   ${GREEN}brew services start mysql${NC}"
echo ""
echo "2️⃣  Setup Database (run once):"
echo "   ${GREEN}cd backend${NC}"
echo "   ${GREEN}mysql -u root -e \"CREATE DATABASE IF NOT EXISTS ecoscan_db;\"${NC}"
echo "   ${GREEN}mysql -u root -e \"CREATE USER IF NOT EXISTS 'ecoscan'@'localhost' IDENTIFIED BY 'ecoscan_password';\"${NC}"
echo "   ${GREEN}mysql -u root -e \"GRANT ALL PRIVILEGES ON ecoscan_db.* TO 'ecoscan'@'localhost';\"${NC}"
echo ""
echo "3️⃣  Start Backend (Terminal 1):"
echo "   ${GREEN}cd backend${NC}"
echo "   ${GREEN}source .venv/bin/activate${NC}"
echo "   ${GREEN}python -m uvicorn app.main:app --host 0.0.0.0 --port 5001 --reload${NC}"
echo ""
echo "4️⃣  Start Frontend (Terminal 2):"
echo "   ${GREEN}cd frontend${NC}"
echo "   ${GREEN}npm install${NC}"
echo "   ${GREEN}npm run dev${NC}"
echo ""
echo "${YELLOW}🌐 Access the Application:${NC}"
echo "   • Frontend: ${GREEN}http://localhost:5173${NC}"
echo "   • Backend API: ${GREEN}http://localhost:5001/api${NC}"
echo "   • API Docs: ${GREEN}http://localhost:5001/api/docs${NC}"
echo ""
echo "${YELLOW}⚠️  IMPORTANT:${NC}"
echo "   • Update backend/.env with your Gemini API Key"
echo "   • Get free API key: https://aistudio.google.com/app/apikey"
echo ""
echo "${GREEN}✨ Setup complete! Follow the steps above to start.${NC}"
