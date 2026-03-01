#!/bin/bash

# ====================================
# EcoScan - Database Setup Helper
# ====================================

echo "🗄️  Setting up EcoScan Database..."
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Check if MySQL is available
if ! command -v mysql &> /dev/null; then
    echo "${RED}❌ MySQL not found!${NC}"
    echo "Install with: brew install mysql"
    exit 1
fi

# Start MySQL if needed
echo "${YELLOW}Checking MySQL service...${NC}"
if ! mysql -u root -e "SELECT 1" &> /dev/null; then
    echo "Starting MySQL..."
    brew services start mysql
    sleep 2
fi

# Create database
echo "${YELLOW}Creating database 'ecoscan_db'...${NC}"
mysql -u root -e "CREATE DATABASE IF NOT EXISTS ecoscan_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "${GREEN}✓ Database created${NC}"
else
    echo "${RED}✗ Database creation failed${NC}"
    exit 1
fi

# Create user
echo "${YELLOW}Creating user 'ecoscan'...${NC}"
mysql -u root -e "CREATE USER IF NOT EXISTS 'ecoscan'@'localhost' IDENTIFIED BY 'ecoscan_password';" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "${GREEN}✓ User created${NC}"
else
    echo "${RED}✗ User creation failed${NC}"
fi

# Grant privileges
echo "${YELLOW}Granting privileges...${NC}"
mysql -u root -e "GRANT ALL PRIVILEGES ON ecoscan_db.* TO 'ecoscan'@'localhost';" 2>/dev/null
mysql -u root -e "FLUSH PRIVILEGES;" 2>/dev/null
echo "${GREEN}✓ Privileges granted${NC}"

# Test connection
echo ""
echo "${YELLOW}Testing connection...${NC}"
if mysql -u ecoscan -pecoscan_password ecoscan_db -e "SELECT 'Connection successful!' as status;" 2>/dev/null; then
    echo "${GREEN}✓ Connection test passed!${NC}"
else
    echo "${RED}✗ Connection test failed${NC}"
    echo "Try: mysql -u root -e \"ALTER USER 'root'@'localhost' IDENTIFIED BY 'password';\""
    exit 1
fi

echo ""
echo "${GREEN}✨ Database setup complete!${NC}"
echo ""
echo "Next steps:"
echo "  1. cd backend"
echo "  2. source .venv/bin/activate"
echo "  3. python -m uvicorn app.main:app --reload"
