"""Test script to verify database configuration"""
from config import settings
import sys

print("=== Database Configuration ===")
print(f"SYNC DATABASE URL: {settings.sync_database_url}")
print(f"DEBUG: {settings.DEBUG}")
print(f"ENVIRONMENT: {settings.ENVIRONMENT}")

try:
    from sqlalchemy import create_engine
    engine = create_engine(settings.sync_database_url)
    with engine.connect() as conn:
        print("✅ Database connection successful!")
        # Check if ecoscan_db exists
        result = conn.execute("SHOW DATABASES LIKE 'ecoscan_db';")
        if result.scalar():
            print("✅ Database 'ecoscan_db' exists")
        else:
            print("❌ Database 'ecoscan_db' does not exist")
except Exception as e:
    print(f"❌ Error connecting to database: {e}")
    import traceback
    print(traceback.format_exc())
