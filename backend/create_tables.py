#!/usr/bin/env python3
"""Script to create database tables using SQLAlchemy ORM"""
import os
import sys

# Add the backend directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.database import Base, engine
import app.models  # Import all models to register them with Base

def create_all_tables():
    """Create all tables in the database"""
    try:
        print("Creating database tables...")
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created successfully!")
        
        # Verify tables were created
        from sqlalchemy import inspect
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        print(f"\nCreated tables: {', '.join(tables)}")
        
        return True
    except Exception as e:
        print(f"❌ Error creating tables: {e}")
        import traceback
        print(traceback.format_exc())
        return False

if __name__ == "__main__":
    create_all_tables()
