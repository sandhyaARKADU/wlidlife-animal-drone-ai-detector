#!/usr/bin/env python3
"""Script to create test user in the database"""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.database import get_db
from app.models import User


def create_test_user():
    """Create the test user if it doesn't exist"""
    try:
        db = next(get_db())
        
        # Check if test user already exists
        test_user = db.query(User).filter(User.email == "test@test.com").first()
        
        if not test_user:
            test_user = User(
                id="test-user-id",
                email="test@test.com",
                password_hash="",
                name="Test User",
                role="viewer",
                is_active=True
            )
            db.add(test_user)
            db.commit()
            print("✅ Test user created successfully")
        else:
            print("✅ Test user already exists")
            
        return True
        
    except Exception as e:
        print(f"❌ Error creating test user: {e}")
        import traceback
        print(traceback.format_exc())
        return False


if __name__ == "__main__":
    create_test_user()
