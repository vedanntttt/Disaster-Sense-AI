"""
DisasterSense AI - Database Setup Script
Creates the PostgreSQL database and tables.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
from database import init_db


def setup():
    print("=" * 50)
    print("  DisasterSense AI - Database Setup")
    print("=" * 50)

    print(f"\nDatabase: {DB_NAME}")
    print(f"Host:     {DB_HOST}:{DB_PORT}")
    print(f"User:     {DB_USER}")

    # Try to create the database if it doesn't exist
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=DB_HOST, port=DB_PORT,
            user=DB_USER, password=DB_PASSWORD,
            dbname="postgres",
        )
        conn.autocommit = True
        cur = conn.cursor()

        cur.execute(
            "SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s",
            (DB_NAME,)
        )
        exists = cur.fetchone()

        if not exists:
            cur.execute(f'CREATE DATABASE "{DB_NAME}"')
            print(f"\n✓ Database '{DB_NAME}' created.")
        else:
            print(f"\n✓ Database '{DB_NAME}' already exists.")

        cur.close()
        conn.close()
    except Exception as e:
        print(f"\n⚠ Could not check/create database: {e}")
        print("  Make sure PostgreSQL is running and credentials are correct.")
        print("  You can create the database manually:")
        print(f'    CREATE DATABASE "{DB_NAME}";')

    # Create tables
    try:
        init_db()
        print("✓ Tables created / verified.")
    except Exception as e:
        print(f"⚠ Table creation error: {e}")
        print("  Check your DATABASE_URL in .env")

    print("\nSetup complete!")


if __name__ == "__main__":
    setup()
