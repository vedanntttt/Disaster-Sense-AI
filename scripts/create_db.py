import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

conn = psycopg2.connect(
    host="localhost",
    port=5432,
    user="postgres",
    password="09022005"
)
conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
cur = conn.cursor()

cur.execute("SELECT datname FROM pg_database WHERE datname = 'disastersense'")
exists = cur.fetchone()

if exists:
    print("Database 'disastersense' already exists.")
else:
    cur.execute("CREATE DATABASE disastersense")
    print("Database 'disastersense' created successfully!")

cur.close()
conn.close()
