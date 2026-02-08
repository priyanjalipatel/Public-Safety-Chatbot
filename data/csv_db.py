import csv
import sqlite3

def csv_to_db(csv_file, db_file, table_name):
    with open(csv_file, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)

        conn = sqlite3.connect(db_file)
        cur = conn.cursor()

        columns = ", ".join(f'"{h}" TEXT' for h in headers)
        cur.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" ({columns})')

        placeholders = ", ".join("?" for _ in headers)
        cur.executemany(
            f'INSERT INTO "{table_name}" VALUES ({placeholders})',
            reader
        )

        conn.commit()
        conn.close()

csv_to_db("crime_dataset_india.csv", "crime_dataset_india.db", "my_table")
