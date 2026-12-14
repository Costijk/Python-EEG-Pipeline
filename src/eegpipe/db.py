import sqlite3

# Create a connection and make sure the results table exists
# Returns the connection so the caller can save rows and close it later
def init_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    # Opens the database file, or creates it if it doesn't exist (":memory:" = temporary, in RAM)

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject INTEGER NOT NULL,
            run INTEGER NOT NULL,
            theta REAL,
            alpha REAL,
            beta REAL,
            predicted TEXT NOT NULL,
            true_label TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # IF NOT EXISTS makes it safe to call every time the worker starts
    # created_at is filled automatically by SQLite when a row is inserted

    conn.commit()
    # Save the table creation before returning the open connection
    return conn


# Insert one model result into the database
# Each row records the subject, run, extracted features, prediction, and true label
def save_result(conn: sqlite3.Connection, subject: int, run: int,
                features: list[float], predicted: str, true_label: str) -> None:
    theta, alpha, beta = features
    # Unpack the feature vector in the same order used by extract_features

    conn.execute(
        "INSERT INTO results (subject, run, theta, alpha, beta, predicted, true_label) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)"
        ,
        (subject, run, theta, alpha, beta, predicted, true_label),
    )
    # The ? placeholders are filled from the tuple, so values are never pasted into the SQL text

    conn.commit()
    # Without commit the row is not saved permanently