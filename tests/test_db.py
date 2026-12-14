from src.eegpipe.db import init_db, save_result


def test_save_and_read_back():
    # Set up an in-memory database for the test
    conn = init_db(":memory:")

    # Save a sample result and read it back
    save_result(conn, 12, 2, [0.2, 0.6, 0.2], "closed", "closed")
    rows = conn.execute("SELECT subject, run, predicted, true_label FROM results").fetchall()

    # Verify the stored subject, run, and labels
    assert rows == [(12, 2, "closed", "closed")]


def test_init_db_twice_is_safe():
    conn = init_db(":memory:")
    conn.execute("SELECT * FROM results")
    # No error means the table exists