from util.get_model_file import coerce_to_bytes

import logging
from logging import INFO, DEBUG, ERROR
import coloredlogs

custom_level_styles = {
    'debug': {'color': 'cyan'},
    'info': {'color': 'yellow'},
    'warning': {'color': 'red', 'bold': True},
    'error': {'color': 'white', 'background': 'red'},
}

level = INFO

coloredlogs.install(level=level, milliseconds=True, level_styles=custom_level_styles,
                    fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)')


def fetch_tester_file():
    """
    Fetch the tester file bytes.
    Returns raw_bytes.
    """
    from util.database_utilities import DatabaseUtilities

    du = DatabaseUtilities("public")  # schema if needed
    table = "files"

    try:
        row = du.get_row(table=table, file_name="tester_webpage.html")  # Replace with actual file name
        if row is None:
            raise FileNotFoundError("No matching file found")

        raw_bytes = coerce_to_bytes(getattr(row, "file", None))
        if not raw_bytes:
            raise ValueError("Could not read file bytes from 'file' column")
    finally:
        try:
            du.session.close()
        except Exception:
            logging.debug("Could not close Postgres session after model file fetch", exc_info=True)

    return raw_bytes