'''
Created on May 6, 2026

@author: TMARTI02
'''
from datetime import datetime    
from sqlalchemy import text
import os
from util.database_utilities import getSession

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


def update_tester_page():
    
    PROJECT_ROOT = os.getenv("PROJECT_ROOT")
    file_path = os.path.join(PROJECT_ROOT, "resources","test_api_882.html")

    upload_to_db = True
    username = os.getenv("USER_ID", "tmarti02")
    
    with open(file_path, 'rb') as file:
        file_bytes = file.read()
        logging.info(f'Length of File = {len(file_bytes)}')

    if len(file_bytes) == 0:
        logging.warning(f'File has 0 bytes')
        return

    if upload_to_db:
        session = getSession()
        upload_or_update_model_file_in_db(file_bytes, username, 5, "tester_webpage.html", session)  # inserts or updates model_file if exists in db
    
    logging.info(file_path)



def upload_or_update_model_file_in_db(file_bytes, username, fk_file_type_id, file_name, session):
    """
    Insert or update a model file blob for (file_name, fk_file_type_id).
    Requires a unique constraint or index on (file_name).
    """
    try:
        now = datetime.now()

        upsert_query = text("""
            INSERT INTO public.files
                (created_at, created_by, file, updated_at, updated_by, fk_file_type_id, file_name)
            VALUES
                (:now, :username, :file, :now, :username, :fk_file_type_id, :file_name)
            ON CONFLICT (file_name)
            DO UPDATE SET
                file       = EXCLUDED.file,
                updated_at = EXCLUDED.updated_at,
                updated_by = EXCLUDED.updated_by
        """)

        params = {
            'now': now,
            'username': username,
            'file': file_bytes,
            'fk_file_type_id': fk_file_type_id,
            'file_name': file_name  # Replace with actual file name if available
        }

        session.execute(upsert_query, params)
        session.commit()

    except Exception as e:
        session.rollback()
        logging.error(f"An error occurred: {e}")


if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv('../../personal.env')
    update_tester_page()
