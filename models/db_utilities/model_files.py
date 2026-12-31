'''
Created on May 6, 2026

@author: TMARTI02
'''
from datetime import datetime    
from sqlalchemy import text
import os
from util.database_utilities import getSession


from pathlib import Path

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


def update_tester_page(file_name_in_resources="test_uvicorn1.html", file_name_in_db="default", description="The default tester webpage"):
    PROJECT_ROOT = os.getenv("PROJECT_ROOT")
    file_path = os.path.join(PROJECT_ROOT, "resources", file_name_in_resources)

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
        upload_or_update_file_in_db(file_bytes, username, 5, file_name_in_db, description, session)  # inserts or updates file if exists in db
    
    logging.info(file_path)



def upload_or_update_file_in_db(file_bytes, username, fk_file_type_id, file_name, description, session):
    """
    Insert or update a model file blob for (file_name, fk_file_type_id).
    Requires a unique constraint or index on (file_name).
    Inserts into the qsar_models.files table, and should be used primarily for tester webpages for the API.
    """
    try:
        now = datetime.now()

        upsert_query = text("""
            INSERT INTO qsar_models.files
                (created_at, created_by, file, updated_at, updated_by, fk_file_type_id, file_name, description)
            VALUES
                (:now, :username, :file, :now, :username, :fk_file_type_id, :file_name, :description)
            ON CONFLICT (file_name)
            DO UPDATE SET
                file       = EXCLUDED.file,
                updated_at = EXCLUDED.updated_at,
                updated_by = EXCLUDED.updated_by,
                description = EXCLUDED.description
        """)

        params = {
            'now': now,
            'username': username,
            'file': file_bytes,
            'fk_file_type_id': fk_file_type_id,
            'file_name': file_name,  # Replace with actual file name if available
            'description': description  # Replace with actual description if available
        }

        session.execute(upsert_query, params)
        session.commit()

    except Exception as e:
        session.rollback()
        logging.error(f"An error occurred: {e}")


def upload_or_update_model_file_in_db(file_bytes, username, fk_model_id, fk_file_type_id, session):
    """
    Insert or update a model file blob for (fk_model_id, fk_file_type_id).
    Requires a unique constraint or index on (fk_model_id, fk_file_type_id).
    Inserts into the qsar_models.model_files table, and should be used primarily for model files for the API.
    """
    try:
        now = datetime.now()

        upsert_query = text("""
            INSERT INTO qsar_models.model_files
                (created_at, created_by, file, updated_at, updated_by, fk_file_type_id, fk_model_id)
            VALUES
                (:now, :username, :file, :now, :username, :fk_file_type_id, :fk_model_id)
            ON CONFLICT (fk_model_id, fk_file_type_id)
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
            'fk_model_id': fk_model_id
        }

        session.execute(upsert_query, params)
        session.commit()

    except Exception as e:
        session.rollback()
        logging.error(f"An error occurred: {e}")

def upload_qmrf():
    fk_model_id = 1754
    # fk_model_id = 1961
    fk_file_type_id = 1  # QMRF
    session = getSession()
    username = os.getenv("USER_ID", "tmarti02")
    file_name = f"Koc_RF_Model_QMRF_{fk_model_id}.pdf"
    folder = Path(r"C:\Users\tmarti02\OneDrive - Environmental Protection Agency (EPA)\000 Papers\2026 Koc")
    filepath = folder / file_name

    with open(filepath, "rb") as f:
        file_bytes = f.read()

    upload_or_update_model_file_in_db(
        file_bytes, username, fk_model_id, fk_file_type_id, session
    )
    
def update_tester():
    
    # Update the tester page in the database with the specified file from resources
    file_name_in_resources = "test_uvicorn1.html"  # Default: "test_api_882.html"
    file_name_in_db = "default"  # Default: "default"
    description = "The default tester webpage"  # Default: "The default tester webpage"
    update_tester_page(file_name_in_resources, file_name_in_db, description)
    

if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv('../../personal.env')
    
    update_tester()
    # upload_qmrf()
