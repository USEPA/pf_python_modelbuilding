import pickle
import re

from charset_normalizer import is_binary
import pandas as pd
from pandas import ExcelWriter
from sqlalchemy.exc import OperationalError
from xlsxwriter.format import Format
from xlsxwriter.workbook import Workbook
from xlsxwriter.worksheet import Worksheet
from sqlalchemy import URL, Engine, text, create_engine
from sqlalchemy.orm import Session, sessionmaker
import math
import numpy as np
from typing import Optional, Dict, Any, Iterable, Tuple, Union, Literal, List
from xlsxwriter.utility import xl_rowcol_to_cell, xl_col_to_name
import os
import traceback
import json
from sklearn2pmml.pipeline import PMMLPipeline as PMMLPipeline
from sklearn.metrics import confusion_matrix

from model_ws_db_utilities import ModelInitializer
from models.case_studies.run_model_building import runAD, set_hyper_parameters
from models.ModelBuilder import Model
from models.db_utilities.raw_exp_data_db import ExpDataGetter
from models.db_utilities.dataset_utilities_db import getMappedDatapoints
from models.db_utilities.plot_db import upload_or_update_model_file_in_db
from models.db_utilities.model_statistics_db import update_statistic_value
from StatsCalculator import calculate_continuous_statistics, calculate_binary_statistics, calculate_mean_exp_training
from util import predict_constants as pc
from util.units_converter import UnitsConverter
import applicability_domain.applicability_domain_utilities as adu
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from db.project_data_store import get_project_repository, is_mongo_repository
import warnings

import logging
import coloredlogs

logging.getLogger('sqlalchemy').setLevel(logging.ERROR)

logging_level = logging.INFO

level_styles = {
    "debug": {"color": "cyan"},
    "info": {"color": "yellow"},
    "warning": {"color": "red", "bold": True},
    "error": {"color": "white", "background": "red"}
}

coloredlogs.install(level=logging_level, milliseconds=True, level_styles=level_styles,
                    fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)')

load_dotenv("../personal.env")
PROJECT_ROOT = os.getenv("PROJECT_ROOT") or str(Path(__file__).resolve().parents[1])

pd.options.mode.chained_assignment = None  # default='warn'
warnings.filterwarnings("ignore", category=FutureWarning,
                        message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated.*")

# ============================================================
# STORAGE CLASS
# ============================================================


@dataclass
class ModelDataObjects:
    """Container for model data, dataframes, and configurations for Excel generation.
    
    Stores model objects, experimental dataframes, Excel sheet dataframes, query arguments,
    and the DataQuerier instance. Can be initialized with a model_id to auto-populate data
    from the database, or with pre-constructed model and dataframe objects for custom workflows.
    """

    # Model object and metadata (passed to DataQuerier)
    model_id: Optional[int] = None
    model: Optional[Model] = None

    # Pre-constructed dataframes related to the Model object (passed to DataQuerier)
    df_pv: Optional[pd.DataFrame] = None
    df_pv_external: Optional[pd.DataFrame] = None
    df_gmd: Optional[pd.DataFrame] = None
    df_gmd_external: Optional[pd.DataFrame] = None
    experimental_parameters: Optional[pd.DataFrame] = None
    results_dict: Optional[Dict[str, Any]] = None

    # Pre-constructed dataframes for Excel sheets
    cover_sheet_df: Optional[pd.DataFrame] = None
    statistics_df: Optional[pd.DataFrame] = None
    records_df: Optional[pd.DataFrame] = None
    external_records_df: Optional[pd.DataFrame] = None
    records_field_descriptions_df: Optional[pd.DataFrame] = None
    model_descriptors_df: Optional[pd.DataFrame] = None
    model_descriptor_values_df: Optional[pd.DataFrame] = None
    training_cv_predictions_df: Optional[pd.DataFrame] = None
    test_set_predictions_df: Optional[pd.DataFrame] = None
    external_predictions_df: Optional[pd.DataFrame] = None
    superheaders: Optional[dict] = None
    external_superheaders: Optional[dict] = None

    # Optional arguments for queries (passed to DataQuerier)
    query_args: Optional[Dict[str, Any]] = field(default_factory=dict)

    # Optional arguments for transformations (passed to DataTransformer)
    transformation_args: Optional[Dict[str, Any]] = field(default_factory=dict)

    # DataQuerier object to handle queries (best left as None for automatic initialization, but can be pre-constructed)
    data_querier: Optional["DataQuerier"] = None
    repository: Optional[Any] = None

    def __post_init__(self):
        logging.info("Initializing ModelDataObjects...")
        if self.model_id is not None:
            logging.debug(f"model_id provided, initializing using DataQuerier for model_id={self.model_id}...")
            if self.model is not None:
                logging.warning(f"Both model_id and model provided, priority given to model_id, database will be queried for model_id={self.model_id}...")
    
            data_querier = self.data_querier or DataQuerier(model_id=self.model_id, query_args=self.query_args, repository=self.repository)
            self.data_querier = data_querier
            self.repository = data_querier.repository
    
            self.model = data_querier.model
            self.df_pv = data_querier.df_pv
            self.df_pv_external = data_querier.df_pv_external
            self.df_gmd = data_querier.df_gmd
            self.df_gmd_external = data_querier.df_gmd_external
            self.experimental_parameters = data_querier.experimental_parameters
            self.results_dict = data_querier.results_dict
    
            self.cover_sheet_df = data_querier.query_cover_sheet_df()
            self.statistics_df = data_querier.query_statistics_df()
            self.records_df = data_querier.query_records_df()
            self.external_records_df = data_querier.query_external_records_df()
            self.records_field_descriptions_df = DataTransformer.get_records_field_descriptions_df(self.experimental_parameters)
            self.model_descriptors_df = data_querier.query_model_descriptors_df()
            self.model_descriptor_values_df = data_querier.query_model_descriptor_values_df()
            self.training_cv_predictions_df = data_querier.query_training_cv_predictions_df()
            self.test_set_predictions_df = data_querier.query_test_set_predictions_df()
            self.external_predictions_df = data_querier.query_external_predictions_df()
            self.superheaders = DataTransformer.get_superheaders(self.records_df, self.experimental_parameters["Field"].tolist())
            self.external_superheaders = DataTransformer.get_superheaders(self.external_records_df, self.experimental_parameters["Field"].tolist())
    
        elif self.model is not None:
            logging.debug("Initializing with provided model and dataframes...")
            self.model_id = getattr(self.model, "modelId", None)
    
            data_querier = self.data_querier or DataQuerier(
                model=self.model,
                df_pv=self.df_pv,
                df_pv_external=self.df_pv_external,
                df_gmd=self.df_gmd,
                df_gmd_external=self.df_gmd_external,
                experimental_parameters=self.experimental_parameters,
                query_args=self.query_args,
                repository=self.repository,
            )
            self.data_querier = data_querier
            self.repository = data_querier.repository
    
            self.df_pv = data_querier.df_pv
            self.df_pv_external = data_querier.df_pv_external
            self.df_gmd = data_querier.df_gmd
            self.df_gmd_external = data_querier.df_gmd_external
            self.experimental_parameters = data_querier.experimental_parameters
    
            self.cover_sheet_df = data_querier.query_cover_sheet_df()
            self.statistics_df = data_querier.query_statistics_df()
            self.records_df = data_querier.query_records_df()
            self.external_records_df = data_querier.query_external_records_df()
            self.records_field_descriptions_df = DataTransformer.get_records_field_descriptions_df(self.experimental_parameters)
            self.model_descriptors_df = data_querier.query_model_descriptors_df()
            self.model_descriptor_values_df = data_querier.query_model_descriptor_values_df()
            self.training_cv_predictions_df = data_querier.query_training_cv_predictions_df()
            self.test_set_predictions_df = data_querier.query_test_set_predictions_df()
            self.external_predictions_df = data_querier.query_external_predictions_df()
            self.superheaders = DataTransformer.get_superheaders(self.records_df, self.experimental_parameters["Field"].tolist())
            self.external_superheaders = DataTransformer.get_superheaders(self.external_records_df, self.experimental_parameters["Field"].tolist())
    
        else:
            logging.debug("Not initialized with model_id or model, manual initialization required")

# ============================================================
# EXCEL FORMATTING HELPER CLASS
# ============================================================


class ExcelFormatter:
    """Handles Excel formatting, column management, filtering, and layout operations.
    
    Provides static methods for setting column widths, adding filters, managing headers,
    handling accidental formulas, adding subtotals, and creating hyperlinks between sheets.
    """
    
    @staticmethod
    def set_column_width(
        writer: ExcelWriter,
        sheet_name: str,
        df: pd.DataFrame,
        col_width_pad: int=6,
        min_col_width: int=8,
        how: str="header",
        first_col_format: Optional[Format]=None
        ) -> list[int]:
        """Set column widths in Excel sheet based on content.
        
        Args:
            writer: pandas ExcelWriter object.
            sheet_name: Name of the worksheet to format.
            df: DataFrame corresponding to the sheet (used to get column names and widths).
            col_width_pad: Extra padding to add to calculated width. Defaults to 6.
            min_col_width: Minimum width for any column. Defaults to 8.
            how: Strategy for width calculation - 'header' uses header text width, 'full' considers all cell values. Defaults to 'header'.
            first_col_format: Optional cell format to apply to the first column only.
        
        Returns:
            list[int] of column widths.
        """
        worksheet = writer.sheets[sheet_name]
        
        col_widths = []
        for col_idx in range(len(df.columns)):
            if how == "header":
                header_entry = df.columns[col_idx]
                header_width = len(header_entry)
                col_width = max(header_width, min_col_width) + col_width_pad
                col_widths.append(col_width)
                worksheet.set_column(col_idx, col_idx, col_width, first_col_format if col_idx == 0 else None)
            elif how == "full":
                header_entry = df.columns[col_idx]
                header_width = len(str(header_entry))
                col_width = max(header_width, min_col_width)
                max_width = col_width
                for row_idx in range(df.shape[0]):
                    cell_value = df.iloc[row_idx, col_idx]
                    if cell_value is not None:
                        cell_value = str(cell_value)
                        max_width = max(max_width, len(cell_value))
                col_width = max_width + col_width_pad
                col_widths.append(col_width)
                worksheet.set_column(col_idx, col_idx, col_width, first_col_format if col_idx == 0 else None)
        return col_widths
    
    @staticmethod
    def set_sig_figs(
        writer: ExcelWriter,
        sheet_name: str,
        df: pd.DataFrame,
        columns: Optional[list[str]]=None,
        sig_figs: Union[int, str]=3,
        col_widths: Optional[list[int]]=None
        ) -> Optional[pd.DataFrame]:
        """Set numerical columns to have the desired number of significant figures.
        
        Args:
            writer: pandas ExcelWriter object.
            sheet_name: Name of the worksheet to format.
            df: DataFrame corresponding to the sheet (used to get column names and widths).
            columns: A list of columns to apply significant figures to. If None, all numerical columns are formatted.
            sig_figs: Number of significant figures for numerical columns. Defaults to 3.
        """
        if columns is None:
            numerical_types = [np.float64, np.float32, float]
            columns = [col for col in df.columns if df[col].dtype in numerical_types]

        logging.debug(f"Columns:\n\t{df.columns.tolist()}\nTypes:\n\t{df.dtypes.to_dict()}")

        worksheet = writer.sheets[sheet_name]
        workbook = writer.book

        if isinstance(sig_figs, str) and sig_figs == "scientific":
            sig_fig_format = workbook.add_format({"num_format": "0.00E+00"})
        elif isinstance(sig_figs, int):
            sig_fig_format = workbook.add_format({"num_format": "#,##0." + "0" * (sig_figs - 1)})
        else:
            logging.error(f"Invalid sig_figs value: {sig_figs}. sig_figs must be a positive integer, or 'scientific'")

        for col_idx in range(len(df.columns)):
            col_name = df.columns[col_idx]
            if col_name in columns:
                col_width = col_widths[col_idx] if col_widths is not None else 10
                worksheet.set_column(col_idx, col_idx, col_width, sig_fig_format)

    @staticmethod
    def get_header_row(has_subtotals: bool=False, has_superheaders: bool=False) -> int:
        """Get the row number where column headers are located.
        
        Args:
            has_subtotals: Whether the sheet has subtotal rows. Defaults to False.
            has_superheaders: Whether the sheet has superheader rows above headers. Defaults to False.
        
        Returns:
            int: Zero-based row index where headers are located.
        """
        if has_superheaders:
            return 3 if has_subtotals else 1
        return 2 if has_subtotals else 0
    
    @staticmethod
    def get_data_start_row(has_subtotals: bool=False, has_superheaders: bool=False) -> int:
        """Get the row number where data starts (first row after headers).
        
        Args:
            has_subtotals: Whether the sheet has subtotal rows. Defaults to False.
            has_superheaders: Whether the sheet has superheader rows above headers. Defaults to False.
        
        Returns:
            int: Zero-based row index where the first data row is located.
        """
        if has_superheaders:
            return 4 if has_subtotals else 1
        return 3 if has_subtotals else 1

    @staticmethod
    def add_subtotals(writer: ExcelWriter, sheet_name: str, df: pd.DataFrame) -> None:
        """Add SUBTOTAL formulas above table headers to count visible cells per column.
        
        Args:
            writer: pandas ExcelWriter object.
            sheet_name: Name of the worksheet to add subtotals to.
            df: DataFrame whose columns will have subtotal formulas added.
        """
        ws = writer.sheets[sheet_name]
        workbook = writer.book
        nrows, ncols = df.shape
        nrows = max(nrows, 1)  # Ensure at least 1 row

        subtotal_format = workbook.add_format({"num_format": "#,##0"})
        
        for col_idx in range(ncols):
            start_cell = xl_rowcol_to_cell(3, col_idx)
            end_cell = xl_rowcol_to_cell(nrows + 2, col_idx)
            range_str = f"{start_cell}:{end_cell}"
            formula = f"=SUBTOTAL(3,{range_str})"
            ws.write_formula(0, col_idx, formula, subtotal_format)
        
        logging.debug(f"Added SUBTOTAL formulas to {sheet_name} with {ncols} columns")

    @staticmethod
    def add_filter(writer: ExcelWriter, sheet_name: str, df: pd.DataFrame, has_subtotals: bool=False, has_superheaders: bool=False) -> None:
        """Add autofilter dropdown to header row for easy data filtering.
        
        Args:
            writer: pandas ExcelWriter object.
            sheet_name: Name of the worksheet to add filter to.
            df: DataFrame corresponding to the sheet (used to determine data range).
            has_subtotals: Whether the sheet has subtotal rows. Defaults to False.
            has_superheaders: Whether the sheet has superheader rows. Defaults to False.
        """
        ws = writer.sheets[sheet_name]
        nrows, ncols = df.shape
        nrows = max(nrows, 1)  # Ensure at least 1 row
        header_row = ExcelFormatter.get_header_row(has_subtotals=has_subtotals, has_superheaders=has_superheaders)
        data_end_row = nrows + (1 if has_subtotals else 0) + (1 if has_superheaders else 0)
        ws.autofilter(header_row, 0, data_end_row, ncols - 1)

    @staticmethod
    def clean_col_titles(s: str) -> str:
        """Convert snake_case database column names to readable title case.
        
        Args:
            s: Snake_case column name from database (e.g., 'exp_details_ph_str').
        
        Returns:
            str: Cleaned, title-cased column name with special handling for chemical terms (e.g., 'pH', 'SMILES', 'CASRN').
        """
        val = re.sub(r"exp_details_", "", s)
        val = re.sub(r"_str", "", val)
        val = " ".join(val.split("_")).title()
        val = re.sub(r"(\W*)Ph(\W*)", r"\1pH\2", val)
        val = re.sub(r"\sId\s?$", " ID", val)
        val = re.sub(r"\sCid\s?$", " CID", val)
        val = re.sub(r"Qc", "QC", val)
        val = re.sub(r"Url", "URL", val)
        val = re.sub(r"Doi", "DOI", val)
        val = re.sub(r"Dtxsid", "DTXSID", val)
        val = re.sub(r"Dtxrid", "DTXRID", val)
        val = re.sub(r"Dtxcid", "DTXCID", val)
        val = re.sub(r"Casrn", "CASRN", val)
        val = re.sub(r"(\W*)Cas(\W*)", r"\1CAS\2", val)
        val = re.sub(r"Qsar", "QSAR", val)
        val = re.sub(r"Smiles", "SMILES", val)
        val = re.sub(r"Pubchem", "PubChem", val)
        val = re.sub(r"Ad(\W*)", "AD\1", val)
        return val

    @staticmethod
    def handle_accidental_formulas(df: pd.DataFrame, how: str="formula") -> pd.DataFrame:
        """Escape special characters in cells that Excel would interpret as formula starts.
        
        Prevents cells starting with '=', '+', '-', or '@' from being interpreted as formulas.
        
        Args:
            df: DataFrame to process.
            how: Escaping method - 'formula' wraps in ="..." formula, 'quote' prefixes with single quote. Defaults to 'formula'.
        
        Returns:
            pd.DataFrame: DataFrame with escaped formula characters in all cells and column names.
        """
        if how == "formula":
            for col in df.columns:
                df[col] = df[col].apply(
                    lambda x: f'="{x}"' if isinstance(x, str) and x and x[0] in ('=', '+', '-', '@') else x
                )
                if col[0] in ("=", "+", "-", "@"):
                    df = df.rename(columns={col: f'="{col}"'})
        elif how == "quote":
            for col in df.columns:
                df[col] = df[col].apply(
                    lambda x: f"'{x}" if isinstance(x, str) and x and x[0] in ('=', '+', '-', '@') else x
                )
                if col[0] in ("=", "+", "-", "@"):
                    df = df.rename(columns={col: f"'{col}"})
        
        return df
    
    @staticmethod
    def add_hyperlinks_to_sheet(
        writer: pd.ExcelWriter,
        source_sheet: str,
        target_sheet: str,
        df_source: pd.DataFrame,
        df_target: pd.DataFrame,
        link_column: str="Exp Prop ID",
        has_subtotals: bool=True,
        source_has_superheaders: bool=False,
        target_has_superheaders: bool=False
        ) -> None:
        """
        Add hyperlinks from source sheet to target sheet based on a matching column.
        Uses xlsxwriter to add hyperlinks. Avoids needing to close and reopen the file,
        and Windows specific dependencies.
        This approach preserves chart formatting by avoiding openpyxl's file manipulation.
        
        Args:
            writer: Excel writer instance
            source_sheet: Name of the source sheet (e.g., "Training CV Predictions")
            target_sheet: Name of the target sheet (e.g., "Records")
            df_source: Source dataframe (used to verify column exists and get values)
            df_target: Target dataframe (used to create the mapping)
            link_column: Column name to match on (must exist in both dataframes)
        """
        logging.debug(f"Processing hyperlinks for {source_sheet}")
        
        if df_source is None or df_source.empty:
            logging.error(f"Source dataframe {source_sheet} is empty or None. Skipping hyperlinks.")
            return
        
        if link_column not in df_source.columns:
            logging.error(f"Column '{link_column}' not found in source dataframe {source_sheet}.")
            return
        
        if link_column not in df_target.columns:
            logging.error(f"Column '{link_column}' not found in target dataframe {target_sheet}.")
            return
        
        # Get the worksheets
        wb = writer.book
        ws_source = writer.sheets[source_sheet]
                
        # Find the column index in the target sheet for the link_column (1-based for Excel)
        target_link_col_index = df_target.columns.get_loc(link_column) + 1
        target_link_col_letter = xl_rowcol_to_cell(0, target_link_col_index - 1)[0]  # Get the column letter using xlsxwriter utility

        # Create a mapping of link_column values to row numbers in target sheet
        # df_target is 0-indexed, but Excel rows are 1-indexed (with row 1 being header)
        target_row_map = {}
        for idx, val in enumerate(df_target[link_column]):
            excel_row = idx + ExcelFormatter.get_data_start_row(has_subtotals=has_subtotals, has_superheaders=target_has_superheaders) + 1  # Accounts for header and optional subtotal row
            key = str(val).strip() if pd.notna(val) else None
            target_row_map[key] = excel_row
        
        logging.debug(f"Created target mapping with {len(target_row_map)} entries for {target_sheet}")
        logging.debug(f"Target link column: '{link_column}' at Excel column {target_link_col_letter}")
        
        # Find the source column letter for the link column (where we'll add hyperlinks)
        source_link_col_index = df_source.columns.get_loc(link_column) + 1
        source_link_col_letter = xl_rowcol_to_cell(0, source_link_col_index - 1)[0]  # Get the column letter using xlsxwriter utility
        
        # Add hyperlinks to source sheet
        hyperlinks_added = 0
        unmatched_count = 0

        try:
            for src_idx, src_val in enumerate(df_source[link_column]):
                src_val_str = str(src_val).strip() if pd.notna(src_val) else None
                excel_row = src_idx + ExcelFormatter.get_data_start_row(has_subtotals=has_subtotals, has_superheaders=source_has_superheaders) + 1  # Accounts for header and optional subtotal row and superheader row in Records
                
                if src_val_str and src_val_str in target_row_map:
                    target_row = target_row_map[src_val_str]
                    
                    # Create the cell reference for the hyperlink
                    # Format for SubAddress: SheetName!CellAddress (no #)
                    address = f"internal:'{target_sheet}'!{target_link_col_letter}{target_row}"
                    
                    try:
                        # Get the cell range in the source sheet using Excel's Range method
                        cell_range = f"{source_link_col_letter}{excel_row}"
                        
                        # Add the hyperlink using Excel COM API
                        screen_tip = f"Link to {target_sheet} Row {target_row}"

                        # Catch UserWarning from xlsxwriter when hyperlink limit is exceeded
                        with warnings.catch_warnings(record=True) as w:
                            warnings.simplefilter("always")
                            ws_source.write_url(cell_range, url=address, string=src_val_str, tip=screen_tip)
                            
                            # Check if a UserWarning about hyperlinks was raised
                            if w and any(issubclass(warning.category, UserWarning) for warning in w):
                                logging.warning(f"Hyperlink limit exceeded in {source_sheet}. Maximum hyperlinks reached. Skipping remaining {len(df_source) - src_idx} rows.")
                                # Count remaining unmatched cells and exit loop
                                unmatched_count += sum(1 for idx in range(src_idx, len(df_source)) if str(df_source[link_column].iloc[idx]).strip() in target_row_map)
                                break

                        hyperlinks_added += 1
                    except Exception as e:
                        logging.warning(f"Failed to write hyperlink for {source_sheet} row {excel_row}: {e}")
                else:
                    unmatched_count += 1
        
        except Exception as e:
            logging.error(f"Error adding hyperlinks: {e}")
        
        logging.debug(f"Added {hyperlinks_added} hyperlinks from {source_sheet} to {target_sheet} ({unmatched_count} unmatched)")

# ============================================================
# CHART BUILDER HELPER CLASS
# ============================================================


class ChartBuilder:
    """Handles chart creation and axis calculations for prediction plots.
    
    Provides static methods for creating scatter plots with equal axes, calculating optimal
    axis bounds with padding, and computing nice integer tick spacing for chart axes.
    """
    
    @staticmethod
    def nice_integer_major_unit(span: int, target_ticks: int=5) -> int:
        """Calculate a nice integer major unit for chart axis tick spacing.
        
        Args:
            span: The range of values on the axis.
            target_ticks: Desired number of tick marks. Defaults to 5.
        
        Returns:
            int: A nice round number for axis tick spacing (e.g., 1, 2, 5, 10, 50, etc.).
        """
        raw = max(1, int(math.ceil(span / max(1, target_ticks))))
        exp = int(math.floor(math.log10(raw))) if raw > 0 else 0
        base = raw / (10 ** exp)
        if base <= 1:
            step_base = 1
        elif base <= 2:
            step_base = 2
        elif base <= 5:
            step_base = 5
        else:
            step_base = 10
        return int(step_base * (10 ** exp))

    @staticmethod
    def compute_equal_axis_bounds(
        x_values: Iterable[float],
        y_values: Iterable[float],
        pad_ratio: float=0.02,
        integer_ticks: bool=True,
        log_plot: bool=True,
        target_ticks: int=5,
    ) -> Tuple[float, float, Optional[float]]:
        """Calculate equal bounds for both axes of a scatter plot with padding.
        
        Ensures both axes span the same range (min to max) for unbiased visual comparison.
        
        Args:
            x_values: X-axis values (numeric).
            y_values: Y-axis values (numeric).
            pad_ratio: Fraction of data range to use for padding. Defaults to 0.02 (2%).
            integer_ticks: Whether to round bounds to integers. Defaults to True.
            log_plot: Whether plot uses logarithmic scale. Defaults to True.
            target_ticks: Desired number of tick marks on axis. Defaults to 5.
        
        Returns:
            Tuple[float, float, Optional[float]]: (min_bound, max_bound, major_unit) where major_unit is None for log plots.
        """
        xs = [float(v) for v in x_values if v is not None and v == v]
        ys = [float(v) for v in y_values if v is not None and v == v]
        if not xs or not ys:
            raise ValueError("No numeric values provided for axis scaling.")
    
        mn = min(min(xs), min(ys))
        mx = max(max(xs), max(ys))
    
        if mn == mx:
            mn -= 0.5
            mx += 0.5
        else:
            span = mx - mn
            mn -= span * pad_ratio
            mx += span * pad_ratio
    
        if integer_ticks:
            int_min = math.floor(mn)
            int_max = math.ceil(mx)
            if int_min == int_max:
                int_min -= 1
                int_max += 1
            if log_plot:
                major_unit = 1
            else:
                major_unit = ChartBuilder.nice_integer_major_unit(int_max - int_min, target_ticks=target_ticks)
            
            return float(int_min), float(int_max), float(major_unit)
    
        return mn, mx, None
    
    @staticmethod
    def get_min_max(unit_name: str, exps: Iterable[float], preds: Iterable[float]) -> Tuple[float, float]:
        min_value = min(min(exps), min(preds))
        max_value = max(max(exps), max(preds))
        # Check if "log" is in unit_name
        if "log" in unit_name.lower():
            min_int = int(np.floor(min_value))
            max_int = int(np.ceil(max_value))
            # Determine if padding is needed
            if (min_value - min_int) < 0.5:
                min_value = min_int - 1
            else:
                min_value = min_int
            if (max_int - max_value) < 0.5:
                max_value = max_int + 1
            else:
                max_value = max_int
                        
        elif unit_name == "°C":
            min_value = (np.floor(min_value / 50) * 50) - 50
            max_value = (np.ceil(max_value / 50) * 50) + 50
        
        else:
            padding = (max_value - min_value) * 0.05
            min_value -= padding
            max_value += padding
            
        return (min_value, max_value)
    
    @staticmethod
    def get_major_unit(unit_name: str, min_limit: int, max_limit: int) -> int:
        """Get the major tick unit for the axis.
        
        Args:
            unit_name: 
            min_limit: 
            max_limit: 

        Returns:
            int: The major tick unit for the axis.
        """
        if "log" in unit_name.lower():
            return 1
        else:
            return (max_limit - min_limit) // 5

    @staticmethod
    def add_scatter_plot(
        workbook: Workbook,
        sheet_name: str,
        sheet_name_plot: str,
        worksheet: Worksheet,
        worksheet_plot: Worksheet,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        x_col_idx: int,
        y_col_idx: int,
        x_col_name: str,
        y_col_name: str,
        property_name: Optional[str],
        property_units: str,
        nrows: int,
        data_start_row: int,
        yx_offset_rows: int,
        chart_size_px: int
    ) -> None:
        """Add a scatter plot of the data to the plot sheet.
        Called in add_plot if is_binary = False.

        Args:
            workbook: The Excel workbook object.
            sheet_name: The name of the data sheet.
            sheet_name_plot: The name of the plot sheet.
            worksheet: The worksheet object for the data sheet.
            worksheet_plot: The worksheet object for the plot sheet.
            df: The DataFrame containing the data.
            x_col: The column name for the x-axis data.
            y_col: The column name for the y-axis data.
            x_col_idx: The index of the x-axis column.
            y_col_idx: The index of the y-axis column.
            x_col_name: The name of the x-axis column.
            y_col_name: The name of the y-axis column.
            property_name: The name of the property being plotted.
            property_units: The units of the property being plotted.
            nrows: The number of rows of data to plot.
            data_start_row: The row where the data starts.
            yx_offset_rows: The number of rows to offset the y-axis data.
            chart_size_px: The size of the chart in pixels.
        """
        mn, mx = ChartBuilder.get_min_max(unit_name=property_units, exps=df[x_col], preds=df[y_col])
        major_unit = ChartBuilder.get_major_unit(unit_name=property_units, min_limit=mn, max_limit=mx)
        
        chart = workbook.add_chart({"type":"scatter", "subtype":"straight_with_markers"})
        title = f"{sheet_name} for {property_name}" if property_name is not None else f"{y_col.capitalize()} vs {x_col.capitalize()}"
        title_len = len(title)
        title_font_size = 18 - 2 * (title_len // 20)
        # series_name = f"{y_col.capitalize()} vs {x_col.capitalize()}"
        series_name = f"Predicted vs Observed"
        chart.set_title({
            "name": title,
            "overlay": False,
            "name_font": {
                "size": title_font_size
            }
            })
        chart.set_style(10)
        
        data_end_row = data_start_row + nrows - 1
        chart.add_series({
                "name":series_name,
                "categories":[sheet_name, data_start_row, x_col_idx, data_end_row, x_col_idx],
                "values":[sheet_name, data_start_row, y_col_idx, data_end_row, y_col_idx],
                "marker":{
                    "type":"circle",
                    "size":6,
                    "border":{
                        "color":"#000000",
                        "width": 0.25
                        }
                    },
                "line":{
                    "none":True
                    }
                })
        
        yx_format = workbook.add_format({"num_format": ";;;"})

        yx_row_start = data_end_row + 1 + yx_offset_rows
        worksheet.write_number(yx_row_start, x_col_idx, mn, yx_format)
        worksheet.write_number(yx_row_start, y_col_idx, mn, yx_format)
        worksheet.write_number(yx_row_start + 1, x_col_idx, mx, yx_format)
        worksheet.write_number(yx_row_start + 1, y_col_idx, mx, yx_format)
        
        chart.add_series({
                "name":"y = x",
                "categories":[sheet_name, yx_row_start, x_col_idx, yx_row_start + 1, x_col_idx],
                "values":[sheet_name, yx_row_start, y_col_idx, yx_row_start + 1, y_col_idx],
                "marker":{"type":"none"},
                "line":{"color":"#1f4e79", "width":2.25}})
        
        x_axis_label = x_col if property_units is None else f"{x_col_name} ({property_units})"
        x_axis_opts = {
            "name":x_axis_label,
            "min":mn, "max":mx,
            "num_format":"0",
            "crossing": "min",
            "major_gridlines":{"visible":False},
            "minor_gridlines":{"visible":False}}
        y_axis_label = y_col if property_units is None else f"{y_col_name} ({property_units})"
        y_axis_opts = {
            "name":y_axis_label,
            "min":mn, "max":mx,
            "num_format":"0",
            "crossing": "min",
            "major_gridlines":{"visible":False},
            "minor_gridlines":{"visible":False}}
        if major_unit is not None:
            x_axis_opts["major_unit"] = major_unit
            y_axis_opts["major_unit"] = major_unit
        
        chart.set_x_axis(x_axis_opts)
        chart.set_y_axis(y_axis_opts)
                
        chart.set_size({"width":chart_size_px, "height":chart_size_px})
        chart.set_plotarea({
                "fill":{"none":True},
                "border":{"color":"#666666", "width":1.0},
                "layout":{
                    "x":0.12,
                    "y":0.10,
                    "width":0.84,
                    "height":0.80}})
        # chart.set_legend({
        #         "overlay":True,
        #         "layout":{"x":0.7, "y":0.75, "width":0.25, "height":0.1}})
        
        chart.set_legend({
            "overlay": True,
            "layout": {
                "x": 0.6, "y": 0.70, "width": 0.35, "height": 0.12
            }
        })
        
        if sheet_name == sheet_name_plot:
            chart_start_col = len(df.columns)
            chart_position = xl_rowcol_to_cell(data_start_row, chart_start_col)
            worksheet_plot.insert_chart(chart_position, chart, {"x_offset":20, "y_offset":10})
        else:
            worksheet_plot.insert_chart(0, 0, chart, {'x_scale': 1.0, 'y_scale': 1.0})
    
    # @staticmethod
    # def add_confusion_matrix(
    #     workbook: Workbook,
    #     sheet_name: str,
    #     sheet_name_plot: str,
    #     worksheet: Worksheet,
    #     worksheet_plot: Worksheet,
    #     df: pd.DataFrame,
    #     x_col: str,
    #     y_col: str,
    #     x_col_idx: int,
    #     y_col_idx: int,
    #     x_col_name: str,
    #     y_col_name: str,
    #     property_name: Optional[str],
    #     property_units: str,
    #     nrows: int,
    #     data_start_row: int,
    #     yx_offset_rows: int,
    #     chart_size_px: int
    # ) -> None:
    #     """Add a confusion matrix for binary or 3-class classification models."""
    #
    #     # Keep only valid rows
    #     y_true = pd.to_numeric(df[x_col], errors="coerce")
    #     y_pred = pd.to_numeric(df[y_col], errors="coerce")
    #
    #     print(y_pred)
    #
    #
    #     valid = y_true.notna() & y_pred.notna()
    #     y_true = y_true[valid].astype(int)
    #     y_pred = y_pred[valid].astype(int)
    #
    #     classes = sorted(set(y_true.unique()).union(set(y_pred.unique())))
    #
    #     if len(classes) not in (2, 3):
    #         raise ValueError(
    #             f"Expected 2 or 3 classes, got {classes}"
    #         )
    #
    #     # Build confusion matrix
    #     cm = pd.crosstab(y_true, y_pred, rownames=["Experimental"], colnames=["Predicted"])
    #     cm = cm.reindex(index=classes, columns=classes, fill_value=0)
    #
    #     # Worksheet layout
    #     chart_start_col = len(df.columns)
    #     worksheet.set_column(chart_start_col + 1, chart_start_col + 4, 18)
    #
    #     centered = workbook.add_format({"align": "center", "valign": "vcenter", "bold": True})
    #     green = workbook.add_format({"fg_color": "#00B04F", "align": "center", "valign": "vcenter"})
    #     red = workbook.add_format({"fg_color": "#FF0000", "align": "center", "valign": "vcenter"})
    #
    #     freq_row_start = 0
    #     freq_col_start = chart_start_col + 2
    #
    #     worksheet.write_string(freq_row_start, freq_col_start - 1, "Confusion Matrix", centered)
    #
    #     # Column headers
    #     for j, cls in enumerate(classes):
    #         worksheet.write_string(freq_row_start, freq_col_start + j, f"Predicted {cls}", centered)
    #
    #     # Row headers and matrix values
    #     for i, cls_i in enumerate(classes):
    #         worksheet.write_string(freq_row_start + i + 1, freq_col_start - 1, f"Experimental {cls_i}", centered)
    #
    #         for j, cls_j in enumerate(classes):
    #             val = int(cm.loc[cls_i, cls_j])
    #             fmt = green if i == j else red
    #             worksheet.write_number(freq_row_start + i + 1, freq_col_start + j, val, fmt)

    @staticmethod
    def add_confusion_matrix(
        workbook: Workbook,
        sheet_name: str,
        sheet_name_plot: str,
        worksheet: Worksheet,
        worksheet_plot: Worksheet,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        x_col_idx: int,
        y_col_idx: int,
        x_col_name: str,
        y_col_name: str,
        property_name: Optional[str],
        property_units: str,
        nrows: int,
        data_start_row: int,
        yx_offset_rows: int,
        chart_size_px: int
    ) -> None:
        """Add a confusion matrix for binary or 3-class classification models.
    
        - For 2-class problems:
            * y_pred may be {0,1}
            * or probabilities in [0,1], converted using threshold 0.5
        - For 3-class problems:
            * y_pred must be integer class labels {0,1,2}
        """
    
        def to_labels(series: pd.Series, is_binary_pred: bool) -> pd.Series:
            s = pd.to_numeric(series, errors="coerce")
            if is_binary_pred:
                # If values look like probabilities, threshold them.
                # If already integer labels 0/1, this still works.
                s = s.where(s.isna(), (s >= 0.5).astype(int))
            return s
    
        # Convert to numeric
        y_true_raw = pd.to_numeric(df[x_col], errors="coerce")
        y_pred_raw = pd.to_numeric(df[y_col], errors="coerce")
    
        # Keep rows where true label exists; prediction handled later
        valid = y_true_raw.notna() & y_pred_raw.notna()
        y_true_raw = y_true_raw[valid]
        y_pred_raw = y_pred_raw[valid]
    
        # Determine class structure from y_true
        true_classes = sorted(set(y_true_raw.dropna().astype(int).unique()))
        n_classes = len(true_classes)
    
        if n_classes not in (2, 3):
            raise ValueError(f"Expected 2 or 3 classes in y_true, got {true_classes}")
    
        # Handle predictions
        if n_classes == 2:
            # binary: allow either labels or probabilities
            y_true = y_true_raw.astype(int)
            y_pred = y_pred_raw.copy()
    
            # If predictions are probabilities, threshold them.
            # Also safe for 0/1 integer predictions.
            # If there are values outside [0,1], keep them as-is? Here we force labels.
            if y_pred.dropna().between(0, 1).all():
                y_pred = (y_pred >= 0.5).astype(int)
            else:
                # assume already labels
                y_pred = y_pred.astype(int)
    
            labels = [0, 1]
    
        else:
            # 3-class: predictions should be class labels 0/1/2
            y_true = y_true_raw.astype(int)
            y_pred = y_pred_raw.astype(int)
            labels = [0, 1, 2]
    
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels)
    
        # Worksheet layout
        chart_start_col = len(df.columns)
        worksheet.set_column(chart_start_col + 1, chart_start_col + 4, 18)
    
        centered = workbook.add_format({"align": "center", "valign": "vcenter", "bold": True})
        green = workbook.add_format({"fg_color": "#00B04F", "align": "center", "valign": "vcenter"})
        red = workbook.add_format({"fg_color": "#FF0000", "align": "center", "valign": "vcenter"})
    
        freq_row_start = 0
        freq_col_start = chart_start_col + 2
    
        worksheet.write_string(freq_row_start, freq_col_start - 1, "Confusion Matrix", centered)
    
        # Column headers
        for j, cls in enumerate(labels):
            worksheet.write_string(freq_row_start, freq_col_start + j, f"Predicted {cls}", centered)
    
        # Row headers and matrix values
        for i, cls_i in enumerate(labels):
            worksheet.write_string(freq_row_start + i + 1, freq_col_start - 1, f"Experimental {cls_i}", centered)
    
            for j, cls_j in enumerate(labels):
                val = int(cm[i, j])
                fmt = green if i == j else red
                worksheet.write_number(freq_row_start + i + 1, freq_col_start + j, val, fmt)

    @staticmethod
    def add_plot(
        writer: ExcelWriter,
        workbook: Workbook,
        sheet_name: str,
        sheet_name_plot: str,
        df: pd.DataFrame,
        is_binary: bool=False,
        x_col: Optional[str]=None,
        y_col: Optional[str]=None,
        chart_size_px: int=520,
        pad_ratio: float=0.02,
        integer_ticks: bool=True,
        log_plot: bool=True,
        yx_offset_rows: int=3,
        property_name: Optional[str]=None,
        property_units: Optional[str]=None,
        has_subtotals: bool=False,
        has_superheaders: bool=False) -> None:
        """Add a scatter plot comparing predicted vs observed/experimental values.
        
        Creates a square scatter plot with equal axes, data points, and y=x reference line.
        
        Args:
            writer: pandas ExcelWriter object.
            workbook: xlsxwriter workbook object.
            sheet_name: Name of worksheet containing the data.
            sheet_name_plot: Name of worksheet where chart will be inserted.
            df: DataFrame with data columns.
            is_binary: Whether the data is binary. Defaults to False.
            x_col: Column name for x-axis ('Exp', 'Observed', etc.). Defaults to 'Exp'.
            y_col: Column name for y-axis ('Pred', 'Predicted', etc.). Defaults to 'Pred'.
            chart_size_px: Square chart size in pixels. Defaults to 520.
            pad_ratio: Axis padding as fraction of data range. Defaults to 0.02.
            integer_ticks: Use integer-based tick spacing. Defaults to True.
            log_plot: Use log scale (affects tick calculation). Defaults to True.
            yx_offset_rows: Empty rows between data and y=x reference line points. Defaults to 3.
            property_name: Property name for chart title (e.g., 'log Koc'). Defaults to None.
            property_units: Property units for axis labels (e.g., 'mg/L'). Defaults to None.
            has_subtotals: Whether data rows include subtotal formulas. Defaults to False.
            has_superheaders: Whether sheet has superheader rows. Defaults to False.
        """
        if df is None or df.empty:
            logging.error(f"DataFrame for {sheet_name} is None or empty, skipping plot creation")
            return

        worksheet = writer.sheets[sheet_name]
        worksheet_plot = writer.sheets[sheet_name_plot]
        nrows = len(df)
        
        data_start_row = ExcelFormatter.get_data_start_row(has_subtotals=has_subtotals, has_superheaders=has_superheaders)
        
        if x_col is None:
            x_col = f"Observed ({property_units})"
            x_col_name = "Experimental"
        elif x_col == "Exp":
            x_col_name = "Experimental"
        elif x_col == f"Observed ({property_units})":
            x_col_name = "Experimental"
        else:
            x_col_name = x_col
        if y_col is None:
            y_col = f"Predicted ({property_units})"
            y_col_name = "Predicted"
        elif y_col == "Pred":
            y_col_name = "Predicted"
        elif y_col == f"Predicted ({property_units})":
            y_col_name = "Predicted"
        else:
            y_col_name = y_col
        try:
            x_col_idx = df.columns.get_loc(x_col)
            y_col_idx = df.columns.get_loc(y_col)
        except KeyError as e:
            logging.error(f"Dataframe columns:\n\t{list(df.columns)}")
            raise ValueError(f"Column not found: {e}")

        if not is_binary:
            ChartBuilder.add_scatter_plot(workbook, sheet_name, sheet_name_plot, worksheet, worksheet_plot, df, x_col, y_col, x_col_idx, y_col_idx, x_col_name, y_col_name, property_name, property_units, nrows, data_start_row, yx_offset_rows, chart_size_px)
        else:
            ChartBuilder.add_confusion_matrix(workbook, sheet_name, sheet_name_plot, worksheet, worksheet_plot, df, x_col, y_col, x_col_idx, y_col_idx, x_col_name, y_col_name, property_name, property_units, nrows, data_start_row, yx_offset_rows, chart_size_px)

# ============================================================
# DATA QUERIER HELPER CLASS
# ============================================================


class DataQuerier:
    """Handles database connections and data retrieval for models and experimental data.
    
    Manages SQLAlchemy engine/session creation, model queries, property value retrieval,
    descriptor value retrieval, and all sheet dataframe generation. Can be initialized with
    pre-loaded data for custom workflows or configured to query the database on-demand.
    """
    
    def __init__(
            self,

            model_id: Optional[int] = None,
            engine: Optional[Engine] = None,
            session: Optional[Session] = None,
            query_args: Optional[dict[str, dict[str, Any]]] = None,
            model: Optional[Model] = None,
            df_pv: Optional[pd.DataFrame] = None,
            df_pv_external: Optional[pd.DataFrame] = None,
            df_gmd: Optional[pd.DataFrame] = None,
            df_gmd_external: Optional[pd.DataFrame] = None,
            experimental_parameters: Optional[pd.DataFrame] = None,
            repository: Optional[Any] = None,
        ):
        """Initialize DataQuerier for database access and data retrieval.

        Either a model_id or a model object should be passed at initialization.
        
        Args:
            model_id: Database ID of the model. Defaults to None.
            engine: SQLAlchemy engine for database connection. If None, creates new engine from environment variables.
            session: SQLAlchemy session for queries. If None, creates new session from engine.
            query_args: Dictionary of query argument sets for different query methods. Defaults to empty dict.
            model: Pre-loaded Model object (if None, will be queried from database).
            df_pv: Pre-loaded property values dataframe (if None, will be queried from database).
            df_pv_external: Pre-loaded external dataset property values (if None, will be queried from database).
            df_gmd: Pre-loaded descriptor values dataframe (if None, will be queried from database).
            df_gmd_external: Pre-loaded external dataset descriptor values (if None, will be queried from database).
        """
        self.model_id = model_id

        if repository is None and is_mongo_repository(session):
            repository = session
        if repository is None and session is None and engine is None:
            repository_options = {"version": getattr(model, "_project_data_version", None)}
            if model is not None:
                repository_options["split_revision"] = getattr(model, "_project_split_revision", None)
            repository = get_project_repository(**repository_options)
        self.repository = repository
        if is_mongo_repository(repository):
            self.engine = None
            self.session = repository
        else:
            self.engine = engine or DataQuerier.getEngine()
            self.session = session or DataQuerier.getSession(self.engine)

        self.model = model
        self.dataset_name = None
        self.dataset_name_external = None

        self.df_pv = df_pv
        self.df_pv_external = df_pv_external
        self.df_gmd = df_gmd
        self.df_gmd_external = df_gmd_external
        self.results_dict = None

        self.experimental_parameters = experimental_parameters

        self.query_args = query_args if query_args is not None else {}

        self.post_init()

    def post_init(self):
        logging.info("Initializing DataQuerier...")
        self.model = self.query_model()
        if self.model is not None:
            self.dataset_name = getattr(self.model, "datasetName", None)
            self.dataset_name_external = getattr(self.model, "external_dataset_name", None)

        if self.dataset_name_external is None:
            logging.warning(f"Provided model for dataset {self.dataset_name} has no external dataset name. External set queries will be skipped.")
        
        self.query_df_pv(**self.query_args.get("query_df_pv", {}), external=False)
        self.query_df_pv(**self.query_args.get("query_df_pv", {}), external=True)
        self.query_df_gmd(external=False)
        self.query_df_gmd(external=True)
        self.query_experimental_parameters()
        try:
            if self.model_id is not None:
                self.query_results_dict()
        except Exception as e:
            logging.error(f"Failed to query results dictionary: {e}")

    @staticmethod
    def getEngine(connect_args: Optional[dict]={}) -> Engine:
        """Create SQLAlchemy engine for PostgreSQL connection.
        
        Uses environment variables for database credentials:
            DEV_QSAR_USER, DEV_QSAR_PASS, DEV_QSAR_HOST, DEV_QSAR_PORT, DEV_QSAR_DATABASE
        
        Args:
            connect_args: Additional arguments to pass to URL.create(). Defaults to empty dict.
        
        Returns:
            Engine: SQLAlchemy engine configured for PostgreSQL connection.
        """
        backend = os.getenv("PREDICTOR_DATA_BACKEND", "mongo").lower()
        if backend == "mongo":
            return None
        if backend not in {"postgres", "postgresql", "sql"}:
            raise ValueError("PREDICTOR_DATA_BACKEND must be mongo or postgres")
        connect_url = URL.create(
            # drivername='postgresql+psycopg2',
            # username=os.getenv('DEV_QSAR_USER'),
            # password=os.getenv('DEV_QSAR_PASS'),
            # host=os.getenv('DEV_QSAR_HOST', 'localhost'),
            # port=os.getenv('DEV_QSAR_PORT', 5432),
            # database=os.getenv('DEV_QSAR_DATABASE'),
            drivername='postgresql+psycopg2',
            username=os.getenv('POSTGRES_USER'),
            password=os.getenv('POSTGRES_PASSWORD'),
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=os.getenv('POSTGRES_PORT', 5432),
            database=os.getenv('POSTGRES_DB'),
            **connect_args
        )
        engine = create_engine(connect_url, echo=False)
        
        return engine

    @staticmethod
    def getSession(engine: Engine=None) -> Session:
        """Create SQLAlchemy session for database queries.
        
        Args:
            engine: SQLAlchemy engine instance. If None, creates new engine.
        
        Returns:
            Session: SQLAlchemy session object for executing queries.
        """
        if is_mongo_repository(engine):
            return engine
        repository = get_project_repository()
        if repository is not None:
            return repository
        if engine is None:
            engine = DataQuerier.getEngine()
        Session = sessionmaker(bind=engine)
        session = Session()
        return session
    
    @staticmethod
    def get_current_user_id():
        user_id = os.getenv("USER_ID")
        if user_id is None:
            logging.warning("USER_ID environment variable is not set, falling back to default (tmarti02)")
            user_id = "tmarti02"
        return user_id

    def ensure_session(self) -> Session:
        if is_mongo_repository(self.repository):
            return self.repository
        session = self.session
        try:
            # cheap no-op to force a DB round trip
            session.execute(text("SELECT 1"))
            return session
        except OperationalError:
            try:
                session.close()
            except Exception:
                pass
            session = DataQuerier.getSession(self.engine)
            self.session = session
            return session

    @staticmethod
    def ensure_static_session(session):
        if is_mongo_repository(session):
            return session
        try:
            # cheap no-op to force a DB round trip
            session.execute(text("SELECT 1"))
            return session
        except OperationalError:
            try:
                session.close()
            except Exception:
                pass
            return DataQuerier.getSession()
    
    @staticmethod
    def get_average_within_chemical_std(
        df_pv: pd.DataFrame,
        property_name: str,
        smiles_col: str="canon_qsar_smiles",
        value_col: str="prop_value",
        units_col: str="prop_unit",
        qsar_units_col: str="qsar_property_unit",
        mol_weight_col: str="mapped_mol_weight"
    ) -> float:
        """
        Compute the average standard deviation of prop_value across chemicals.

        For each unique chemical (identified by canon_qsar_smiles), this computes the
        standard deviation of prop_value, then returns the mean of those
        standard deviations across all chemicals.

        Chemicals with fewer than 2 non-null values are ignored because std cannot
        be computed meaningfully for them.

        Args:
            df_pv: Property-values dataframe.
            smiles_col: Column identifying each chemical.
            value_col: Column containing the property values.
            units_col: Column containing the property units.
            qsar_units_col: Column containing the QSAR units.
        Returns:
            float: Average within-chemical standard deviation, or np.nan if not computable.
        """
        if df_pv is None or df_pv.empty:
            return np.nan

        required_cols = {smiles_col, value_col, units_col, qsar_units_col}
        missing = required_cols - set(df_pv.columns)
        if missing:
            raise ValueError(f"df_pv is missing required columns: {missing}")

        # Ensure numeric values and drop rows where key fields are missing
        temp = df_pv[[smiles_col, value_col, units_col, qsar_units_col, mol_weight_col]].copy()
        temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
        temp = temp.dropna(subset=[smiles_col, value_col, units_col, qsar_units_col])

        # temp[value_col] = temp.groupby(smiles_col, group_keys=False).apply(
        #     lambda g: DataQuerier._convert_series_to_qsar_units(
        #         g[value_col], g[units_col].iloc[0], g[qsar_units_col].iloc[0]
        #     )
        # )

        uc = UnitsConverter()
        temp[value_col] = temp.apply(
            lambda row: uc.convert_units(
                property_name=property_name,
                value=row[value_col],
                unit_name=row[units_col],
                final_unit_name=row[qsar_units_col],
                chemical_id=row[smiles_col],
                molecular_weight=row[mol_weight_col]
            ), axis=1
        )

        temp = temp.dropna(subset=[value_col])

        # Compute std dev per chemical; ignore groups with fewer than 2 values or no variation in values
        per_chem_std = (
            temp.groupby(smiles_col)[value_col]
            .std(ddof=0)
            .dropna()
        )
        per_chem_std = per_chem_std[per_chem_std > 0]  # Exclude zero std devs (no variation)

        return float(per_chem_std.mean()) if not per_chem_std.empty else np.nan

    def query_model(self) -> Optional[Model]:
        """Query the database for the model object.
        
        Returns:
            Optional[Model]: Model object with all properties and data, or None if query fails.
        """
        if self.model is not None:
            return self.model

        try: 
            logging.debug(f"Loading model {self.model_id} from database")
            initializer: ModelInitializer = ModelInitializer()
            if is_mongo_repository(self.repository):
                model = initializer.initModel(self.model_id, repository=self.repository)
            else:
                model = initializer.initModel(self.model_id)
            logging.debug(f"Done loading model {self.model_id} from database")
            
            if model is None:
                logging.error(f"Failed to load model {self.model_id}")
                return None

            # Trim out rows from the external set that are in the training/test set
            if getattr(model, "dataset_name_external", False):
                model.df_dsstoxRecords_external = model.df_dsstoxRecords_external[~model.df_dsstoxRecords_external.canonicalSmiles.isin(model.df_dsstoxRecords.canonicalSmiles)]
                model.df_external = model.df_external[~model.df_external.ID.isin(model.df_dsstoxRecords.canonicalSmiles)]
                model.df_preds_external = model.df_preds_external[~model.df_preds_external.canon_qsar_smiles.isin(model.df_dsstoxRecords.canonicalSmiles)]
                model.num_external = model.df_external.shape[0] if model.df_external is not None else 0

            self.model = model
            return model
        
        except Exception as e:
            if is_mongo_repository(self.repository):
                raise
            logging.error(f"Error retrieving model {self.model_id}: {e}")
            traceback.print_exc()
            return None

    def query_df_pv(self, external: bool=False, snapshot_id: int=4, duplicate_strategy: str="id_suffix") -> Optional[pd.DataFrame]:
        if external and self.df_pv_external is not None:
            return self.df_pv_external
        elif external and getattr(self.model, "_external_source_records_unavailable", False):
            return None
        elif external and self.dataset_name_external is not None:
            dataset_name = self.dataset_name_external
        elif external and self.dataset_name_external is None:
            logging.debug("Provided model has no external dataset provided, skipping initialization of external df_pv")
            return None
        elif not external and self.df_pv is not None:
            return self.df_pv
        elif not external and self.dataset_name is not None:
            dataset_name = self.dataset_name
        else:
            logging.error("Must set dataset_name on DataQuerier object prior to querying df_pv")
            return None
    
        try:
            logging.debug(f"Loading df_pv for {dataset_name} from database")
            edg = ExpDataGetter()
            df_pv, _ = edg.get_mapped_property_values(
                self.ensure_session(), dataset_name, snapshot_id, duplicate_strategy=duplicate_strategy
            )
            logging.debug(f"Done loading df_pv for {dataset_name} from database")
    
            if df_pv is None or df_pv.empty:
                logging.warning(f"Query for df_pv for {dataset_name} returned empty dataframe")
                return None
    
            if external:
                try:
                    if self.df_pv is not None and "canon_qsar_smiles" in self.df_pv.columns:
                        df_pv = df_pv[~df_pv.canon_qsar_smiles.isin(self.df_pv.canon_qsar_smiles)]
                except AttributeError:
                    logging.warning("Training dataset not initialized prior to external dataset, cannot trim external dataset")
                self.df_pv_external = df_pv
            else:
                self.df_pv = df_pv
    
            return df_pv
    
        except Exception as e:
            if is_mongo_repository(self.repository):
                raise
            logging.error(f"Error retrieving df_pv for {dataset_name}: {e}")
            traceback.print_exc()
            return None

    def query_df_gmd(self, external: bool=False) -> Optional[pd.DataFrame]:
        """Query descriptor values (molecular properties) dataframe from the database.
        
        Args:
            external: If False, retrieves training dataset descriptors; if True, retrieves external dataset descriptors. Defaults to False.
        
        Returns:
            Optional[pd.DataFrame]: Descriptor values dataframe (GMD), or None if query fails.
        """
        if external and self.df_gmd_external is not None:
            # If external df_gmd already initialized, return it immediately
            return self.df_gmd_external
        elif external and getattr(self.model, "_external_source_records_unavailable", False):
            self.df_gmd_external = self._embedded_external_mapping()
            return self.df_gmd_external
        elif external and self.dataset_name_external is not None:
            # If external df_gmd not already initialized and model has an external dataset, prepare to query it
            dataset_name = self.dataset_name_external
        elif external and self.dataset_name_external is None:
            # If external df_gmd not already initialized and model doesn't have an external dataset, return nothing
            logging.debug("Provided model has no external dataset provided, skipping initialization of external GMD\n\t(If this is not desired, set dataset_name_external on the DataQuerier object before running query_df_gmd with external = True)")
            return None
        elif not external and self.df_gmd is not None:
            # If df_gmd already initialized, return it immediately
            return self.df_gmd
        elif not external and self.dataset_name is not None:
            # If df_gmd not already initialized, prepare to query it from the dataset name
            dataset_name = self.dataset_name
        else:
            # If none of the above cases occurred, there is some kind of error
            logging.error("Must set dataset_name on DataQuerier object prior to querying GMD")
            return None
        
        try:
            logging.debug(f"Loading df_gmd for {dataset_name} from database")
            df_gmd = getMappedDatapoints(self.ensure_session(), dataset_name)
            logging.debug(f"Done loading df_gmd for {dataset_name} from database")
            
            if df_gmd is None:
                logging.error(f"Failed to query df_gmd for {dataset_name}")
                return None
            if df_gmd.empty:
                logging.warning(f"Query for df_gmd for {dataset_name} returned empty dataframe")
                return None

            if external:
                try:
                    df_gmd = df_gmd[~df_gmd.canon_qsar_smiles.isin(self.df_gmd.canon_qsar_smiles)]
                except AttributeError:
                    logging.warning("Training dataset not initialized prior to external dataset, cannot trim external dataset")
                self.df_gmd_external = df_gmd
            else:
                self.df_gmd = df_gmd
            return df_gmd
        
        except Exception as e:
            if is_mongo_repository(self.repository):
                raise
            logging.error(f"Error retrieving df_gmd: {e}")
            traceback.print_exc()
            return None
        
    def _embedded_external_mapping(self):
        """Use identities saved with a model whose raw external dataset is absent."""
        aliases = {
            "canon_qsar_smiles": ("canon_qsar_smiles", "canonicalSmiles", "ID", "id"),
            "qsar_exp_prop_property_values_id_first": ("qsar_exp_prop_property_values_id_first", "exp_prop_id"),
            "dtxcid": ("dtxcid", "cid"), "dtxsid": ("dtxsid", "sid"),
            "casrn": ("casrn",), "preferred_name": ("preferred_name", "name"),
            "smiles": ("smiles",), "mol_weight": ("mol_weight",),
        }
        frames = [getattr(self.model, name, None) for name in
                  ("df_external", "df_preds_external", "df_dsstoxRecords_external")]
        canonical = next((frame[next(column for column in aliases["canon_qsar_smiles"] if column in frame)]
                          for frame in frames if isinstance(frame, pd.DataFrame)
                          and not frame.empty
                          and any(column in frame for column in aliases["canon_qsar_smiles"])), pd.Series(dtype=object))
        mapped = pd.DataFrame({"canon_qsar_smiles": canonical}).reset_index(drop=True)
        for field in aliases:
            if field != "canon_qsar_smiles":
                mapped[field] = None
        # Chemical records are the saved identity mapping. Enriched predictions
        # can supply fields (for example experimental IDs) missing from it.
        for frame in (frames[2], frames[1], frames[0]):
            if not isinstance(frame, pd.DataFrame):
                continue
            key = next((column for column in aliases["canon_qsar_smiles"] if column in frame), None)
            if key is None:
                continue
            lookup = frame.dropna(subset=[key]).drop_duplicates(subset=[key]).set_index(key)
            for field, candidates in aliases.items():
                if field == "canon_qsar_smiles":
                    continue
                column = next((column for column in candidates if column in lookup), None)
                if column is not None:
                    mapped[field] = mapped[field].combine_first(mapped["canon_qsar_smiles"].map(lookup[column]))
        return mapped

    def query_experimental_parameters(self) -> Optional[pd.DataFrame]:
        """Query database for experimental parameters.
        
        Returns:
            pd.DataFrame: DataFrame with experimental parameters and their descriptions.
        """
        if self.experimental_parameters is not None:
            return self.experimental_parameters

        logging.debug("Querying experimental parameters from database")

        sql = text("""
            select p.name as "Field", p.description as "Description"
            from exp_prop.parameters p;
        """)

        if is_mongo_repository(self.repository):
            param_rows = [{"Field": p.get("name"), "Description": p.get("description")}
                          for p in self.repository.rows("exp_prop.parameters")]
        else:
            param_rows = self.ensure_session().execute(sql).mappings().all()
        if not param_rows:
            logging.warning("No experimental parameters found in the database.")
            self.experimental_parameters = pd.DataFrame(columns=["Field", "Description"])
            return self.experimental_parameters

        experimental_parameters = pd.DataFrame(param_rows)
        experimental_parameters["Field"] = experimental_parameters["Field"].apply(lambda x: ExcelFormatter.clean_col_titles(x))
        experimental_parameters = experimental_parameters[["Field", "Description"]]

        self.experimental_parameters = experimental_parameters

        return self.experimental_parameters

    def query_results_dict(self) -> dict:
        """Query database for model results and return as a dictionary.
        
        Returns:
            dict: Dictionary containing model results, including predictions and statistics.
        """
        if self.results_dict is not None:
            return self.results_dict
        
        logging.debug(f"Building Results Dictionary from Model (model_id = {self.model_id})")
        model = self.query_model()
        model_statistics = getattr(model, "modelStatistics", {})

        qsar_method = getattr(model, "qsar_method", None)
        feature_selection = getattr(model, "feature_selection", False)
        descriptor_set_name = getattr(model, "descriptorSetName", None)
        splitting_name = getattr(model, "splittingName", None)
        dataset_name = getattr(model, "datasetName", None)
        ad_measure_model = getattr(model, "applicabilityDomainName", None)
        ad_measures = ad_measure_model.split(" and ") if ad_measure_model else None

        params = set_hyper_parameters(qsar_method, feature_selection, descriptor_set_name, splitting_name, dataset_name, ad_measures)
        # params = params.to_dict()

        training_stats = {
            "MAE_Training": model_statistics.get("MAE_Training"),
            "PearsonRSQ_Training": model_statistics.get("PearsonRSQ_Training"),
            "RMSE_Training": model_statistics.get("RMSE_Training"),
            "R2_Training": model_statistics.get("R2_Training")
        }
        test_stats = {
            "MAE_Test": model_statistics.get("MAE_Test"),
            "PearsonRSQ_Test": model_statistics.get("PearsonRSQ_Test"),
            "RMSE_Test": model_statistics.get("RMSE_Test"),
            "Q2_Test": model_statistics.get("Q2_Test")
        }
        cv_stats = {
            "MAE_CV_Training": model_statistics.get("MAE_CV_Training"),
            "PearsonRSQ_CV_Training": model_statistics.get("PearsonRSQ_CV_Training"),
            "RMSE_CV_Training": model_statistics.get("RMSE_CV_Training"),
        }
        ext_stats = {
            "MAE_External": model_statistics.get("MAE_External"),
            "PearsonRSQ_External": model_statistics.get("PearsonRSQ_External"),
            "RMSE_External": model_statistics.get("RMSE_External"),
            "Q2_External": model_statistics.get("Q2_External")
        }

        results_dict = DataTransformer.create_results_dict(
            ad_measure_model=ad_measures,
            df_training=getattr(model, "df_training", None),
            params=params,
            model=model,
            training_stats=training_stats,
            test_stats=test_stats,
            cv_stats=cv_stats,
            ext_stats=ext_stats,
            stats_dict=getattr(model, "modelStatistics", {}).get("test_stats_all_AD", None),
            ext_stats_dict=getattr(model, "modelStatistics", {}).get("ext_stats_all_AD", None)
        )

        self.results_dict = results_dict
        
        logging.debug(f"Finished building Results Dictionary from Model (model_id = {self.model_id})")
        return results_dict
    
    def query_cover_sheet_df(self) -> pd.DataFrame:
        """Query database for model summary information to populate the cover sheet.
        
        Returns:
            pd.DataFrame: Single-row dataframe with model metadata (name, property, dataset, etc.).
        """
        logging.debug(f"Building Cover Sheet from Model (model_id = {self.model_id})")
        model = self.query_model()
        model_id = getattr(model, "modelId", None)
        model_id = int(model_id) if model_id is not None else None
        
        df_pv = self.query_df_pv(external=False)
        avg_std = DataQuerier.get_average_within_chemical_std(df_pv, property_name=model.propertyName) if df_pv is not None else float("nan")
        if avg_std is not None and not np.isnan(avg_std):
            avg_std = round(avg_std, 3)

        summary_dict = {
            "Model ID": [model_id],
            "Model Name": [model.modelName],
            "Property Name": [model.propertyName],
            "Property Description": [model.propertyDescription],
            "Property Units": [model.unitsModel],
            "Dataset Name": [model.datasetName],
            "Dataset Description": [model.datasetDescription],
            "Descriptor Set": [model.descriptorSetName],
            "nTraining": [model.num_training],
            "nTest": [model.num_prediction],
            "Average Standard Deviation of Property Value": [avg_std],
            "Method Name": [model.modelMethod],
            "Method Description": [model.modelMethodDescription],
            "Number of Variables": [len(model.embedding)],
            "Applicability Domain": [model.applicabilityDomainName]
        }
        
        if pd.isna(avg_std) or avg_std == 0.0: #when have binary or multiclass it's zero
            summary_dict.pop("Average Standard Deviation of Property Value")
        
        
        if getattr(model, "external_dataset_name", False):
            summary_dict["External Dataset Name"] = [model.external_dataset_name]
            summary_dict["External Dataset Description"] = [model.external_dataset_description]
            summary_dict["nExternal"] = [model.num_external]
            if getattr(model, "_external_source_records_unavailable", False) and self.df_pv_external is None:
                summary_dict["External Experimental Records"] = ["Unavailable"]
        summary = pd.DataFrame(summary_dict)

        logging.debug(f"Finished building Cover Sheet from Model (model_id = {self.model_id})")

        return summary

    def query_statistics_df(self) -> pd.DataFrame:
        """
        Query database for model performance statistics.
        
        Retrieves training, cross-validation, test, and applicability domain statistics from the database.
        
        Returns:
            pd.DataFrame: Single-row dataframe with model performance metrics rounded to 2 decimal places.
        """
        logging.debug(f"Building Statistics from Model (model_id = {self.model_id})")

        model = self.query_model()

        stats_check = getattr(model, "modelStatistics", {})
        if not stats_check:
            model.modelStatistics = DataTransformer.get_modelStatistics(model)

        if not model.is_binary:
            statistics_dict = self.query_continuous_stats_dict(model)
        else:
            statistics_dict = self.query_binary_stats_dict(model)

        statistics = pd.DataFrame(statistics_dict).apply(lambda x: round(x, 2) if isinstance(x, float) else x)

        logging.debug(f"Finished building Statistics from Model (model_id = {self.model_id})")

        return statistics

    def query_continuous_stats_dict(self, model: Model) -> dict:
        statistics_dict = {
            "nTraining": [model.num_training],
            "nTest": [model.num_prediction],
            "PearsonRSQ_Training": [model.modelStatistics.get("PearsonRSQ_Training", float("nan"))],
            "RMSE_Training": [model.modelStatistics.get("RMSE_Training", float("nan"))],
            "MAE_Training": [model.modelStatistics.get("MAE_Training", float("nan"))],
            "PearsonRSQ_CV_Training": [model.modelStatistics.get("PearsonRSQ_CV_Training", float("nan"))],
            "RMSE_CV_Training": [model.modelStatistics.get("RMSE_CV_Training", float("nan"))],
            "MAE_CV_Training": [model.modelStatistics.get("MAE_CV_Training", float("nan"))],
            "PearsonRSQ_Test": [model.modelStatistics.get("PearsonRSQ_Test", float("nan"))],
            "RMSE_Test": [model.modelStatistics.get("RMSE_Test", float("nan"))],
            "MAE_Test": [model.modelStatistics.get("MAE_Test", float("nan"))],
            "Q2_Test": [model.modelStatistics.get("Q2_Test", float("nan"))],
            "MAE_Test_inside_AD": [model.modelStatistics.get("MAE_Test_inside_AD", float("nan"))],
            "MAE_Test_outside_AD": [model.modelStatistics.get("MAE_Test_outside_AD", float("nan"))],
            "Coverage_Test": [model.modelStatistics.get("Coverage_Test", float("nan"))]
        }
        if getattr(model, "external_dataset_name", False):
            if model.modelStatistics.get("PearsonRSQ_External", False):
                statistics_dict.update({
                    "nExternal": [getattr(model, "num_external", float("nan"))],
                    "PearsonRSQ_External": [model.modelStatistics.get("PearsonRSQ_External", float("nan"))],
                    "RMSE_External": [model.modelStatistics.get("RMSE_External", float("nan"))],
                    "MAE_External": [model.modelStatistics.get("MAE_External", float("nan"))],
                    "MAE_External_inside_AD": [model.modelStatistics.get("MAE_External_inside_AD", float("nan"))],
                    "MAE_External_outside_AD": [model.modelStatistics.get("MAE_External_outside_AD", float("nan"))],
                    "Coverage_External": [model.modelStatistics.get("Coverage_External", float("nan"))]
                })
            else:
                temp_dict = {}
                temp_df = model.df_preds_external.copy()
                ad_measures = model.applicabilityDomainName.split(" and ")
                for ad_measure in ad_measures:
                    df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
                        train_df=model.df_training.copy(), test_df=model.df_external.copy(),
                        remove_log_p=model.remove_log_p_descriptors,
                        embedding=model.embedding, applicability_domain=ad_measure,
                        filterColumnsInBothSets=False,
                        returnTrainingAD=False
                    )
                                            
                    colAD = "AD_" + ad_measure.replace(" ", "_")
                    
                    # Append AD flag to predictions
                    temp_df = (
                        temp_df
                        .merge(
                            df_ad_output.rename(columns={'idTest': 'id'})[['id', 'AD']],
                            on='id', how='left'
                        )
                        .rename(columns={'AD': colAD})
                    )

                adu.generate_consensus_ad(temp_df, temp_dict, ad_measures, is_binary=model.is_binary, is_external=True)
                temp_dict = temp_dict.get(f"{model.applicabilityDomainName} External", {})
                temp_dict.update(calculate_continuous_statistics(temp_df, calculate_mean_exp_training(model.df_preds_training_cv.copy()), tag="_External", ad_measure_final=model.applicabilityDomainName.split(" and ")))
                statistics_dict.update({
                    "nExternal": [getattr(model, "num_external", float("nan"))],
                    "PearsonRSQ_External": [temp_dict.get("PearsonRSQ_External", float("nan"))],  # Need to handle next 3
                    "RMSE_External": [temp_dict.get("RMSE_External", float("nan"))],
                    "MAE_External": [temp_dict.get("MAE_External", float("nan"))],
                    "MAE_External_inside_AD": [temp_dict.get("MAE_External_inside_AD", float("nan"))],
                    "MAE_External_outside_AD": [temp_dict.get("MAE_External_outside_AD", float("nan"))],
                    "Coverage_External": [temp_dict.get("Coverage_External", float("nan"))]
                })
        
        return statistics_dict

    def query_binary_stats_dict(self, model: Model) -> dict:
        num_categories = getattr(model, "num_categories", 2)

        statistics_dict = {
            "nTraining": [model.num_training],
            "nTest": [model.num_prediction],
            "Concordance_Training": [model.modelStatistics.get("Concordance_Training", float("nan"))],
            "BA_Training": [model.modelStatistics.get("BA_Training", float("nan"))],
            "Concordance_CV_Training": [model.modelStatistics.get("Concordance_CV_Training", float("nan"))],
            "BA_CV_Training": [model.modelStatistics.get("BA_CV_Training", float("nan"))],
            "Concordance_Test": [model.modelStatistics.get("Concordance_Test", float("nan"))],
            "BA_Test": [model.modelStatistics.get("BA_Test", float("nan"))],
            "BA_Test_inside_AD": [model.modelStatistics.get("BA_Test_inside_AD", float("nan"))],
            "BA_Test_outside_AD": [model.modelStatistics.get("BA_Test_outside_AD", float("nan"))],
            "Coverage_Test": [model.modelStatistics.get("Coverage_Test", float("nan"))]
        }
            
        if num_categories == 3:
            statistics_dict.update({
                "RECALL_CLASS_0_Training": [model.modelStatistics.get("RECALL_CLASS_0_Training", float("nan"))],
                "RECALL_CLASS_1_Training": [model.modelStatistics.get("RECALL_CLASS_1_Training", float("nan"))],
                "RECALL_CLASS_2_Training": [model.modelStatistics.get("RECALL_CLASS_2_Training", float("nan"))],
    
                "RECALL_CLASS_0_CV_Training": [model.modelStatistics.get("RECALL_CLASS_0_CV_Training", float("nan"))],
                "RECALL_CLASS_1_CV_Training": [model.modelStatistics.get("RECALL_CLASS_1_CV_Training", float("nan"))],
                "RECALL_CLASS_2_CV_Training": [model.modelStatistics.get("RECALL_CLASS_2_CV_Training", float("nan"))],
    
                "RECALL_CLASS_0_Test": [model.modelStatistics.get("RECALL_CLASS_0_Test", float("nan"))],
                "RECALL_CLASS_1_Test": [model.modelStatistics.get("RECALL_CLASS_1_Test", float("nan"))],
                "RECALL_CLASS_2_Test": [model.modelStatistics.get("RECALL_CLASS_2_Test", float("nan"))],
    
                "BA_Test": [model.modelStatistics.get("BA_Test", float("nan"))],
            })
        else:
            statistics_dict.update({
                "SN_Training": [model.modelStatistics.get("SN_Training", float("nan"))],
                "SP_Training": [model.modelStatistics.get("SP_Training", float("nan"))],
    
                "SN_CV_Training": [model.modelStatistics.get("SN_CV_Training", float("nan"))],
                "SP_CV_Training": [model.modelStatistics.get("SP_CV_Training", float("nan"))],
    
                "SN_Test": [model.modelStatistics.get("SN_Test", float("nan"))],
                "SP_Test": [model.modelStatistics.get("SP_Test", float("nan"))],
            })
    
        if getattr(model, "external_dataset_name", False):
            if num_categories == 3:
                statistics_dict.update({
                    "nExternal": [getattr(model, "num_external", float("nan"))],
                    "BA_External": [model.modelStatistics.get("BA_External", float("nan"))],
                    "BA_External_inside_AD": [model.modelStatistics.get("BA_External_inside_AD", float("nan"))],
                    "BA_External_outside_AD": [model.modelStatistics.get("BA_External_outside_AD", float("nan"))],
                    "Coverage_External": [model.modelStatistics.get("Coverage_External", float("nan"))],
    
                    "RECALL_CLASS_0_External": [model.modelStatistics.get("RECALL_CLASS_0_External", float("nan"))],
                    "RECALL_CLASS_1_External": [model.modelStatistics.get("RECALL_CLASS_1_External", float("nan"))],
                    "RECALL_CLASS_2_External": [model.modelStatistics.get("RECALL_CLASS_2_External", float("nan"))],
                })
            else:
                statistics_dict.update({
                    "nExternal": [getattr(model, "num_external", float("nan"))],
                    "BA_External": [model.modelStatistics.get("BA_External", float("nan"))],
                    "SN_External": [model.modelStatistics.get("SN_External", float("nan"))],
                    "SP_External": [model.modelStatistics.get("SP_External", float("nan"))],
                    "BA_External_inside_AD": [model.modelStatistics.get("BA_External_inside_AD", float("nan"))],
                    "BA_External_outside_AD": [model.modelStatistics.get("BA_External_outside_AD", float("nan"))],
                    "Coverage_External": [model.modelStatistics.get("Coverage_External", float("nan"))]
                })
    
        return statistics_dict
    
    def query_records_df(self) -> pd.DataFrame:
        """Query database for detailed experimental records.
        
        Retrieves experimental property values and transforms them into a detailed records
        dataframe with metadata, sources, and measurement details.
                
        Returns:
            pd.DataFrame: Records dataframe with experimental data, sources, and measurement details.
        """
        logging.debug(f"Building Records from Model (model_id = {self.model_id})")
        
        df_pv = self.query_df_pv()
        records_df = DataTransformer.get_records_df(df_pv)
        logging.debug(f"Finished building Records from Model (model_id = {self.model_id})")
        
        return records_df
    
    # def query_external_records_df(self) -> pd.DataFrame:
    #     """Query database for detailed experimental records for the external set.
    #
    #     Retrieves experimental property values and transforms them into a detailed records
    #     dataframe with metadata, sources, and measurement details.
    #
    #     Returns:
    #         pd.DataFrame: Records dataframe with experimental data, sources, and measurement details.
    #     """
    #     logging.debug(f"Building External Records from Model (model_id = {self.model_id})")
    #
    #     df_pv = self.query_df_pv(external=True)
    #     if df_pv is None:
    #         logging.debug(f"Skipping External Records for model (model_id = {self.model_id}), as df_pv_external is None")
    #         return None
    #     external_records_df = DataTransformer.get_records_df(df_pv)
    #     logging.debug(f"Finished building External Records from Model (model_id = {self.model_id})")
    #
    #     return external_records_df
    
    def query_external_records_df(self) -> pd.DataFrame:
        """Query database for detailed experimental records for the external set."""
        logging.debug(f"Building External Records from Model (model_id = {self.model_id})")
    
        df_pv = self.query_df_pv(external=True)
        if df_pv is None or df_pv.empty:
            logging.info(f"Skipping External Records for model (model_id = {self.model_id}), as df_pv_external is None or empty")
            return None
    
        external_records_df = DataTransformer.get_records_df(df_pv)
    
        # If the external records are accidentally reduced to only identifiers, try
        # enriching from the external mapped datapoints dataframe.
        if external_records_df is not None and list(external_records_df.columns) == ["Exp Prop ID", "Canon QSAR SMILES"]:
            df_gmd_external = self.query_df_gmd(external=True)
            if df_gmd_external is not None and not df_gmd_external.empty:
                external_records_df = external_records_df.merge(
                    df_gmd_external,
                    on="Canon QSAR SMILES",
                    how="left",
                    suffixes=("", "_drop"),
                )
                external_records_df = external_records_df.drop(columns=[c for c in external_records_df.columns if c.endswith("_drop")])
    
        logging.debug(f"Finished building External Records from Model (model_id = {self.model_id})")
        return external_records_df    
    
    def query_model_descriptors_df(self) -> pd.DataFrame:
        """Query database for model descriptors and their definitions.
        
        Retrieves descriptor names from the model embedding and merges with descriptor definitions
        from resource files. Includes model coefficients if available (for regression methods).
                
        Returns:
            pd.DataFrame: Model descriptors with definitions, classifications, and optional coefficients.
        """
        logging.debug(f"Building Model Descriptors from Model (model_id = {self.model_id})")
        
        model = self.query_model()

        results_dict = {}
        results_dict["model_details"] = {}
        
        try:
            fit_intercept = getattr(model.model_obj.named_steps["estimator"], "fit_intercept", False)
        except Exception as e:
            logging.error(f"Error occurred while fetching fit_intercept: {e}")
            fit_intercept = False
        
        if fit_intercept:
            results_dict["model_details"]["embedding"] = ["Intercept", *model.embedding]
        else:
            results_dict["model_details"]["embedding"] = model.embedding

        method_name = getattr(model, "qsar_method", False) or getattr(model, "regressor_name", False) or ""
        if any(method in method_name for method in ["reg", "las", "gcm", "huber", "ransac", "theil_sen"]):
            coefficients_df = DataTransformer.get_model_coefficients(model)
            results_dict["model_details"]["model_coefficients"] = coefficients_df
        else:
            logging.debug(f"Model type {method_name} does not support coefficient retrieval, coefficient values will not be added to Model Descriptors sheet")

        results_dict["model_details"]["descriptor_set_name"] = model.descriptorSetName
        
        model_descriptors = DataTransformer.get_model_descriptors_df(results_dict)

        logging.debug(f"Finished building Model Descriptors from Model (model_id = {self.model_id})")

        return model_descriptors
    
    def query_model_descriptor_values_df(self) -> pd.DataFrame:
        """Query database for predictions and descriptor values.
        
        Retrieves molecular descriptor values for all training and test compounds, merges with
        predictions, and organizes by dataset (Training CV folds or Test). Escapes accidental formula characters.
                
        Returns:
            pd.DataFrame: All compounds with observed/predicted values, fold assignments, and descriptor values.
        """
        logging.debug(f"Building Model Descriptor Values from Model (model_id = {self.model_id})")

        model = self.query_model()
        df_gmd = self.query_df_gmd(external=False)

        df_preds_training_cv = self._prediction_values(model.df_preds_training_cv, df_gmd)

        training = pd.merge(model.df_training, df_gmd, left_on="ID", right_on="canon_qsar_smiles", how="left")

        training = pd.merge(training, df_preds_training_cv, left_on="ID", right_on="id", how="left", suffixes=("", "_drop"))
        training = training.drop(columns=[c for c in training.columns if c.endswith("_drop")])

        #SDE code:
        # training = pd.merge(training, df_preds_training_cv, left_on="ID", right_on="id", how="left")
        # if model.df_preds_training_cv is None:
        #     training["exp"] = training["Property"]

        training = training.copy()   # defragments the DataFrame
        training["Set"] = "Training"

        df_preds_test = self._prediction_values(model.df_preds_test, df_gmd)

        test = pd.merge(model.df_prediction, df_gmd, left_on="ID", right_on="canon_qsar_smiles", how="left")
        test = pd.merge(test, df_preds_test, left_on="ID", right_on="id", how="left", suffixes=("", "_drop"))
        test = test.drop(columns=[c for c in test.columns if c.endswith("_drop")])
        test = test.copy()   # defragments the DataFrame
        test["Set"] = "Test"

        temp = pd.concat([test, training], ignore_index=True)

        if getattr(model, "df_external", None) is not None and model.df_external.any().any():
            df_gmd_external = self.query_df_gmd(external=True)

            df_preds_external = self._prediction_values(model.df_preds_external, df_gmd_external)

            external = pd.merge(model.df_external, df_gmd_external, left_on="ID", right_on="canon_qsar_smiles", how="left")
            external = pd.merge(external, df_preds_external, left_on="ID", right_on="id", how="left")
            if getattr(model, "_external_source_records_unavailable", False):
                external["exp"] = external["exp"].fillna(external["Property"])

            external["Set"] = "External"

            temp = pd.concat([temp, external], ignore_index=True)
            if not getattr(model, "_external_source_records_unavailable", False):
                temp.dropna(axis=0, subset=["exp", "pred"], inplace=True)

        headers = model.embedding
        header_columns = {}
        for header in headers:
            header_columns[header] = temp[header]

        model_descriptor_values_dict = {
            "Exp Prop ID": temp["qsar_exp_prop_property_values_id_first"],
            "DTXCID": temp["dtxcid"],
            "CASRN": temp["casrn"],
            "Preferred Name": temp["preferred_name"],
            "Canonical QSAR Ready Smiles": temp["canon_qsar_smiles"],
            f"Observed ({model.unitsModel})": temp["exp"],
            f"Predicted ({model.unitsModel})": temp["pred"],
            f"Absolute Error ({model.unitsModel})": abs(temp["exp"] - temp["pred"]),
            "Set": temp["Set"],
            **header_columns
        }
        model_descriptor_values_df = pd.DataFrame(model_descriptor_values_dict)
        model_descriptor_values_df = ExcelFormatter.handle_accidental_formulas(model_descriptor_values_df)

        logging.debug(f"Finished building Model Descriptor Values from Model (model_id = {self.model_id})")

        return model_descriptor_values_df

    @staticmethod
    def _prediction_values(frame, mapped):
        """Use dataset identities once when stored predictions already carry them."""
        if frame is None:
            return pd.DataFrame(columns=["id", "exp", "pred", "cv_fold"])
        values = frame.rename(columns={"canon_qsar_smiles": "id"})
        overlaps = [column for column in values if column in mapped.columns and column != "id"]
        return values.drop(columns=overlaps)
    
    def query_training_cv_predictions_df(self) -> pd.DataFrame:
        """Query database for training set cross-validation predictions.
        
        Retrieves cross-validation predictions for the training set and merges with molecular
        descriptor values. Assigns compounds to CV folds.
                
        Returns:
            pd.DataFrame: Training CV predictions with compound identifiers, experimental/predicted values, and fold assignments.
        """
        logging.debug(f"Building Training CV Predictions from Model (model_id = {self.model_id})")

        model = self.query_model()
        if getattr(model, "df_preds_training_cv", None) is None:
            return None
        df_gmd = self.query_df_gmd(external=False)

        df_preds_training_cv = self._prediction_values(model.df_preds_training_cv, df_gmd)

        temp = pd.merge(df_preds_training_cv, df_gmd, left_on="id", right_on="canon_qsar_smiles", how="left", suffixes=("", "_drop"))
        temp = temp.drop(columns=[c for c in temp.columns if c.endswith("_drop")])

        training_cv_predictions_dict = {
            "Exp Prop ID": temp["qsar_exp_prop_property_values_id_first"],
            "Canon QSAR SMILES": temp["canon_qsar_smiles"],
            "DTXCID": temp["dtxcid"],
            "DTXSID": temp["dtxsid"],
            "CASRN": temp["casrn"],
            "Preferred Name": temp["preferred_name"],
            "SMILES": temp["smiles"],
            "Mol Weight": temp["mol_weight"],
            f"Observed ({model.unitsModel})": temp["exp"],
            f"Predicted ({model.unitsModel})": temp["pred"],
            f"Absolute Error ({model.unitsModel})": abs(temp["exp"] - temp["pred"]),
            "CV Fold": temp["cv_fold"]
        }
        training_cv_predictions_df = pd.DataFrame(training_cv_predictions_dict)

        logging.debug(f"Finished building Training CV Predictions from Model (model_id = {self.model_id})")

        return training_cv_predictions_df

    def query_test_set_predictions_df(self) -> pd.DataFrame:
        """Query database for test set predictions.
        
        Retrieves test set predictions and merges with molecular descriptor values. Calculates
        applicability domain membership for each compound if configured in the model.
                
        Returns:
            pd.DataFrame: Test set predictions with compound identifiers, experimental/predicted values, and AD membership.
        """
        logging.debug(f"Building Test Set Predictions from Model (model_id = {self.model_id})")

        model = self.query_model()
        df_gmd = self.query_df_gmd(external=False)

        df_preds_test = self._prediction_values(model.df_preds_test, df_gmd)

        temp = pd.merge(df_preds_test, df_gmd, left_on="id", right_on="canon_qsar_smiles", how="left", suffixes=("", "_drop"))
        temp = temp.drop(columns=[c for c in temp.columns if c.endswith("_drop")])

        # ad_test_columns = {}
        # if model.applicabilityDomainName is not None:
        #     ads = model.applicabilityDomainName.split(" and ")
        #     for ad in ads:
        #         df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
        #                 train_df=model.df_training.copy(), test_df=model.df_prediction.copy(),
        #                 remove_log_p=model.remove_log_p_descriptors,
        #                 embedding=model.embedding, applicability_domain=ad,
        #                 filterColumnsInBothSets=False,
        #                 returnTrainingAD=False)
        #         ad_test_columns[f"AD {ad}"] = df_ad_output["AD"]

        # Prefer AD columns already present on the model predictions dataframe
        ad_test_columns = {}
        existing_ad_cols = {
            col: model.df_preds_test[col]
            for col in model.df_preds_test.columns
            if col.startswith("AD_") or col.startswith("AD ")
        }

        if existing_ad_cols:
            # Reuse existing values exactly as produced by run_model_building_db.py
            ad_test_columns.update(existing_ad_cols)
        elif model.applicabilityDomainName is not None:
            # Fallback only if AD columns are absent
            ads = model.applicabilityDomainName.split(" and ")
            for ad in ads:
                df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
                    train_df=model.df_training.copy(),
                    test_df=model.df_prediction.copy(),
                    remove_log_p=model.remove_log_p_descriptors,
                    embedding=model.embedding,
                    applicability_domain=ad,
                    filterColumnsInBothSets=False,
                    returnTrainingAD=False
                )

                ad_map = (
                    df_ad_output
                    .rename(columns={"idTest": "id"})
                    .set_index("id")["AD"]
                )

                # ad_test_columns[f"AD_{ad.replace(' ', '_')}"] = df_ad_output["AD"].values
                ad_test_columns[f"AD_{ad.replace(' ', '_')}"] = temp["id"].map(ad_map)

            logging.debug(
                "AD columns were missing from model test set predictions; recomputing AD as fallback. "
                "This should not normally happen if run_model_building_db.py is the source of truth."
            )

        test_predictions_dict = {
            "Exp Prop ID": temp["qsar_exp_prop_property_values_id_first"],
            "Canon QSAR SMILES": temp["canon_qsar_smiles"],
            "DTXCID": temp["dtxcid"],
            "DTXSID": temp["dtxsid"],
            "CASRN": temp["casrn"],
            "Preferred Name": temp["preferred_name"],
            "SMILES": temp["smiles"],
            "Mol Weight": temp["mol_weight"],
            f"Observed ({model.unitsModel})": temp["exp"],
            f"Predicted ({model.unitsModel})": temp["pred"],
            f"Absolute Error ({model.unitsModel})": abs(temp["exp"] - temp["pred"]),
            **ad_test_columns
        }
        test_set_predictions_df = pd.DataFrame(test_predictions_dict)

        logging.debug(f"Finished building Test Set Predictions from Model (model_id = {self.model_id})")

        return test_set_predictions_df
    
    def query_external_predictions_df(self) -> Optional[pd.DataFrame]:
        """Query database for external validation set predictions.
        
        Retrieves predictions for the external dataset (if available) and merges with molecular
        descriptor values. Calculates applicability domain membership for each compound.
                
        Returns:
            Optional[pd.DataFrame]: External predictions with compound identifiers and AD membership, or None if no external dataset.
        """
        if self.dataset_name_external is None:
            logging.debug(f"External dataset name is None for provided Model (model_id = {self.model_id}), skipping External Predictions sheet")
            return None
        
        logging.debug(f"Building External Predictions from Model (model_id = {self.model_id})")

        model = self.query_model()
        if model.df_preds_external is None:
            return None
        df_gmd_external = self.query_df_gmd(external=True)

        df_preds_external = self._prediction_values(model.df_preds_external, df_gmd_external)

        temp = pd.merge(df_preds_external, df_gmd_external, left_on="id", right_on="canon_qsar_smiles", how="left", suffixes=("", "_drop"))
        temp = temp.drop(columns=[c for c in temp.columns if c.endswith("_drop")])

        # ads = model.applicabilityDomainName.split(" and ")
        # ad_test_columns = {}
        # for ad in ads:
        #     df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
        #             train_df=model.df_training.copy(), test_df=model.df_external.copy(),
        #             remove_log_p=model.remove_log_p_descriptors,
        #             embedding=model.embedding, applicability_domain=ad,
        #             filterColumnsInBothSets=False,
        #             returnTrainingAD=False)
        #     ad_test_columns[f"AD {ad}"] = df_ad_output["AD"]

        # Prefer AD columns already present on the model predictions dataframe
        ad_test_columns = {}
        existing_ad_cols = {
            col: model.df_preds_external[col]
            for col in model.df_preds_external.columns
            if col.startswith("AD_") or col.startswith("AD ")
        }

        if existing_ad_cols:
            # Reuse existing values exactly as produced by run_model_building_db.py
            ad_test_columns.update(existing_ad_cols)
        elif model.applicabilityDomainName is not None:
            # Fallback only if AD columns are absent
            ads = model.applicabilityDomainName.split(" and ")
            for ad in ads:
                df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
                    train_df=model.df_training.copy(),
                    test_df=model.df_external.copy(),
                    remove_log_p=model.remove_log_p_descriptors,
                    embedding=model.embedding,
                    applicability_domain=ad,
                    filterColumnsInBothSets=False,
                    returnTrainingAD=False
                )

                ad_map = (
                    df_ad_output
                    .rename(columns={"idTest": "id"})
                    .set_index("id")["AD"]
                )

                # ad_test_columns[f"AD_{ad.replace(' ', '_')}"] = df_ad_output["AD"].values
                # ad_test_columns[f"AD_{ad.replace(" ", "_")}"] = temp["id"].map(ad_map)
                ad_test_columns[f"AD_{ad.replace(' ', '_')}"] = temp["id"].map(ad_map)

            logging.debug(
                "AD columns were missing from model external set predictions; recomputing AD as fallback. "
                "This should not normally happen if run_model_building_db.py is the source of truth."
            )

        external_predictions_dict = {
            "Exp Prop ID": temp["qsar_exp_prop_property_values_id_first"],
            "Canon QSAR SMILES": temp["canon_qsar_smiles"],
            "DTXCID": temp["dtxcid"],
            "DTXSID": temp["dtxsid"],
            "CASRN": temp["casrn"],
            "Preferred Name": temp["preferred_name"],
            "SMILES": temp["smiles"],
            "Mol Weight": temp["mol_weight"],
            f"Observed ({model.unitsModel})": temp["exp"],
            f"Predicted ({model.unitsModel})": temp["pred"],
            f"Absolute Error ({model.unitsModel})": abs(temp["exp"] - temp["pred"]),
            **ad_test_columns
        }
        external_predictions_df = pd.DataFrame(external_predictions_dict)
        required = [f"Observed ({model.unitsModel})", f"Predicted ({model.unitsModel})"]
        if not getattr(model, "_external_source_records_unavailable", False):
            required.insert(0, "Exp Prop ID")
        external_predictions_df.dropna(axis=0, subset=required, how="any", inplace=True)

        logging.debug(f"Finished building External Predictions from Model (model_id = {self.model_id})")

        return external_predictions_df

# ============================================================
# DATA TRANSFORMER HELPER CLASS
# ============================================================


class DataTransformer:
    """Handles data transformation, formatting, and dataframe generation for Excel sheets.
    
    Provides static methods for formatting numeric values, transforming experimental metadata,
    generating dataframes for all Excel sheets, and extracting/formatting model coefficients.
    """

    @staticmethod
    def _extract_existing_ad_columns(df: pd.DataFrame) -> dict:
        """
        Return a mapping of existing AD columns from a prediction dataframe.
        This is used to avoid recomputing AD in report generation.
        """
        ad_cols = {}
        for col in df.columns:
            if col.startswith("AD_") or col.startswith("AD "):
                ad_cols[col] = df[col]
        return ad_cols
    
    @staticmethod
    def set_significant_digits(value: float, significant_digits: int) -> str:
        """Format a numeric value with a specified number of significant figures.
        
        Args:
            value: Numeric value to format.
            significant_digits: Number of significant figures to display. Must be >= 0.
        
        Returns:
            str: Formatted number as string with specified significant figures.
        
        Raises:
            ValueError: If significant_digits < 0.
        """
        if significant_digits < 0:
            raise ValueError("significant_digits must be >= 0")
        
        return f"{value:.{significant_digits}g}"

    @staticmethod
    def get_formatted_value(dvalue: float, nsig: int=3, exp_nsig: int=2) -> str:
        """Format a numeric value with automatic exponential notation when appropriate.
        
        Uses exponential notation for very small (< 0.01) or very large (> 1e3) numbers.
        
        Args:
            dvalue: Numeric value to format, or None.
            nsig: Significant figures for normal notation. Defaults to 3.
            exp_nsig: Significant figures for exponential notation. Defaults to 2.
        
        Returns:
            str: Formatted number, or None if input is None or formatting fails.
        """
        if dvalue is None:
            return None
        try:
            if dvalue != 0 and (abs(dvalue) < 0.01 or abs(dvalue) > 1e3):
                return f"{dvalue:.{exp_nsig}e}"
            
            return DataTransformer.set_significant_digits(dvalue, nsig)
        except:
            return None

    @staticmethod
    def parameter_cols_to_str(parameter_dict: dict, sig_figs: int=3) -> str:
        """Format experimental parameter values into a readable string.
        
        Converts point estimates, ranges, or text values into a single display string.
        
        Args:
            parameter_dict: Dictionary with keys 'value_point_estimate', 'value_min', 'value_max', 'value_text', 'value_units'.
            sig_figs: Significant figures for numeric formatting. Defaults to 3.
        
        Returns:
            str: Formatted parameter string (e.g., '25.5 °C' or '20 < value < 30 mg/L'), or None if no values.
        """
        point_estimate: str = DataTransformer.get_formatted_value(parameter_dict.get('value_point_estimate'), sig_figs)
        str_val_min: str = DataTransformer.get_formatted_value(parameter_dict.get('value_min'), sig_figs)
        str_val_max: str = DataTransformer.get_formatted_value(parameter_dict.get('value_max'), sig_figs)
        str_text: str = parameter_dict.get("value_text")
        value_units: str = parameter_dict.get("value_units")
        value_units = value_units if value_units is not None and value_units != "Text" else ""
        if not str_val_min is None and not str_val_max is None:
            return f"{str_val_min} {value_units} < value < {str_val_max} {value_units}"
        elif not str_val_min is None:
            return f" > {str_val_min} {value_units}"
        elif not str_val_max is None:
            return f" < {str_val_max} {value_units}"
        elif not point_estimate is None:
            return f"{point_estimate} {value_units}"
        elif not str_text is None:
            return str_text
        else:
            return None

    @staticmethod
    def create_parameter_dict(row: pd.Series, param_name: str) -> dict:
        """Extract experimental parameter values from a dataframe row into a dictionary.
        
        Args:
            row: DataFrame row (Series) with exp_details_* columns.
            param_name: Parameter name (e.g., 'ph', 'temperature') to extract values for.
        
        Returns:
            dict: Dictionary with keys 'value_point_estimate', 'value_min', 'value_max', 'value_text', 'value_units'.
        """
        parameter_dict = {}

        point_est_col = f"exp_details_{param_name}_value_point_estimate"
        min_col = f"exp_details_{param_name}_value_min"
        max_col = f"exp_details_{param_name}_value_max"
        text_col = f"exp_details_{param_name}_value_text"
        units_col = f"exp_details_{param_name}_value_units"
        
        if point_est_col in row.index:
            parameter_dict['value_point_estimate'] = None if pd.isna(row[point_est_col]) else row[point_est_col]
        if min_col in row.index:
            parameter_dict['value_min'] = None if pd.isna(row[min_col]) else row[min_col]
        if max_col in row.index:
            parameter_dict['value_max'] = None if pd.isna(row[max_col]) else row[max_col]
        if text_col in row.index:
            parameter_dict['value_text'] = None if pd.isna(row[text_col]) else row[text_col]
        if units_col in row.index:
            parameter_dict["value_units"] = None if pd.isna(row[units_col]) else row[units_col]
        else:
            parameter_dict["value_units"] = ""
                        
        return parameter_dict

    @staticmethod
    def convert_exp_details_to_strings(df: pd.DataFrame) -> pd.DataFrame:
        """Convert experimental detail columns into formatted summary strings.
        
        Args:
            df: DataFrame with exp_details_* columns (from database query).
        
        Returns:
            pd.DataFrame: DataFrame with new exp_details_*_str columns containing formatted strings.
        """
        df_result = df.copy()
        
        parameter_cols = [col for col in df.columns if col.startswith("exp_details_")]
        
        unique_parameters = set()
        for col in parameter_cols:
            match_obj = re.match(r"exp_details_(.*?)_(value.*)", col)
            if match_obj:
                unique_parameters.add(match_obj.group(1))
        
        for parameter in sorted(unique_parameters):
            col_name = f"exp_details_{parameter}_str"
            df_result[col_name] = df.apply(
                lambda row: DataTransformer.parameter_cols_to_str(DataTransformer.create_parameter_dict(row, parameter)),
                axis=1
            )
        
        return df_result

    @staticmethod
    def get_cover_sheet_df(results_dict: Dict[str, Any], df_pv: pd.DataFrame=None) -> pd.DataFrame:
        """Generate cover sheet dataframe from model results dictionary.
        
        Args:
            results_dict: Dictionary with 'model_details' key containing model metadata.
            df_pv: DataFrame with chemical data.
        
        Returns:
            pd.DataFrame: Single-row dataframe with model summary information.
        """
        avg_std = DataQuerier.get_average_within_chemical_std(df_pv, property_name=results_dict["model_details"].get("propertyName", None)) if df_pv is not None else float("nan")
        if avg_std is not None and not np.isnan(avg_std):
            avg_std = round(avg_std, 3)

        cover_sheet_df = {
            "Model ID": [results_dict["model_details"].get("modelId", None)],
            "Model Name": [results_dict["model_details"].get("modelName", None)],
            "Property Name": [results_dict["model_details"].get("propertyName", None)],
            "Property Description": [results_dict["model_details"].get("propertyDescription", None)],
            "Property Units": [results_dict["model_details"].get("unitsModel", None)],
            "Dataset Name": [results_dict["model_details"].get("datasetName", None)],
            "Dataset Description": [results_dict["model_details"].get("datasetDescription", None)],
            "Descriptor Set": [results_dict["model_details"].get("descriptor_set_name", None)],
            "nTraining": [results_dict["model_details"].get("numTraining", None)],
            "nTest": [results_dict["model_details"].get("numPrediction", None)],
            "Average Standard Deviation of Property Value": [avg_std],
            "Method Name": [results_dict["model_details"].get("qsar_method", None)],
            "Method Description": [results_dict["model_details"].get("qsar_method_description", None)],
            "Number of Variables": [len(results_dict["model_details"].get("embedding", []))],
            "Applicability Domain": [results_dict["model_details"].get("applicabilityDomainName", None)]
        }
        if results_dict["model_details"].get("externalDatasetName", False):
            cover_sheet_df["External Dataset Name"] = [results_dict["model_details"].get("externalDatasetName", None)]
            cover_sheet_df["External Dataset Description"] = [results_dict["model_details"].get("externalDatasetDescription", None)]
            cover_sheet_df["nExternal"] = [results_dict["model_details"].get("numExternal", None)]
        cover_sheet_df = pd.DataFrame.from_dict(cover_sheet_df)
        return cover_sheet_df

    @staticmethod
    def get_statistics_df(results_dict: Dict[str, Any], is_binary=False) -> pd.DataFrame:
        """Generate statistics dataframe from model results dictionary.
        
        Args:
            results_dict: Dictionary with 'model_statistics' key containing performance metrics.
        
        Returns:
            pd.DataFrame: Single-row dataframe with training, CV, test, and AD statistics.
        """
        if not is_binary:
            statistics_df = {
                "nTraining": [results_dict["model_details"].get("numTraining", float("nan"))],
                "nTest": [results_dict["model_details"].get("numPrediction", float("nan"))],
                "PearsonRSQ_Training": [results_dict["model_statistics"].get("training_stats", {}).get("PearsonRSQ_Training", float("nan"))],
                "RMSE_Training": [results_dict["model_statistics"].get("training_stats", {}).get("RMSE_Training", float("nan"))],
                "MAE_Training": [results_dict["model_statistics"].get("training_stats", {}).get("MAE_Training", float("nan"))],
                "PearsonRSQ_CV_Training": [results_dict["model_statistics"].get("cv_stats", {}).get("PearsonRSQ_CV_Training", float("nan"))],
                "RMSE_CV_Training": [results_dict["model_statistics"].get("cv_stats", {}).get("RMSE_CV_Training", float("nan"))],
                "MAE_CV_Training": [results_dict["model_statistics"].get("cv_stats", {}).get("MAE_CV_Training", float("nan"))],
                "PearsonRSQ_Test": [results_dict["model_statistics"].get("test_stats", {}).get("PearsonRSQ_Test", float("nan"))],
                "RMSE_Test": [results_dict["model_statistics"].get("test_stats", {}).get("RMSE_Test", float("nan"))],
                "MAE_Test": [results_dict["model_statistics"].get("test_stats", {}).get("MAE_Test", float("nan"))],
                "Q2_Test": [results_dict["model_statistics"].get("test_stats", {}).get("Q2_Test", float("nan"))],
                "MAE_Test_inside_AD": [results_dict["model_statistics"].get("test_stats_AD", {}).get("MAE_Test_inside_AD", float("nan"))],
                "MAE_Test_outside_AD": [results_dict["model_statistics"].get("test_stats_AD", {}).get("MAE_Test_outside_AD", float("nan"))],
                "Coverage_Test": [results_dict["model_statistics"].get("test_stats_AD", {}).get("Coverage_Test", float("nan"))],
            }
            statistics_df.update({
                "nExternal": [results_dict["model_details"].get("num_external", float("nan"))],
                "PearsonRSQ_External": [results_dict["model_statistics"].get("ext_stats", {}).get("PearsonRSQ_External", float("nan"))],
                "RMSE_External": [results_dict["model_statistics"].get("ext_stats", {}).get("RMSE_External", float("nan"))],
                "MAE_External": [results_dict["model_statistics"].get("ext_stats", {}).get("MAE_External", float("nan"))],
                "MAE_External_inside_AD": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("MAE_External_inside_AD", float("nan"))],
                "MAE_External_outside_AD": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("MAE_External_outside_AD", float("nan"))],
                "Coverage_External": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("Coverage_External", float("nan"))]
            })
        else:
            statistics_df = {
                "nTraining": [results_dict["model_details"].get("numTraining", float("nan"))],
                "nTest": [results_dict["model_details"].get("numPrediction", float("nan"))],
                "Concordance_Training": [results_dict["model_statistics"].get("training_stats", {}).get("Concordance_Training", float("nan"))],
                "BA_Training": [results_dict["model_statistics"].get("training_stats", {}).get("BA_Training", float("nan"))],
                "Concordance_CV_Training": [results_dict["model_statistics"].get("cv_stats", {}).get("Concordance_CV_Training", float("nan"))],
                "BA_CV_Training": [results_dict["model_statistics"].get("cv_stats", {}).get("BA_CV_Training", float("nan"))],
                "Concordance_Test": [results_dict["model_statistics"].get("test_stats", {}).get("Concordance_Test", float("nan"))],
                "BA_Test": [results_dict["model_statistics"].get("test_stats", {}).get("BA_Test", float("nan"))],
                "BA_Test_inside_AD": [results_dict["model_statistics"].get("test_stats_AD", {}).get("BA_Test_inside_AD", float("nan"))],
                "BA_Test_outside_AD": [results_dict["model_statistics"].get("test_stats_AD", {}).get("BA_Test_outside_AD", float("nan"))],
                "Coverage_Test": [results_dict["model_statistics"].get("test_stats_AD", {}).get("Coverage_Test", float("nan"))],
            }
            statistics_df.update({
                "nExternal": [results_dict["model_details"].get("num_external", float("nan"))],
                "SN_External": [results_dict["model_statistics"].get("ext_stats", {}).get("SN_External", float("nan"))],
                "SP_External": [results_dict["model_statistics"].get("ext_stats", {}).get("SP_External", float("nan"))],
                "BA_External": [results_dict["model_statistics"].get("ext_stats", {}).get("BA_External", float("nan"))],
                "BA_External_inside_AD": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("BA_External_inside_AD", float("nan"))],
                "BA_External_outside_AD": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("BA_External_outside_AD", float("nan"))],
                "Coverage_External": [results_dict["model_statistics"].get("ext_stats_AD", {}).get("Coverage_External", float("nan"))]
            })
        statistics_df = pd.DataFrame(statistics_df).apply(lambda x: round(x, 2) if isinstance(x, float) else x)
        return statistics_df
    
    @staticmethod
    def get_modelStatistics(model: Model) -> dict:
        logging.warning("Running get_modelStatistics as modelStatistics was null or undefined for the provided model")
        try:
            is_binary = getattr(model, "is_binary", None)
            ad_measure_model = getattr(model, "applicabilityDomainName", None)
            run_AD = True if ad_measure_model else False
            ad_measures = ad_measure_model.split(" and ") if ad_measure_model else None
            df_training = getattr(model, "df_training", None)
            df_predictions_training = getattr(model, "df_preds_training_cv", None)
            df_predictions_test = getattr(model, "df_preds_test", None)
            df_predictions_all = getattr(model, "df_preds_training_cv", None)
            df_prediction = getattr(model, "df_prediction", None)
            df_pred_test = getattr(model, "df_preds_test", None)
            dataset_name_ext = getattr(model, "external_dataset_name", None)
            df_prediction_ext = getattr(model, "df_preds_external", None)
            df_pred_ext = getattr(model, "df_preds_external", None)
            
            qsar_method = getattr(model, "qsar_method", None)
            feature_selection = getattr(model, "feature_selection", False)
            descriptor_set_name = getattr(model, "descriptorSetName", None)
            splitting_name = getattr(model, "splittingName", None)
            dataset_name = getattr(model, "datasetName", None)
            params = set_hyper_parameters(qsar_method, feature_selection, descriptor_set_name, splitting_name, dataset_name, ad_measures)
            
            validity_dict = {"is_binary": is_binary, "df_predictions_test": df_predictions_test, "df_predictions_training": df_predictions_training, "df_training": df_training, "df_predictions_all": df_predictions_all, "df_prediction": df_prediction, "params": params, "df_pred_test": df_pred_test}
            if dataset_name_ext is not None:
                validity_dict.update({"dataset_name_ext": dataset_name_ext, "df_prediction_ext": df_prediction_ext, "df_pred_ext": df_pred_ext})
            validity_check = [name for name, value in validity_dict.items() if value is None or (isinstance(value, pd.DataFrame) and value.empty)]
            if validity_check:
                raise Exception(f"One or more required attributes are missing from the model: {validity_check}")
        except Exception as e:
            logging.error("Error occurred while fetching model statistics.")
            logging.error(e)
            return {}

        # training_stats and test_stats
        if is_binary:
            test_stats = calculate_binary_statistics(df_predictions_test, 0.5, "_Test")
            training_stats = calculate_binary_statistics(df_predictions_training, 0.5, "_Training")
        else:
            mean_exp_training = df_training["Property"].mean()
            test_stats = calculate_continuous_statistics(df_predictions_test, mean_exp_training, "_Test")        
            training_stats = calculate_continuous_statistics(df_predictions_training, mean_exp_training, "_Training")

        # cv_stats (from ModelBuilder.crossvalidate)
        if is_binary:
            cv_stats = calculate_binary_statistics(df_predictions_all, 0.5, "_CV_Training")
        else:
            mean_exp_training = df_predictions_all["exp"].mean()
            cv_stats = calculate_continuous_statistics(df_predictions_all, mean_exp_training, "_CV_Training")
        
        # ext_stats (from ModelBuilder.predict)
        if is_binary:
            ext_stats = calculate_binary_statistics(df_prediction_ext, 0.5, "_External")
        else:
            mean_exp_training = df_prediction_ext["exp"].mean()
            ext_stats = calculate_continuous_statistics(df_prediction_ext, mean_exp_training, "_External")

        # stats_dict
        stats_dict = {}
        if run_AD:
            for ad_measure in ad_measures:
                df_pred_test = runAD(df_training, df_prediction, params, model.embedding, df_pred_test, ad_measure, stats_dict, is_binary=is_binary, is_external=False)
    
            if len(ad_measure) > 1:
                adu.generate_consensus_ad(df_pred_test, stats_dict, ad_measure_model, is_binary=is_binary, is_external=False)

        # ext_stats_dict
        ext_stats_dict = {}
        if dataset_name_ext is not None:
            if run_AD:
                for ad_measure in ad_measures:
                    df_pred_ext = runAD(df_training, df_prediction_ext, params, model.embedding, df_pred_ext, ad_measure, ext_stats_dict, is_binary=is_binary, is_external=True)
        
                if len(ad_measure) > 1:
                    adu.generate_consensus_ad(df_pred_ext, ext_stats_dict, ad_measure_model, is_binary=is_binary, is_external=True)

        # results_dict
        results_dict = {}
        ms = {}
        results_dict["model_statistics"] = ms

        if len(stats_dict) > 0:
            ms["test_stats_all_AD"] = stats_dict

        training_stats.pop("Coverage_Training", None)
        ms["training_stats"] = training_stats
        
        if cv_stats:
            cv_stats.pop("Coverage_CV_Training", None)
            ms["cv_stats"] = cv_stats

        if ext_stats:
            ext_stats.pop("Coverage_External", None)
            ms["ext_stats"] = ext_stats

        test_stats.pop("Coverage_Test", None)
        ms["test_stats"] = test_stats

        if len(stats_dict) > 0:
            str_ad_measure_final = " and ".join(ad_measure_model)                        
            ms["test_stats_AD"] = stats_dict[str_ad_measure_final]
            ms["test_stats_all_AD"] = stats_dict
        
        if len(stats_dict) > 0 and ext_stats:
            external_ad = str_ad_measure_final + " External"
            ms["ext_stats_AD"] = ext_stats_dict[external_ad]
            ms["ext_stats_all_AD"] = ext_stats_dict

        # ad_stats and external_ad_stats
        ad_stats = (results_dict.get('model_statistics') or {}).get('test_stats_AD') or {}
        external_ad_stats = results_dict.get('model_statistics', {}).get('ext_stats_AD', {}) or {}
        external_ad_stat_key_mapping = {
            "ad_measure": "ad_measure_external",
            "MAE_External_inside_AD": "MAE_External_inside_AD",
            "MAE_External_outside_AD": "MAE_External_outside_AD",
            "mae_ratio": "mae_ratio_external",
            "Coverage_External": "Coverage_External",
            "BA_External_inside_AD": "BA_External_inside_AD",
            "BA_External_outside_AD": "BA_External_outside_AD",
            "ba_ratio": "ba_ratio_external"
        }
        external_ad_stats = {external_ad_stat_key_mapping.get(key, key): value for key, value in external_ad_stats.items()}

        modelStatistics = (
            (training_stats or {})
            | (cv_stats or {})
            | (test_stats or {})
            | ad_stats
            | (ext_stats or {})
            | external_ad_stats
        )

        return modelStatistics

    @staticmethod
    def get_records_df(df_pv: pd.DataFrame) -> pd.DataFrame:
        """Generate experimental records dataframe from property values dataframe.
        
        Args:
            df_pv: Property values dataframe from ExpDataGetter.
        
        Returns:
            pd.DataFrame: Experimental records with identifiers, sources, properties, and measurement details.
        """
        if df_pv is None:
            return None
        df_pv = DataTransformer.convert_exp_details_to_strings(df_pv)
        str_columns = [col for col in df_pv.columns if col.startswith("exp_details_") and col.endswith("_str")]
        exp_details_columns = {ExcelFormatter.clean_col_titles(col): df_pv[col] for col in str_columns}
        records_df = {
            "Exp Prop ID": df_pv.get("prop_value_id", None),
            "Canon QSAR SMILES": df_pv.get("canon_qsar_smiles", None),
            "Source DTXRID": df_pv.get("source_dtxrid", None),
            "Source DTXSID": df_pv.get("source_dtxsid", None),
            "Source CASRN": df_pv.get("source_casrn", None),
            "Source Chemical Name": df_pv.get("source_chemical_name", None),
            "Source SMILES": df_pv.get("source_smiles", None),
            "Mapped DTXCID": df_pv.get("mapped_dtxcid", None),
            "Mapped DTXSID": df_pv.get("mapped_dtxsid", None),
            "Mapped CAS": df_pv.get("mapped_casrn", None),
            "Mapped Chemical Name": df_pv.get("mapped_chemical_name", None),
            "Mapped SMILES": df_pv.get("mapped_smiles", None),
            "Mapped Molweight": df_pv.get("mapped_mol_weight", None),
            "Page URL": df_pv.get("direct_url", None),
            "Public Source Name": df_pv.get("public_source_name", None),
            "Public Source URL": df_pv.get("public_source_url", None),
            "Public Source Original Name": df_pv.get("public_source_original_name", None),
            "Public Source Original URL": df_pv.get("public_source_original_url", None),
            "Literature Source Citation": df_pv.get("literature_source_citation", None),
            "Literature Source DOI": df_pv.get("literature_source_doi", None),
            "Document Name": df_pv.get("brief_citation", None),
            "Value Original": df_pv.get("prop_value_original", None),
            "Value Max": df_pv.get("value_max", None),
            "Value Min": df_pv.get("value_min", None),
            "Value Point Estimate": df_pv.get("prop_value", None),
            "Value Units": df_pv.get("prop_unit", None),
            "QSAR Property Value": df_pv.get("qsar_property_value", None),
            "QSAR Property Units": df_pv.get("qsar_property_unit", None),
            **exp_details_columns,
            "Notes": df_pv.get("notes", None),
            "QC Flag": df_pv.get("qc_flag", None),
            "Flag Reason": df_pv.get("flag_reason", None),
        }
        records_df = pd.DataFrame.from_dict(records_df)
        return records_df

    @staticmethod
    def get_superheaders(records_df: pd.DataFrame, experimental_details_columns: Optional[list]=None) -> dict:
        """Generate logical groupings (superheaders) for records columns.
        
        Args:
            records_df: Records dataframe to categorize.
            experimental_details_columns: List of experimental details column names. 
        
        Returns:
            dict: Dictionary mapping superheader names (e.g., 'Identifiers', 'Source Metadata') to lists of column names.
        """
        if records_df is None or records_df.empty:
            return None
        if experimental_details_columns is None:
            experimental_details_columns = ["Measurement Method", "Media", "Percentage Organic Carbon", "Percentage Organic Matter", "pH", "Soil Type", "Temperature", "Testing Conditions", "Notes", "Pressure", "Reliability"]

        if "Notes" not in experimental_details_columns:
            experimental_details_columns.append("Notes")

        superheaders = {
            "Identifiers": ["Exp Prop ID", "Canon QSAR SMILES"],
            "Literature Source Metadata": ["Page URL", "Public Source Name", "Public Source URL", "Public Source Original Name", "Public Source Original URL", "Literature Source Citation", "Literature Source DOI", "Document Name"],
            "Source Chemical Metadata": ["Source DTXRID", "Source DTXSID", "Source CASRN", "Source Chemical Name", "Source SMILES"],
            "Mapped DSSTox Record Metadata": ["Mapped DTXCID", "Mapped DTXSID", "Mapped CAS", "Mapped Chemical Name", "Mapped SMILES", "Mapped Molweight"],
            "Property Value Data": ["Value Original", "Value Max", "Value Min", "Value Point Estimate", "Value Units", "QSAR Property Value", "QSAR Property Units"],
            "Experimental Details": experimental_details_columns,
            "Quality Control": ["QC Flag", "Flag Reason"]
        }

        superheaders["Other"] = [col for col in records_df.columns if col not in [val for sublist in superheaders.values() for val in sublist]]

        empty_superheaders = []
        for superheader in superheaders.keys():
            if superheaders[superheader]:
                superheaders[superheader] = [col for col in records_df.columns if col in superheaders[superheader]]
                if not superheaders[superheader]:
                    empty_superheaders.append(superheader)
            else:
                empty_superheaders.append(superheader)
        for superheader in empty_superheaders:
            logging.debug(f"Removing empty superheader: {superheader}")
            superheaders.pop(superheader, None)

        return superheaders

    @staticmethod
    def get_records_field_descriptions_df(experimental_parameters: Optional[pd.DataFrame]=None) -> pd.DataFrame:
        """Load field descriptions from resource file.

        Args:
            experimental_parameters: Optional dataframe with experimental parameter descriptions.
        
        Returns:
            pd.DataFrame: Records field names and descriptions from 'resources/records_field_descriptions.txt'.
        """
        PROJECT_ROOT = os.getenv("PROJECT_ROOT") or str(Path(__file__).resolve().parents[1])
        path_segments = [PROJECT_ROOT, "resources", "records_field_descriptions.txt"]
        records_field_descriptions_df = pd.read_csv(os.path.join(*path_segments), sep="\t")
        records_field_descriptions_df.columns = records_field_descriptions_df.columns.str.strip()
        records_field_descriptions_df = records_field_descriptions_df.map(lambda x: x.strip() if isinstance(x, str) else x)

        if experimental_parameters is not None:
            # Merge with experimental parameters if provided
            records_field_descriptions_df = pd.concat([records_field_descriptions_df, experimental_parameters], ignore_index=True)
        else:
            # Merge with local experimental parameters
            path_segments_params = [PROJECT_ROOT, "resources", "experimental_parameters_descriptions.txt"]
            experimental_parameters_df = pd.read_csv(os.path.join(*path_segments_params), sep="\t")
            experimental_parameters_df.columns = experimental_parameters_df.columns.str.strip()
            experimental_parameters_df = experimental_parameters_df.map(lambda x: x.strip() if isinstance(x, str) else x)

            records_field_descriptions_df = pd.concat([records_field_descriptions_df, experimental_parameters_df], ignore_index=True)
        logging.debug(f"records_field_descriptions_df:\n\tFields: {records_field_descriptions_df.Field.tolist()}")
        return records_field_descriptions_df

    @staticmethod
    def get_model_descriptors_df(results_dict: Dict[str, Any]) -> pd.DataFrame:
        """Generate model descriptors dataframe with definitions and classification.
        
        Args:
            results_dict: Dictionary with 'model_details' containing descriptor embedding and optional coefficients.
        
        Returns:
            pd.DataFrame: Descriptors with definitions, classification, and optionally coefficients.
        """
        model_descriptors_df = pd.DataFrame(results_dict["model_details"]["embedding"], columns=["Symbol"])

        PROJECT_ROOT = os.getenv("PROJECT_ROOT") or str(Path(__file__).resolve().parents[1])
        path_segments = [PROJECT_ROOT, "resources", "variable definitions.txt"]
        
        variable_definitions_df = pd.read_csv(os.path.join(*path_segments), sep="\t")
        variable_definitions_df = variable_definitions_df[variable_definitions_df.Set.isin(["All", results_dict["model_details"]["descriptor_set_name"]])]
        variable_definitions_df = variable_definitions_df.drop(columns=["Set"], errors="ignore")

        model_descriptors_df['Symbol'] = model_descriptors_df['Symbol'].astype(str)
        variable_definitions_df['Symbol'] = variable_definitions_df['Symbol'].astype(str)

        temp = model_descriptors_df.merge(variable_definitions_df, on="Symbol", how="left")
        temp = temp.rename(columns={"Symbol": "Descriptor", "Category": "Class"})

        try:
            has_coefficients = bool(results_dict.get("model_details", {}).get("model_coefficients", False))
        except Exception:
            has_coefficients = False

        if has_coefficients:
            coefficients = pd.DataFrame(results_dict["model_details"]["model_coefficients"])
            coefficients = coefficients.rename(columns={"name": "Descriptor", "coefficient": "Coefficient", "std_error": "Standard Error"})
            coefficients["Descriptor"] = coefficients["Descriptor"].astype(str)

            result = temp.merge(coefficients, on="Descriptor", how="right")
            result = ExcelFormatter.handle_accidental_formulas(result, how="formula")
        else:
            result = ExcelFormatter.handle_accidental_formulas(temp, how="formula")

        return result

    @staticmethod
    def get_model_descriptor_values_df(results_dict: Dict[str, Any], df_pred_cv: pd.DataFrame, df_pred_test: pd.DataFrame, df_training_model: pd.DataFrame, df_test_model: pd.DataFrame) -> pd.DataFrame:
        """Generate dataframe combining predictions with all descriptor values (DEPRECATED).
        
        This method is superseded by DataQuerier.query_model_descriptor_values_df() which provides
        the same functionality with direct database integration.
        
        Args:
            results_dict: Dictionary with model details (units, etc.).
            df_pred_cv: Cross-validation predictions for training set.
            df_pred_test: Predictions for test set.
            df_training_model: Training set descriptor values.
            df_test_model: Test set descriptor values.
        
        Returns:
            pd.DataFrame: All compounds with observed/predicted values and descriptor values.
        """
        units = results_dict["model_details"].get("unitsModel", "Units")
        columns = ["exp_prop_id", "dtxcid", "casrn", "preferred_name", "canon_qsar_smiles", "exp", "pred"]

        test = df_pred_test.loc[:, columns]
        test["Set"] = "Test"

        training = df_pred_cv.loc[:, columns]
        training["Set"] = "Training"

        full = pd.concat([test, training], ignore_index=True)
        full["canon_qsar_smiles"] = full["canon_qsar_smiles"].astype(str)
        full = full.rename(columns={
            "dtxcid": "DTXCID",
            "casrn": "CASRN",
            "preferred_name": "Preferred Name",
            "canon_qsar_smiles": "Canonical QSAR Ready Smiles",
            "exp": f"Observed ({units})",
            "pred": f"Predicted ({units})"
        })

        test_descriptors = df_test_model.drop(columns=["Property"])
        training_descriptors = df_training_model.drop(columns=["Property"])

        full_descriptors = pd.concat([test_descriptors, training_descriptors], ignore_index=True)
        full_descriptors["ID"] = full_descriptors["ID"].astype(str)
        full_descriptors = full_descriptors.rename(columns={"ID": "Canonical QSAR Ready Smiles"})

        final = full.merge(full_descriptors, on="Canonical QSAR Ready Smiles", how="left")
        final = final.rename(columns={
            "exp_prop_id": "Exp Prop ID"
        })

        final = ExcelFormatter.handle_accidental_formulas(final)

        return final

    @staticmethod
    def get_training_cv_predictions_df(df_training_cv: pd.DataFrame, units: Optional[str]="unitless") -> pd.DataFrame:
        """Format training set cross-validation predictions for Excel sheet.
        
        Args:
            df_training_cv: Cross-validation predictions dataframe.
        
        Returns:
            pd.DataFrame: Formatted predictions ready for Excel output.
        """
        exp_prop_id = df_training_cv.pop("exp_prop_id")
        df_training_cv.insert(0, "Exp Prop ID", exp_prop_id)
        df_training_cv.rename(columns={col: ExcelFormatter.clean_col_titles(col) for col in df_training_cv.columns}, inplace=True)
        df_training_cv.insert(df_training_cv.columns.get_loc("Pred") + 1, "Absolute Error", abs(df_training_cv["Exp"] - df_training_cv["Pred"]))
        df_training_cv.reindex(columns=["Exp Prop ID", "Canon QSAR SMILES", "DTXCID", "DTXSID", "CASRN", "Preferred Name", "SMILES", "Mol Weight", f"Observed ({units})", f"Predicted ({units})", f"Absolute Error ({units})", "CV Fold"], axis=1)
        return df_training_cv

    @staticmethod
    def get_test_set_predictions_df(df_test: pd.DataFrame, actual_ads: Optional[list]=None, units: Optional[str]="unitless") -> pd.DataFrame:
        """Format test set predictions for Excel sheet.
        
        Args:
            df_test: Test set predictions dataframe.
            actual_ads: List of applicability domain names to keep columns for. Others are dropped. Defaults to None (keep all).
        
        Returns:
            pd.DataFrame: Formatted predictions ready for Excel output.
        """
        exp_prop_id = df_test.pop("exp_prop_id")
        df_test.insert(0, "Exp Prop ID", exp_prop_id)

        if actual_ads is not None:
            applicability_domain_cols = [col for col in df_test.columns if "AD" in col]
            for col in applicability_domain_cols:
                temp_name = col.replace("AD_", "")
                temp_name = temp_name.replace("_", " ")
                if temp_name not in actual_ads:
                    df_test.pop(col)
        
        df_test.rename(columns={col: ExcelFormatter.clean_col_titles(col) for col in df_test.columns}, inplace=True)
        df_test.insert(df_test.columns.get_loc("Pred") + 1, "Absolute Error", abs(df_test["Exp"] - df_test["Pred"]))
        df_test.reindex(columns=["Exp Prop ID", "Canon QSAR SMILES", "DTXCID", "DTXSID", "CASRN", "Preferred Name", "SMILES", "Mol Weight", f"Observed ({units})", f"Pred ({units})", f"Absolute Error ({units})", *[col for col in df_test.columns if col.startswith("AD")]], axis=1)
        return df_test

    @staticmethod
    def get_external_predictions_df(df_ext: pd.DataFrame, ad_columns: Optional[list | str]=None, df_training: Optional[pd.DataFrame]=None, remove_log_p_descriptors: Optional[bool]=True, embedding: Optional[list[str]]=None, units: Optional[str]="unitless") -> pd.DataFrame:
        """Format external/validation set predictions for Excel sheet (DEPRECATED).
        
        This method is superseded by DataQuerier.query_external_predictions_df() which provides
        the same functionality with direct database integration and better error handling.
        
        Args:
            df_ext: External dataset predictions dataframe.
            ad_columns: List of applicability domain column names to include.
            df_training: Training dataset dataframe for handling applicability domains.
            remove_log_p_descriptors: Whether to remove logP descriptors. Defaults to True.
            embedding: List of embedding column names.
        
        Returns:
            pd.DataFrame: Formatted predictions ready for Excel output.
        """
        exp_prop_id = df_ext.pop("exp_prop_id")
        df_ext.insert(0, "Exp Prop ID", exp_prop_id)

        if ad_columns and df_training:
            if isinstance(ad_columns, str):
                ads = ad_columns.split(" and ")
            else:
                ads = ad_columns
            ad_test_columns = {}
            for ad in ads:
                df_ad_output, _ = adu.generate_applicability_domain_with_preselected_descriptors_from_dfs(
                        train_df=df_training.copy(), test_df=df_ext.copy(),
                        remove_log_p=remove_log_p_descriptors,
                        embedding=embedding, applicability_domain=ad,
                        filterColumnsInBothSets=False,
                        returnTrainingAD=False)
                ad_test_columns[f"AD {ad}"] = df_ad_output["AD"]

        df_ext.rename(columns={col: ExcelFormatter.clean_col_titles(col) for col in df_ext.columns}, inplace=True)
        df_ext.dropna(axis=0, subset=["Exp Prop ID", "Exp", "Pred"], how="any", inplace=True)
        df_ext.insert(df_ext.columns.get_loc("Pred") + 1, "Absolute Error", abs(df_ext["Exp"] - df_ext["Pred"]))
        df_ext.reindex(columns=["Exp Prop ID", "Canon QSAR SMILES", "DTXCID", "DTXSID", "CASRN", "Preferred Name", "SMILES", "Mol Weight", f"Observed ({units})", f"Predicted ({units})", f"Absolute Error ({units})", *[col for col in df_ext.columns if col.startswith("AD")]], axis=1)
        return df_ext
    
    @staticmethod
    def get_model_coefficients(model: Model) -> Optional[pd.DataFrame]:
        """Extract model coefficients and standard errors from model object.
        
        Args:
            model: Model object with regression coefficients (for reg, las, gcm methods only).
        
        Returns:
            Optional[pd.DataFrame]: Dataframe with descriptor names and coefficients, or None if model type doesn't support coefficients or extraction fails.
        """
        try: 
            if model is None:
                logging.error(f"Failed to load model")
                return None
            method_name = getattr(model, "qsar_method", False) or getattr(model, "regressor_name", False) or ""
            if not any(method in method_name for method in ["reg", "las", "gcm", "huber", "ransac", "theil_sen"]):
                logging.debug(f"Model has QSAR method that does not support coefficient retrieval: {method_name}")
                return None
            
            df_training = model.df_training
            y = df_training[df_training.columns[1]]
            X = df_training[model.embedding]
            
            coefficients_json = model.getOriginalRegressionCoefficients2(X, y)
            coefficients_dict = json.loads(coefficients_json)
            
            return coefficients_dict
            
        except Exception as e:
            logging.error(f"Error retrieving coefficients: {e}")
            traceback.print_exc()
            return None

    @staticmethod
    def create_results_dict(ad_measure_model, df_training, params, model, training_stats, test_stats, cv_stats, ext_stats, stats_dict, ext_stats_dict) -> dict:
        """Create a results_dict dictionary in the same way as in run_model_building_db.Results.
        
        Args:
            ad_measure_model: 
            df_training: 
            params: 
            model: Model object.
            training_stats: 
            test_stats: 
            cv_stats: 
            ext_stats: 
            stats_dict: 
            ext_stats_dict: 
        
        Returns:
            Optional[dict]: Dictionary with model information exactly like the result.json saved when creating models locally.
        """
        results_dict = {"params":params.to_dict()}
        
        md = model.get_model_description_dict()
        results_dict["model_details"] = md

        # Store the embedding length safely (handles None)
        embedding = getattr(model, "embedding", None)
        md["embedding_len"] = len(embedding) if embedding is not None else 0
        
        md["qsar_method_description"] = md.pop("description", None)
        md["qsar_method_description_url"] = md.pop("description_url", None)
        md.pop("embedding", None)
        md["embedding"] = embedding
        
        md.pop("descriptorService", None)
        
        md.pop("training_descriptor_std_devs", None)
        md.pop("training_descriptor_means", None)
        
        md["splittingName"] = params.splitting_name
        
        md["descriptor_set_name"] = params.descriptor_set_name
            
        qsar_method = params.qsar_method
        
        if qsar_method == 'reg' or qsar_method == 'las' or qsar_method == 'gcm':
            # results_dict['model_coefficients'] = json.loads(model.getOriginalRegressionCoefficients())
            y = df_training[df_training.columns[1]]
            X = df_training[model.embedding]
            results_dict["model_details"]['model_coefficients'] = json.loads(model.getOriginalRegressionCoefficients2(X, y))
        
        ms = {}
        results_dict["model_statistics"] = ms

        if stats_dict is not None and len(stats_dict) > 0:
            ms["test_stats_all_AD"] = stats_dict

        training_stats.pop("Coverage_Training", None)
        ms["training_stats"] = training_stats
        
        if cv_stats:
            cv_stats.pop("Coverage_CV_Training", None)
            ms["cv_stats"] = cv_stats

        if ext_stats:
            # print('ext_stats', json.dumps(ext_stats))
            ext_stats.pop("Coverage_External", None)
            ms["ext_stats"] = ext_stats

        test_stats.pop("Coverage_Test", None)
        ms["test_stats"] = test_stats

        if stats_dict is not None and len(stats_dict) > 0:
            str_ad_measure_final = " and ".join(ad_measure_model)                        
            ms["test_stats_AD"] = stats_dict[str_ad_measure_final]
            ms["test_stats_all_AD"] = stats_dict
        
        if stats_dict is not None and len(stats_dict) > 0 and ext_stats:
            external_ad = str_ad_measure_final + " External"
            ms["ext_stats_AD"] = ext_stats_dict[external_ad]
            ms["ext_stats_all_AD"] = ext_stats_dict
        
        return results_dict

# ============================================================
# EXCEL CREATOR CLASS
# ============================================================


class ModelToExcel:
    """Orchestrates creation of Excel workbooks with QSAR model summary reports.
    
    Manages the generation of all Excel sheets (cover sheet, statistics, records, predictions, etc.),
    formatting, charts, and hyperlinks. Uses ModelDataObjects for data management and delegaes
    formatting to ExcelFormatter, charting to ChartBuilder, and data queries to DataQuerier.
    """
    
    def __init__(
            self,
            model_data_objects: ModelDataObjects,
            excel_path: str="summary.xlsx",
            # Plotting/formatting options
            exclude_blank_columns: bool=True,
            include_value_original: bool=False,
            include_qc_columns: bool=False,
            display_dropped_columns: bool=False,
            add_subtotals: bool=True,
            create_records_superheaders: bool=True,
            log_plot: bool=True,
            colors: list[str]=["#CCFFCC", "#CCCCFF", "#FFCCCC", "#FFFFCC", "#CCFFFF"]
        ) -> None:
        """Initialize ModelToExcel instance for generating QSAR model summary reports.
        
        Orchestrates Excel workbook generation using data from ModelDataObjects and formatting
        helpers. All sheet dataframes are stored from ModelDataObjects during initialization.
        
        Args:
            model_data_objects: ModelDataObjects instance containing model, dataframes, and query configuration.
            excel_path: Output file path for generated Excel workbook. Defaults to 'summary.xlsx'.
            exclude_blank_columns: Remove completely empty columns from records sheet. Defaults to True.
            include_value_original: Include original (non-standardized) measured values in records. Defaults to False.
            include_qc_columns: Include QC flag and reason columns in records. Defaults to False.
            display_dropped_columns: Show which columns were dropped in field descriptions sheet. Defaults to False.
            add_subtotals: Add row count formulas above headers in data sheets. Defaults to True.
            create_records_superheaders: Group record columns under superheaders by category. Defaults to True.
            log_plot: Use logarithmic scale for prediction plot axes. Defaults to True.
            colors: Color palette for superheader cells (list of hex color strings). Defaults to EPA color palette.
        """
        self.excel_path = Path(excel_path)

        self.exclude_blank_columns = exclude_blank_columns
        self.include_value_original = include_value_original
        self.include_qc_columns = include_qc_columns
        self.display_dropped_columns = display_dropped_columns
        self.add_subtotals = add_subtotals
        self.create_records_superheaders = create_records_superheaders
        self.log_plot = log_plot
        self.colors = colors
        
        # Dataframes for sheets, generated first and stored in model_data_objects
        self.model_data_object = model_data_objects
        self.model = getattr(model_data_objects, "model", None)
        self.cover_sheet_df = getattr(model_data_objects, "cover_sheet_df", None)
        self.statistics_df = getattr(model_data_objects, "statistics_df", None)
        self.records_df = getattr(model_data_objects, "records_df", None)
        self.external_records_df = getattr(model_data_objects, "external_records_df", None)
        self.records_field_descriptions_df = getattr(model_data_objects, "records_field_descriptions_df", None)
        self.model_descriptors_df = getattr(model_data_objects, "model_descriptors_df", None)
        self.model_descriptor_values_df = getattr(model_data_objects, "model_descriptor_values_df", None)
        self.training_cv_predictions_df = getattr(model_data_objects, "training_cv_predictions_df", None)
        self.test_set_predictions_df = getattr(model_data_objects, "test_set_predictions_df", None)
        self.external_predictions_df = getattr(model_data_objects, "external_predictions_df", None)
        self.superheaders = getattr(model_data_objects, "superheaders", None)
        self.external_superheaders = getattr(model_data_objects, "external_superheaders", None)

    def cover_sheet(self, writer: ExcelWriter, cover_sheet: Optional[pd.DataFrame]=None) -> pd.DataFrame:
        """Create the cover sheet in the Excel workbook with model summary information.
        
        Transposes the cover sheet dataframe (properties as rows, values as column), applies formatting
        with bold labels and left alignment, and freezes the first column for readability.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            cover_sheet: Cover sheet dataframe with model metadata. If None, returns None.
        
        Returns:
            pd.DataFrame: The transposed cover sheet dataframe that was written, or None if input was None.
        """
        if cover_sheet is None:
            return None
        
        cover_sheet = cover_sheet.transpose().round(2)
        cover_sheet.reset_index(inplace=True, names=[""])

        workbook = writer.book
        worksheet = workbook.add_worksheet("Summary")
        
        # Create formats
        bold_format = workbook.add_format({"bold": True, "align": "left", "valign": "vcenter"})
        left_align_format = workbook.add_format({"align": "left", "valign": "vcenter"})
        
        # Manually write the cover sheet data
        for row_num, row_data in enumerate(cover_sheet.values):
            for col_num, value in enumerate(row_data):
                # First column (labels) uses bold format, rest use left align
                cell_format = bold_format if col_num == 0 else left_align_format
                worksheet.write(row_num, col_num, value, cell_format)
        
        worksheet.freeze_panes(0, 1)

        ExcelFormatter.set_column_width(writer, "Summary", cover_sheet, how="full", first_col_format=bold_format, col_width_pad=1, min_col_width=5)

        return cover_sheet

    def statistics(self, writer: ExcelWriter, statistics: Optional[pd.DataFrame]=None, is_binary: bool=False) -> pd.DataFrame:
        """Create the statistics sheet with model performance metrics.
        
        Organizes statistics into color-coded sections (Training, Cross-Validation, Test, Applicability Domain),
        uses rich text formatting for superscripts (R², subscripts), and includes an equation reference image.
        
        For continuous models: displays R², RMSE, and MAE.
        For binary models: displays Concordance and Balanced Accuracy (BA).
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            statistics: Statistics dataframe with performance metrics for all dataset splits. If None, returns None.
            is_binary: If True, uses binary model statistics (Concordance, BA). If False, uses continuous model statistics (R², RMSE, MAE).
        
        Returns:
            pd.DataFrame: The statistics dataframe that was written, or None if input was None.
        """
        if statistics is None:
            return None

        workbook = writer.book
        worksheet = workbook.add_worksheet("Statistics")

        if self.external_predictions_df is not None:
            has_external = True
            picture_start_cell = "A12"
        else:
            has_external = False
            picture_start_cell = "A8"

        format_center = workbook.add_format({
            "align": "center"
        })
        format_super = workbook.add_format({
            "font_script": 1
        })
        format_sub = workbook.add_format({
            "font_script": 2
        })
        format_number = workbook.add_format({
            "align": "center",
            "num_format": "0.00"
        })
        merge_format_training = workbook.add_format({
            "bold": True,
            "align": "center",
            "fg_color": "#D3D3D3"
        })
        merge_format_cv = workbook.add_format({
            "bold": True,
            "align": "center",
            "fg_color": self.colors[0 % len(self.colors)]
        })
        merge_format_test = workbook.add_format({
            "bold": True,
            "align": "center",
            "fg_color": self.colors[1 % len(self.colors)]
        })
        merge_format_ad = workbook.add_format({
            "bold": True,
            "align": "center",
            "fg_color": self.colors[2 % len(self.colors)]
        })
        if has_external:
            merge_format_external = workbook.add_format({
                "bold": True,
                "align": "center",
                "fg_color": self.colors[3 % len(self.colors)]
            })
            merge_format_ad_external = workbook.add_format({
                "bold": True,
                "align": "center",
                "fg_color": self.colors[4 % len(self.colors)]
            })

        # Make section headers
        worksheet.merge_range("A1:C1", f"Training Set ({statistics.at[0, 'nTraining']})", merge_format_training)
        worksheet.merge_range("D1:F1", f"5-Fold CV ({statistics.at[0, 'nTraining']})", merge_format_cv)
        worksheet.merge_range("A5:C5", f"Test Set ({statistics.at[0, 'nTest']})", merge_format_test)
        worksheet.merge_range("D5:F5", f"Test Set Applicability Domain Statistics", merge_format_ad)
        if has_external:
            worksheet.merge_range("A9:C9", f"External Set ({statistics.at[0, 'nExternal']})", merge_format_external)
            worksheet.merge_range("D9:F9", f"External Set Applicability Domain Statistics", merge_format_ad_external)

        if not is_binary:
            # Continuous model statistics layout
            # Make section sub-headers (column titles)
            worksheet.write_rich_string("A2", "R", format_super, "2", format_center)
            worksheet.write_rich_string("D2", "R", format_super, "2", format_center)
            worksheet.write_rich_string("A6", "R", format_super, "2", format_center)

            worksheet.write_string("B2", "RMSE", format_center)
            worksheet.write_string("E2", "RMSE", format_center)
            worksheet.write_string("B6", "RMSE", format_center)

            worksheet.write_string("C2", "MAE", format_center)
            worksheet.write_string("F2", "MAE", format_center)
            worksheet.write_string("C6", "MAE", format_center)

            worksheet.write_rich_string("D6", "MAE", format_sub, "Test", " Inside AD", format_center)
            worksheet.write_rich_string("E6", "MAE", format_sub, "Test", " Outside AD", format_center)
            worksheet.write_string("F6", "Fraction Inside AD", format_center)

            # Write statistics
            worksheet.write_number("A3", statistics.at[0, "PearsonRSQ_Training"], format_number)
            worksheet.write_number("B3", statistics.at[0, "RMSE_Training"], format_number)
            worksheet.write_number("C3", statistics.at[0, "MAE_Training"], format_number)

            worksheet.write_number("D3", statistics.at[0, "PearsonRSQ_CV_Training"], format_number)
            worksheet.write_number("E3", statistics.at[0, "RMSE_CV_Training"], format_number)
            worksheet.write_number("F3", statistics.at[0, "MAE_CV_Training"], format_number)

            worksheet.write_number("A7", statistics.at[0, "PearsonRSQ_Test"], format_number)
            worksheet.write_number("B7", statistics.at[0, "RMSE_Test"], format_number)
            worksheet.write_number("C7", statistics.at[0, "MAE_Test"], format_number)

            worksheet.write_number("D7", statistics.at[0, "MAE_Test_inside_AD"], format_number)
            worksheet.write_number("E7", statistics.at[0, "MAE_Test_outside_AD"], format_number)
            worksheet.write_number("F7", statistics.at[0, "Coverage_Test"], format_number)

            if has_external:
                worksheet.write_rich_string("A10", "R", format_super, "2", format_center)
                worksheet.write_string("B10", "RMSE", format_center)
                worksheet.write_string("C10", "MAE", format_center)

                worksheet.write_rich_string("D10", "MAE", format_sub, "External", " Inside AD", format_center)
                worksheet.write_rich_string("E10", "MAE", format_sub, "External", " Outside AD", format_center)
                worksheet.write_string("F10", "Fraction Inside AD", format_center)

                worksheet.write_number("A11", statistics.at[0, "PearsonRSQ_External"], format_number)
                worksheet.write_number("B11", statistics.at[0, "RMSE_External"], format_number)
                worksheet.write_number("C11", statistics.at[0, "MAE_External"], format_number)

                worksheet.write_number("D11", statistics.at[0, "MAE_External_inside_AD"], format_number)
                worksheet.write_number("E11", statistics.at[0, "MAE_External_outside_AD"], format_number)
                worksheet.write_number("F11", statistics.at[0, "Coverage_External"], format_number)

            img_path = os.path.join(os.getenv("PROJECT_ROOT"), "resources", "continuous_equations.png")
                
        else:
            # Binary / multiclass statistics layout
            num_categories = getattr(self.model, "num_categories", 2)
        
            if num_categories == 2:
            
                # Binary model statistics layout
                # Make section sub-headers (column titles)
                worksheet.write_string("A2", "Sensitivity", format_center)
                worksheet.write_string("D2", "Sensitivity", format_center)
                worksheet.write_string("A6", "Sensitivity", format_center)
    
                worksheet.write_string("B2", "Specificity", format_center)
                worksheet.write_string("E2", "Specificity", format_center)
                worksheet.write_string("B6", "Specificity", format_center)
    
                worksheet.write_string("C2", "Balanced Accuracy", format_center)
                worksheet.write_string("F2", "Balanced Accuracy", format_center)
                worksheet.write_string("C6", "Balanced Accuracy", format_center)
    
                worksheet.write_rich_string("D6", "BA", format_sub, "Test", " Inside AD", format_center)
                worksheet.write_rich_string("E6", "BA", format_sub, "Test", " Outside AD", format_center)
                worksheet.write_string("F6", "Fraction Inside AD", format_center)
    
                # Write statistics
                worksheet.write_number("A3", statistics.at[0, "SN_Training"], format_number)
                worksheet.write_number("B3", statistics.at[0, "SP_Training"], format_number)
                worksheet.write_number("C3", statistics.at[0, "BA_Training"], format_number)
    
                worksheet.write_number("D3", statistics.at[0, "SN_CV_Training"], format_number)
                worksheet.write_number("E3", statistics.at[0, "SP_CV_Training"], format_number)
                worksheet.write_number("F3", statistics.at[0, "BA_CV_Training"], format_number)
    
                worksheet.write_number("A7", statistics.at[0, "SN_Test"], format_number)
                worksheet.write_number("B7", statistics.at[0, "SP_Test"], format_number)
                worksheet.write_number("C7", statistics.at[0, "BA_Test"], format_number)
    
                worksheet.write_number("D7", statistics.at[0, "BA_Test_inside_AD"], format_number)
                worksheet.write_number("E7", statistics.at[0, "BA_Test_outside_AD"], format_number)
                worksheet.write_number("F7", statistics.at[0, "Coverage_Test"], format_number)
    
                if has_external:
                    worksheet.write_string("A10", "Sensitivity", format_center)
                    worksheet.write_string("B10", "Specificity", format_center)
                    worksheet.write_string("C10", "Balanced Accuracy", format_center)
    
                    worksheet.write_rich_string("D10", "BA", format_sub, "External", " Inside AD", format_center)
                    worksheet.write_rich_string("E10", "BA", format_sub, "External", " Outside AD", format_center)
                    worksheet.write_string("F10", "Fraction Inside AD", format_center)
    
                    worksheet.write_number("A11", statistics.at[0, "SN_External"], format_number)
                    worksheet.write_number("B11", statistics.at[0, "SP_External"], format_number)
                    worksheet.write_number("C11", statistics.at[0, "BA_External"], format_number)
    
                    worksheet.write_number("D11", statistics.at[0, "BA_External_inside_AD"], format_number)
                    worksheet.write_number("E11", statistics.at[0, "BA_External_outside_AD"], format_number)
                    worksheet.write_number("F11", statistics.at[0, "Coverage_External"], format_number)
    
                img_path = os.path.join(os.getenv("PROJECT_ROOT"), "resources", "binary_equations.png")

            elif num_categories == 3:
                    # Training
                    worksheet.write_string("A2", "Recall Class 0", format_center)
                    worksheet.write_string("B2", "Recall Class 1", format_center)
                    worksheet.write_string("C2", "Recall Class 2", format_center)
    
                    # CV
                    worksheet.write_string("D2", "Recall Class 0", format_center)
                    worksheet.write_string("E2", "Recall Class 1", format_center)
                    worksheet.write_string("F2", "Recall Class 2", format_center)
    
                    # Test
                    worksheet.write_string("A6", "Recall Class 0", format_center)
                    worksheet.write_string("B6", "Recall Class 1", format_center)
                    worksheet.write_string("C6", "Recall Class 2", format_center)
    
                    worksheet.write_rich_string("D6", "BA", format_sub, "Test", " Inside AD", format_center)
                    worksheet.write_rich_string("E6", "BA", format_sub, "Test", " Outside AD", format_center)
                    worksheet.write_string("F6", "Fraction Inside AD", format_center)
    
                    # Write statistics
                    worksheet.write_number("A3", statistics.at[0, "RECALL_CLASS_0_Training"], format_number)
                    worksheet.write_number("B3", statistics.at[0, "RECALL_CLASS_1_Training"], format_number)
                    worksheet.write_number("C3", statistics.at[0, "RECALL_CLASS_2_Training"], format_number)
    
                    worksheet.write_number("D3", statistics.at[0, "RECALL_CLASS_0_CV_Training"], format_number)
                    worksheet.write_number("E3", statistics.at[0, "RECALL_CLASS_1_CV_Training"], format_number)
                    worksheet.write_number("F3", statistics.at[0, "RECALL_CLASS_2_CV_Training"], format_number)
    
                    worksheet.write_number("A7", statistics.at[0, "RECALL_CLASS_0_Test"], format_number)
                    worksheet.write_number("B7", statistics.at[0, "RECALL_CLASS_1_Test"], format_number)
                    worksheet.write_number("C7", statistics.at[0, "RECALL_CLASS_2_Test"], format_number)
    
                    worksheet.write_number("D7", statistics.at[0, "BA_Test_inside_AD"], format_number)
                    worksheet.write_number("E7", statistics.at[0, "BA_Test_outside_AD"], format_number)
                    worksheet.write_number("F7", statistics.at[0, "Coverage_Test"], format_number)
    
                    if has_external:
                        worksheet.write_string("A10", "Recall Class 0", format_center)
                        worksheet.write_string("B10", "Recall Class 1", format_center)
                        worksheet.write_string("C10", "Recall Class 2", format_center)
    
                        worksheet.write_rich_string("D10", "BA", format_sub, "External", " Inside AD", format_center)
                        worksheet.write_rich_string("E10", "BA", format_sub, "External", " Outside AD", format_center)
                        worksheet.write_string("F10", "Fraction Inside AD", format_center)
    
                        worksheet.write_number("A11", statistics.at[0, "RECALL_CLASS_0_External"], format_number)
                        worksheet.write_number("B11", statistics.at[0, "RECALL_CLASS_1_External"], format_number)
                        worksheet.write_number("C11", statistics.at[0, "RECALL_CLASS_2_External"], format_number)
    
                        worksheet.write_number("D11", statistics.at[0, "BA_External_inside_AD"], format_number)
                        worksheet.write_number("E11", statistics.at[0, "BA_External_outside_AD"], format_number)
                        worksheet.write_number("F11", statistics.at[0, "Coverage_External"], format_number)
    
                    img_path = os.path.join(os.getenv("PROJECT_ROOT"), "resources", "ternary_equations.png")

        ExcelFormatter.set_column_width(writer, "Statistics", statistics, how="full")

        try:
            worksheet.insert_image(picture_start_cell, img_path, {"x_scale": 0.7, "y_scale": 0.7, "x_offset": 10, "y_offset": 2})
        except Exception as e:
            logging.error(f"Error inserting image in Statistics sheet: {e}")

        return statistics

    def records(self, writer: ExcelWriter, records: Optional[pd.DataFrame]=None, external: bool=False, add_subtotals: bool=True, exclude_blank_columns: bool=True, include_qc_columns: bool=False, include_value_original: bool=False) -> pd.DataFrame:
        """Create the records sheet in the Excel workbook with detailed experimental data.
        
        Includes autofilter for easy data filtering, frozen header row, and appropriately sized columns.
        Optionally groups columns under superheader categories by data type/source.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            records: Records dataframe with experimental data. If None, returns None.
            add_subtotals: Add row count formulas above headers. Defaults to True.
            exclude_blank_columns: Remove completely empty columns. Defaults to True.
            include_qc_columns: Include QC flag and reason columns. Defaults to False.
            include_value_original: Include original measured values column. Defaults to False.
        
        Returns:
            pd.DataFrame: The records dataframe that was written, or None if input was None.
        """
        if records is None:
            return None

        # Catch UserWarning from xlsxwriter when hyperlink limit is exceeded
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
        
            dropped_cols = set()
            if exclude_blank_columns:
                dropped_cols.update(records.columns[records.isnull().all()])
                records = records.dropna(axis=1, how="all")
            if not include_qc_columns:
                dropped_cols.update({"QC Flag", "Flag Reason"})
                records = records.drop(columns=["QC Flag", "Flag Reason"], errors="ignore")
            if not include_value_original:
                dropped_cols.update({"Value Original"})
                records = records.drop(columns=["Value Original"], errors="ignore")
            
            sheet_name = f"{'External ' if external else ''}Records"
            workbook = writer.book
            worksheet = workbook.add_worksheet(sheet_name)

            if self.create_records_superheaders:
                if external:
                    superheaders = getattr(self, "external_superheaders", None)
                else:
                    superheaders = getattr(self, "superheaders", None)
                if superheaders is None:
                    superheaders = DataTransformer.get_superheaders(records)

                if superheaders:
                    colors = self.colors
                    merge_formats = [workbook.add_format({"bold": True, "align": "center", "fg_color": color}) for color in colors]

                    other_cols = superheaders.get("Other", [])
                    records = records[[col for col in records.columns if col not in other_cols] + other_cols]

                    i = 0
                    for superheader in superheaders.keys():
                            for col in dropped_cols:
                                if col in superheaders[superheader]:
                                    superheaders[superheader].remove(col)
                            col_idxs = [records.columns.get_loc(col) for col in superheaders[superheader]]
                            if not col_idxs:
                                continue

                            start_col = xl_col_to_name(min(col_idxs))  # Get the column letter using xlsxwriter utility
                            end_col = xl_col_to_name(max(col_idxs))  # Get the column letter using xlsxwriter utility
                            superheader_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals, has_superheaders=self.create_records_superheaders)

                            logging.debug(f"Processing superheader: {superheader}\n\t{superheaders[superheader]}\n\tMerging Range: {start_col}{superheader_row}:{end_col}{superheader_row}")

                            if start_col == end_col:
                                worksheet.write_string(f"{start_col}{superheader_row}", superheader, merge_formats[i % len(merge_formats)])
                            else:
                                worksheet.merge_range(f"{start_col}{superheader_row}:{end_col}{superheader_row}", superheader, merge_formats[i % len(merge_formats)])
                            i += 1
            
            start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals, has_superheaders=self.create_records_superheaders)
            records.to_excel(writer, sheet_name=sheet_name, index=False, startrow=start_row)

            workbook = writer.book
            worksheet = writer.sheets[sheet_name]
            if add_subtotals:
                ExcelFormatter.add_subtotals(writer, sheet_name, records)
                worksheet.freeze_panes(3 + [0, 1][self.create_records_superheaders], 0)
            else:
                worksheet.freeze_panes(1 + [0, 1][self.create_records_superheaders], 0)

            col_widths = ExcelFormatter.set_column_width(writer, sheet_name, records, col_width_pad=6, how="header")
            ExcelFormatter.set_sig_figs(writer, sheet_name, records, columns=["Mapped Molweight", "QSAR Property Value"], sig_figs=3, col_widths=col_widths)
            ExcelFormatter.set_sig_figs(writer, sheet_name, records, columns=["Value Point Estimate", "Value Max", "Value Min"], sig_figs="scientific", col_widths=col_widths)
            ExcelFormatter.add_filter(writer, sheet_name, records, has_subtotals=add_subtotals, has_superheaders=self.create_records_superheaders)

            # Check if a UserWarning about hyperlinks was raised
            if w and any(issubclass(warning.category, UserWarning) for warning in w):
                logging.warning(f"Hyperlink limit exceeded in {sheet_name}. Maximum hyperlinks reached.")
        
        return records
    
    def records_field_descriptions(self, writer: ExcelWriter, records_field_descriptions: Optional[pd.DataFrame]=None) -> pd.DataFrame:
        """Create the records field descriptions sheet with documentation for all fields.
        
        Shows field names and descriptions for all columns in the records sheet. Can optionally group
        fields under superheader categories and show which columns were excluded. Includes frozen header
        and autofilter for searching.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            records_field_descriptions: Field documentation dataframe. If None, queries from instance or returns None.
        
        Returns:
            pd.DataFrame: The formatted field descriptions dataframe that was written, or None if input was None.
        """
        if records_field_descriptions is None:
            return None
        
        records = self.data_querier.query_records_df() if self.records_df is None else self.records_df
        if self.external_records_df is not None:
            records = pd.concat([records, self.external_records_df], ignore_index=True)

        temp = records.dropna(axis=1, how="all")

        dropped_columns = set()
        if self.exclude_blank_columns:
            dropped_columns.update(set(records.columns) - set(temp.columns))

        if not self.include_qc_columns:
            dropped_columns.update({"QC Flag", "Flag Reason"})

        if not self.include_value_original:
            dropped_columns.update({"Value Original"})

        records_field_descriptions = records_field_descriptions[~records_field_descriptions["Field"].isin(dropped_columns)]
        records_field_descriptions["Field"] = pd.Categorical(records_field_descriptions["Field"], categories=temp.columns, ordered=True)
        records_field_descriptions = records_field_descriptions.sort_values("Field")

        if self.display_dropped_columns and dropped_columns:
            records_field_descriptions = pd.concat([records_field_descriptions, pd.DataFrame({"Field": ["Dropped Columns"], "Description": [", ".join(list(dropped_columns))]})])
        
        workbook = writer.book
        worksheet = workbook.add_worksheet("Records Field Descriptions")

        startcol = 0
        if self.create_records_superheaders and self.records_df is not None:
            superheaders = getattr(self, "superheaders", None)
            external_superheaders = getattr(self, "external_superheaders", None)
            if external_superheaders is not None:
                superheaders = {key: [*value, *external_superheaders.get(key, [])] for key, value in superheaders.items()}
                superheaders.update({key: value for key, value in external_superheaders.items() if key not in superheaders})
            if superheaders is None:
                superheaders = DataTransformer.get_superheaders(self.records_df)
            
            colors = self.colors
            merge_formats = [workbook.add_format({"bold": True, "align": "center", "valign": "vcenter", "fg_color": color}) for color in colors]
            bold_format = workbook.add_format({"bold": True, "align": "center"})

            worksheet.write_string("A1", "Field Group", bold_format)

            records_field_descriptions["Field Group"] = records_field_descriptions["Field"].map(lambda x: next((k for k, v in superheaders.items() if x in v), "Other"))
            records_field_descriptions.reset_index(drop=True, inplace=True)

            i = 0
            for superheader in superheaders.keys():
                    row_idxs = records_field_descriptions[records_field_descriptions["Field"].isin(superheaders[superheader])].index.tolist()
                    if not row_idxs:
                        continue

                    start_row = min(row_idxs) + 2
                    end_row = max(row_idxs) + 2

                    logging.debug(f"Processing superheader: {superheader}\n\t{superheaders[superheader]}\n\tMerging Range: A{start_row}:A{end_row}")

                    if start_row == end_row:
                        worksheet.write_string(f"A{start_row}", superheader, merge_formats[i % len(merge_formats)])
                    else:
                        worksheet.merge_range(f"A{start_row}:A{end_row}", superheader, merge_formats[i % len(merge_formats)])
                    i += 1

            startcol = 1
        
        records_field_descriptions.dropna(subset=["Field"], inplace=True)

        records_field_descriptions[["Field", "Description"]].to_excel(writer, sheet_name="Records Field Descriptions", index=False, startcol=startcol)
        records_field_descriptions = records_field_descriptions[["Field Group", "Field", "Description"]]

        workbook = writer.book
        worksheet = writer.sheets["Records Field Descriptions"]
        worksheet.freeze_panes(1, 0)

        ExcelFormatter.set_column_width(writer, "Records Field Descriptions", records_field_descriptions, how="full", col_width_pad=1, min_col_width=5)
        ExcelFormatter.add_filter(writer, "Records Field Descriptions", records_field_descriptions)

        return records_field_descriptions
    
    def model_descriptors(self, writer: ExcelWriter, model_descriptors: Optional[pd.DataFrame]=None, add_subtotals: bool=True) -> pd.DataFrame:
        """Create the model descriptors sheet in the Excel workbook.
        
        Lists all descriptors used in the model with their definitions and classifications. 
        Includes model coefficients if available (for regression methods). Includes autofilter and properly sized columns.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            model_descriptors: Model descriptors dataframe. If None, returns None.
            add_subtotals: Add row count formulas above headers. Defaults to True.
        
        Returns:
            pd.DataFrame: The model descriptors dataframe that was written, or None if input was None.
        """
        if model_descriptors is None:
            return None
        
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        model_descriptors.to_excel(writer, sheet_name="Model Descriptors", index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets["Model Descriptors"]
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, "Model Descriptors", model_descriptors)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        col_widths = ExcelFormatter.set_column_width(writer, "Model Descriptors", model_descriptors, how="full")
        if "Coefficient" in model_descriptors.columns and "Standard Error" in model_descriptors.columns:
            ExcelFormatter.set_sig_figs(writer, "Model Descriptors", model_descriptors, columns=["Coefficient", "Standard Error"], sig_figs=3, col_widths=col_widths)
        ExcelFormatter.add_filter(writer, "Model Descriptors", model_descriptors, has_subtotals=add_subtotals)

        return model_descriptors
    
    def model_descriptor_values(self, writer: ExcelWriter, model_descriptor_values: Optional[pd.DataFrame]=None, add_subtotals: bool=True) -> pd.DataFrame:
        """Create the model descriptor values sheet with predictions and descriptor values.
        
        Shows all training and test compounds with their observed/predicted values, fold assignments,
        and all descriptor values used in the model. Includes subtotals, autofilter, and column widths.
        Applies significant figures formatting to all numerical columns.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            model_descriptor_values: Predictions and descriptor values for all data points. If None, returns None.
            add_subtotals: Add row count formulas above headers. Defaults to True.
        
        Returns:
            pd.DataFrame: The formatted descriptor values dataframe that was written, or None if input was None.
        """
        if model_descriptor_values is None:
            return None
        
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        model_descriptor_values.to_excel(writer, sheet_name="Model Descriptor Values", index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets["Model Descriptor Values"]
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, "Model Descriptor Values", model_descriptor_values)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        col_widths = ExcelFormatter.set_column_width(writer, "Model Descriptor Values", model_descriptor_values, min_col_width=7, col_width_pad=5, how="header")
        ExcelFormatter.set_sig_figs(writer, "Model Descriptor Values", model_descriptor_values, columns=None, sig_figs=3, col_widths=col_widths)
        ExcelFormatter.set_sig_figs(writer, "Model Descriptor Values", model_descriptor_values, columns=model_descriptor_values.columns.tolist()[9:], sig_figs="scientific", col_widths=col_widths)
        ExcelFormatter.add_filter(writer, "Model Descriptor Values", model_descriptor_values, has_subtotals=add_subtotals)

        return model_descriptor_values
    
    def training_cv_predictions(self, writer: ExcelWriter, training_cv_predictions: Optional[pd.DataFrame]=None, add_subtotals: bool=True, x_col: str=None, y_col: str=None, chart_size_px: int=520, pad_ratio: float=0.02, integer_ticks: bool=True, yx_offset_rows: int=3, col_width_pad: int=6, min_col_width: int=8, property_name: Optional[str]=None, property_units: Optional[str]=None) -> pd.DataFrame:
        """Create the training CV predictions sheet with observed vs predicted scatter plot.
        
        Displays cross-validation predictions for training set compounds with integrated scatter plot,
        compound metadata, fold assignments, and autofilter. Plot includes y=x reference line and equal axes.
        Applies significant figures formatting to observed and predicted columns.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            training_cv_predictions: Training cross-validation predictions dataframe. If None, returns None.
            add_subtotals: Add row count formulas. Defaults to True.
            x_col: Column for x-axis (observed values). Defaults to 'Exp'.
            y_col: Column for y-axis (predicted values). Defaults to 'Pred'.
            chart_size_px: Chart size in pixels. Defaults to 520.
            pad_ratio: Axis padding ratio. Defaults to 0.02.
            integer_ticks: Use integer tick spacing. Defaults to True.
            yx_offset_rows: Empty rows before y=x reference points. Defaults to 3.
            col_width_pad: Column width padding. Defaults to 6.
            min_col_width: Minimum column width. Defaults to 8.
            property_name: Property name for chart title. Defaults to None.
            property_units: Property units for axis labels. Defaults to None.
        
        Returns:
            pd.DataFrame: The formatted training predictions dataframe that was written, or None if input was None.
        """
        if training_cv_predictions is None:
            return None
        
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        training_cv_predictions.to_excel(writer, sheet_name="Training CV Predictions", index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets["Training CV Predictions"]
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, "Training CV Predictions", training_cv_predictions)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        col_widths = ExcelFormatter.set_column_width(writer, "Training CV Predictions", training_cv_predictions, min_col_width=min_col_width, col_width_pad=col_width_pad, how="header")
        ExcelFormatter.set_sig_figs(writer, "Training CV Predictions", training_cv_predictions, columns=[f"Observed ({property_units})", f"Predicted ({property_units})", f"Absolute Error ({property_units})", "Mol Weight"], sig_figs=3, col_widths=col_widths)
        ExcelFormatter.add_filter(writer, "Training CV Predictions", training_cv_predictions, has_subtotals=add_subtotals)
        ChartBuilder.add_plot(writer, workbook, "Training CV Predictions", "Training CV Predictions", training_cv_predictions, is_binary=self.model.is_binary, x_col=x_col, y_col=y_col, chart_size_px=chart_size_px, pad_ratio=pad_ratio, integer_ticks=integer_ticks, log_plot=self.log_plot, yx_offset_rows=yx_offset_rows, property_name=property_name, property_units=property_units, has_subtotals=add_subtotals)

        return training_cv_predictions
    
    def test_set_predictions(self, writer: ExcelWriter, test_set_predictions: Optional[pd.DataFrame]=None, add_subtotals: bool=True, x_col: str=None, y_col: str=None, chart_size_px: int=520, pad_ratio: float=0.02, integer_ticks: bool=True, yx_offset_rows: int=3, col_width_pad: int=6, min_col_width: int=8, property_name: Optional[str]=None, property_units: Optional[str]=None) -> pd.DataFrame:
        """Create the test set predictions sheet with observed vs predicted scatter plot and AD information.
        
        Displays test set predictions with compound identifiers, observed/predicted values, applicability domain
        membership, compound metadata, and integrated scatter plot with y=x reference line and equal axes.
        Applies significant figures formatting to observed and predicted columns.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            test_set_predictions: Test set predictions dataframe with AD columns. If None, returns None.
            add_subtotals: Add row count formulas. Defaults to True.
            x_col: Column for x-axis (observed values). Defaults to 'Exp'.
            y_col: Column for y-axis (predicted values). Defaults to 'Pred'.
            chart_size_px: Chart size in pixels. Defaults to 520.
            pad_ratio: Axis padding ratio. Defaults to 0.02.
            integer_ticks: Use integer tick spacing. Defaults to True.
            yx_offset_rows: Empty rows before y=x reference points. Defaults to 3.
            col_width_pad: Column width padding. Defaults to 6.
            min_col_width: Minimum column width. Defaults to 8.
            property_name: Property name for chart title. Defaults to None.
            property_units: Property units for axis labels. Defaults to None.
        
        Returns:
            pd.DataFrame: The formatted test predictions dataframe that was written, or None if input was None.
        """
        if test_set_predictions is None:
            return None
        
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        test_set_predictions.to_excel(writer, sheet_name="Test Set Predictions", index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets["Test Set Predictions"]
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, "Test Set Predictions", test_set_predictions)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        col_widths = ExcelFormatter.set_column_width(writer, "Test Set Predictions", test_set_predictions, min_col_width=min_col_width, col_width_pad=col_width_pad, how="header")
        ExcelFormatter.set_sig_figs(writer, "Test Set Predictions", test_set_predictions, columns=[f"Observed ({property_units})", f"Predicted ({property_units})", f"Absolute Error ({property_units})", "Mol Weight"], sig_figs=3, col_widths=col_widths)
        ExcelFormatter.add_filter(writer, "Test Set Predictions", test_set_predictions, has_subtotals=add_subtotals)

        ChartBuilder.add_plot(writer, workbook, "Test Set Predictions", "Test Set Predictions", test_set_predictions, is_binary=self.model.is_binary, x_col=x_col, y_col=y_col, chart_size_px=chart_size_px, pad_ratio=pad_ratio, integer_ticks=integer_ticks, log_plot=self.log_plot, yx_offset_rows=yx_offset_rows, property_name=property_name, property_units=property_units, has_subtotals=add_subtotals)

        return test_set_predictions

    def external_predictions(self, writer: ExcelWriter, external_predictions: Optional[pd.DataFrame]=None, add_subtotals: bool=True, x_col: str=None, y_col: str=None, chart_size_px: int=520, pad_ratio: float=0.02, integer_ticks: bool=True, yx_offset_rows: int=3, col_width_pad: int=6, min_col_width: int=8, property_name: Optional[str]=None, property_units: Optional[str]=None) -> Optional[pd.DataFrame]:
        """Create the external validation set predictions sheet with scatter plot.
        
        Displays external/validation dataset predictions with observed/predicted values, applicability domain
        membership, compound metadata, and integrated scatter plot with y=x reference line and equal axes. 
        Applies significant figures formatting to observed and predicted columns.
        Only created if external data is available.
        
        Args:
            writer: pandas ExcelWriter object for writing to the workbook.
            external_predictions: External dataset predictions dataframe. If None, returns None.
            add_subtotals: Add row count formulas. Defaults to True.
            x_col: Column for x-axis (observed values). Defaults to 'Exp'.
            y_col: Column for y-axis (predicted values). Defaults to 'Pred'.
            chart_size_px: Chart size in pixels. Defaults to 520.
            pad_ratio: Axis padding ratio. Defaults to 0.02.
            integer_ticks: Use integer tick spacing. Defaults to True.
            yx_offset_rows: Empty rows before y=x reference points. Defaults to 3.
            col_width_pad: Column width padding. Defaults to 6.
            min_col_width: Minimum column width. Defaults to 8.
            property_name: Property name for chart title. Defaults to None.
            property_units: Property units for axis labels. Defaults to None.
        
        Returns:
            Optional[pd.DataFrame]: The formatted external predictions dataframe that was written, or None if input was None.
        """
        if external_predictions is None:
            return None
        
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        external_predictions.to_excel(writer, sheet_name="External Predictions", index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets["External Predictions"]
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, "External Predictions", external_predictions)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        col_widths = ExcelFormatter.set_column_width(writer, "External Predictions", external_predictions, min_col_width=min_col_width, col_width_pad=col_width_pad, how="header")
        ExcelFormatter.set_sig_figs(writer, "External Predictions", external_predictions, columns=[f"Observed ({property_units})", f"Predicted ({property_units})", f"Absolute Error ({property_units})", "Mol Weight"], sig_figs=3, col_widths=col_widths)
        ExcelFormatter.add_filter(writer, "External Predictions", external_predictions, has_subtotals=add_subtotals)
        
        ChartBuilder.add_plot(writer, workbook, "External Predictions", "External Predictions", external_predictions, is_binary=self.model.is_binary, x_col=x_col, y_col=y_col, chart_size_px=chart_size_px, pad_ratio=pad_ratio, integer_ticks=integer_ticks, log_plot=self.log_plot, yx_offset_rows=yx_offset_rows, property_name=property_name, property_units=property_units, has_subtotals=add_subtotals)
        
        return external_predictions

    def create_excel(
        self,
        x_col: str=None,
        y_col: str=None,
        chart_size_px: int=520,
        pad_ratio: float=0.02,
        integer_ticks: bool=True,
        yx_offset_rows: int=3,
        col_width_pad: int=6,
        min_col_width: int=8,
        subset_prediction_configs: Optional[List[Dict[str, Any]]]=None
    ) -> None:
        logging.info("Creating detailed Excel...")
        self.excel_path.parent.mkdir(parents=True, exist_ok=True)
    

        # Commenting out the fallback because it violates the new architecture:
        # ModelToExcel should render only what it gets
        # if the caller didn’t pass external_predictions_df, then no external sheet should be created
        # it should not reach back into the model object and “discover” data

        # Fallback: if external predictions were not explicitly populated on the
        # ModelDataObjects, try to use the model's stored external predictions.
        # if self.external_predictions_df is None and self.model is not None:
        #     self.external_predictions_df = getattr(self.model, "df_preds_external", None)        
    
        with pd.ExcelWriter(self.excel_path, engine="xlsxwriter") as writer:
            workbook = writer.book
            workbook.nan_inf_to_errors = True
    
            logging.debug("Creating Cover Sheet...")
            self.cover_sheet(writer, self.cover_sheet_df)
    
            logging.debug("Creating Statistics...")
            self.statistics(writer, self.statistics_df, self.model.is_binary)
    
            logging.debug("Creating Records...")
            self.records(writer, self.records_df, external=False,
                add_subtotals=self.add_subtotals, exclude_blank_columns=self.exclude_blank_columns,
                include_qc_columns=self.include_qc_columns, include_value_original=self.include_value_original,
            )
    
            logging.debug("Creating External Records...")
            self.records(writer, self.external_records_df, external=True, add_subtotals=self.add_subtotals,
                exclude_blank_columns=self.exclude_blank_columns,
                include_qc_columns=self.include_qc_columns, include_value_original=self.include_value_original,
            )
    
            logging.debug("Creating Records Field Descriptions...")
            self.records_field_descriptions(writer, self.records_field_descriptions_df)
    
            logging.debug("Creating Model Descriptors...")
            self.model_descriptors(writer, self.model_descriptors_df, add_subtotals=self.add_subtotals)
    
            logging.debug("Creating Model Descriptor Values...")
            self.model_descriptor_values(writer, self.model_descriptor_values_df, add_subtotals=self.add_subtotals)
    
            property_name = None
            property_units = None
            
            # Get property name
            try:
                if self.model is not None and getattr(self.model, "propertyName", None):
                    property_name = self.model.propertyName
                elif (
                    self.cover_sheet_df is not None
                    and "Property Name" in self.cover_sheet_df.columns
                    and not self.cover_sheet_df["Property Name"].empty
                ):
                    property_name = self.cover_sheet_df["Property Name"].iloc[0]
            
                if property_name and "koc" in property_name.lower(): #TODO: is this needed? should handle in DB
                    property_name = "log Koc"
            except Exception:
                property_name = None
            
            # Get property units
            try:
                if self.model is not None and getattr(self.model, "unitsModel", None):
                    property_units = self.model.unitsModel
                elif (
                    self.cover_sheet_df is not None
                    and "Property Units" in self.cover_sheet_df.columns
                    and not self.cover_sheet_df["Property Units"].empty
                ):
                    property_units = self.cover_sheet_df["Property Units"].iloc[0]
            except Exception:
                property_units = None
    
            logging.debug("Creating Training CV Predictions...")
            self.training_cv_predictions(
                writer, self.training_cv_predictions_df,
                add_subtotals=self.add_subtotals, x_col=x_col, y_col=y_col,
                chart_size_px=chart_size_px, pad_ratio=pad_ratio,
                integer_ticks=integer_ticks, yx_offset_rows=yx_offset_rows,
                col_width_pad=col_width_pad, min_col_width=min_col_width,
                property_name=property_name, property_units=property_units
            )
    
            logging.debug("Creating Test Set Predictions...")
            self.test_set_predictions(
                writer, self.test_set_predictions_df,
                add_subtotals=self.add_subtotals, x_col=x_col, y_col=y_col,
                chart_size_px=chart_size_px, pad_ratio=pad_ratio,
                integer_ticks=integer_ticks, yx_offset_rows=yx_offset_rows,
                col_width_pad=col_width_pad, min_col_width=min_col_width,
                property_name=property_name, property_units=property_units
            )
    
            # Create External Predictions if we have any usable external source
            if self.external_predictions_df is not None and not self.external_predictions_df.empty:
                logging.debug("Creating External Predictions...")
                self.external_predictions(
                    writer, self.external_predictions_df,
                    add_subtotals=self.add_subtotals, x_col=x_col, y_col=y_col,
                    chart_size_px=chart_size_px, pad_ratio=pad_ratio,
                    integer_ticks=integer_ticks, yx_offset_rows=yx_offset_rows,
                    col_width_pad=col_width_pad, min_col_width=min_col_width,
                    property_name=property_name, property_units=property_units
                )
    
            if subset_prediction_configs:
                logging.debug("Creating subset prediction sheets...")
                subset_dfs = self.subset_predictions_sheets(writer, subset_prediction_configs)
    
            logging.debug("Adding hyperlinks...")
            try:
                if self.training_cv_predictions_df is not None:
                    ExcelFormatter.add_hyperlinks_to_sheet(
                        writer, "Records", "Training CV Predictions",
                        self.records_df, self.training_cv_predictions_df,
                        has_subtotals=self.add_subtotals,
                        source_has_superheaders=self.create_records_superheaders
                    )
            except Exception as e:
                logging.error(f"Error adding hyperlinks: {e}")
    
            try:
                ExcelFormatter.add_hyperlinks_to_sheet(
                    writer, "Records", "Test Set Predictions",
                    self.records_df, self.test_set_predictions_df,
                    has_subtotals=self.add_subtotals,
                    source_has_superheaders=self.create_records_superheaders
                )
            except Exception as e:
                logging.error(f"Error adding hyperlinks: {e}")
    
            try:
                if self.training_cv_predictions_df is not None:
                    ExcelFormatter.add_hyperlinks_to_sheet(
                        writer, "Training CV Predictions", "Records",
                        self.training_cv_predictions_df, self.records_df,
                        has_subtotals=self.add_subtotals,
                        target_has_superheaders=self.create_records_superheaders
                    )
            except Exception as e:
                logging.error(f"Error adding hyperlinks: {e}")
    
            try:
                ExcelFormatter.add_hyperlinks_to_sheet(
                    writer, "Test Set Predictions", "Records",
                    self.test_set_predictions_df, self.records_df,
                    has_subtotals=self.add_subtotals,
                    target_has_superheaders=self.create_records_superheaders
                )
            except Exception as e:
                logging.error(f"Error adding hyperlinks: {e}")
    
            if self.external_records_df is not None and self.external_predictions_df is not None:
                try:
                    ExcelFormatter.add_hyperlinks_to_sheet(
                        writer, "External Records", "External Predictions",
                        self.external_records_df, self.external_predictions_df,
                        has_subtotals=self.add_subtotals,
                        target_has_superheaders=self.create_records_superheaders
                    )
                except Exception as e:
                    logging.error(f"Error adding hyperlinks: {e}")
    
                try:
                    ExcelFormatter.add_hyperlinks_to_sheet(
                        writer, "External Predictions", "External Records",
                        self.external_predictions_df, self.external_records_df,
                        has_subtotals=self.add_subtotals,
                        target_has_superheaders=self.create_records_superheaders
                    )
                except Exception as e:
                    logging.error(f"Error adding hyperlinks: {e}")
    
            if subset_prediction_configs:
                for config in subset_prediction_configs:
                    try:
                        source_df = subset_dfs.get(config.get("sheet_name"))
                        target_df = self.records_df if config.get("source_set") in {"training", "test"} else self.external_records_df
                        ExcelFormatter.add_hyperlinks_to_sheet(
                            writer,
                            config.get("sheet_name"),
                            "Records",
                            df_source=source_df,
                            df_target=target_df,
                            has_subtotals=self.add_subtotals,
                            target_has_superheaders=self.create_records_superheaders
                        )
                    except Exception as e:
                        logging.error(f"Error adding hyperlinks for subset sheet {config.get('sheet_name')}: {e}")
    
            logging.info(f"Done creating detailed Excel! (model_id = {self.model.modelId})\n\tFile: {self.excel_path}")

    def update_statistics(self, upload_to_db: bool=False, session: Optional[Session]=None, user_id: Optional[str]=None) -> dict[dict[str, float]]:
        """
        Update the statistics for the model and optionally upload to the database.
        """
        if session is None:
            querier = getattr(self.model_data_object, "data_querier", None)
            session = getattr(querier, "repository", None)
            if session is None:
                session = get_project_repository()
        if is_mongo_repository(session):
            from db.mongo_model_data import get_model_statistics, update_model_statistics
            previous = get_model_statistics(session, self.model.modelId)
            updates = {name: self.statistics_df.at[0, name] for name in self.statistics_df
                       if name not in {"nTraining", "nTest", "nExternal"}}
            if upload_to_db:
                update_model_statistics(session, self.model.modelId, updates)
            return {name: {"old": previous.get(name), "new": value} for name, value in updates.items()}

        if session is None:
            session = DataQuerier.getSession(DataQuerier.getEngine())
        if upload_to_db:
            if user_id is None:
                user_id = DataQuerier.get_current_user_id()

        stats_df = self.statistics_df
        stats = {}
        for stat in stats_df:
            if stat not in ["nTraining", "nTest", "nExternal"]:
                old_value, new_value = update_statistic_value(DataQuerier.ensure_static_session(session), self.model.modelId, stat, stats_df.at[0, stat], user_id, upload_to_db)
                stats[stat] = {"old": old_value, "new": new_value}
        
        logging.debug(f"Updated statistics for model {self.model.modelId}:\n{json.dumps(stats, indent=4)}")
        
        return stats

    def _get_predictions_df_by_source(self, source_set: str) -> Optional[pd.DataFrame]:
        """
        Return the appropriate predictions dataframe for a requested source set.

        Args:
            source_set: One of {"training", "test", "external"}.

        Returns:
            Predictions dataframe or None.
        """
        source_set = source_set.lower().strip()

        if source_set in {"training", "train", "cv"}:
            return self.training_cv_predictions_df
        elif source_set in {"test", "test_set"}:
            return self.test_set_predictions_df
        elif source_set in {"external", "ext", "validation"}:
            return self.external_predictions_df
        else:
            raise ValueError(
                f"Invalid source_set='{source_set}'. Expected one of "
                f"'training', 'test', or 'external'."
            )

    @staticmethod
    def _normalize_chemical_key_series(s: pd.Series) -> pd.Series:
        """
        Normalize identifier columns so joins are less fragile.
        """
        return (
            s.astype(str)
             .fillna("")
             .str.strip()
        )

    def _load_chemical_list_tsv(
        self,
        chemical_list_tsv: Union[str, Path],
        id_columns: dict[str, str]={"DTXCID": "DTXCID", "canon_qsar_smiles": "Canon QSAR SMILES", "smiles": "SMILES"},
    ) -> pd.DataFrame:
        """
        Load a TSV chemical list and normalize the requested identifier columns.

        Args:
            chemical_list_tsv: Path to TSV file containing desired chemicals.
            id_columns: Identifier columns to expect in the TSV, mapping internal names to file column names.

        Returns:
            Normalized dataframe.
        """
        chemical_list_tsv = Path(chemical_list_tsv)
        if not chemical_list_tsv.exists():
            raise FileNotFoundError(f"Chemical list TSV not found: {chemical_list_tsv}")

        df_list = pd.read_csv(chemical_list_tsv, sep="\t", dtype=str)

        missing = [c for c in id_columns.keys() if c not in df_list.columns]
        if missing:
            raise ValueError(
                f"Chemical list TSV is missing required columns: {missing}. "
                f"Found columns: {list(df_list.columns)}"
            )

        for col in id_columns.keys():
            df_list.rename(columns={col: id_columns.get(col, col)}, inplace=True)
            df_list[col] = self._normalize_chemical_key_series(df_list[id_columns.get(col, col)])

        df_list = df_list.drop_duplicates(subset=id_columns.values()).copy()
        return df_list

    @staticmethod
    def _make_unique_sheet_name(writer: ExcelWriter, base_name: str) -> str:
        """
        Make a unique Excel sheet name to avoid collisions.
        """
        base_name = base_name[:31]  # Excel sheet name limit
        existing = set(writer.sheets.keys())

        if base_name not in existing:
            return base_name

        i = 2
        while True:
            suffix = f" ({i})"
            candidate = base_name[:31 - len(suffix)] + suffix
            if candidate not in existing:
                return candidate
            i += 1

    @staticmethod
    def _safe_mean_absolute_error(y_true: pd.Series, y_pred: pd.Series) -> float:
        if len(y_true) == 0:
            return np.nan
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def _safe_rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
        if len(y_true) == 0:
            return np.nan
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def _safe_r2(y_true: pd.Series, y_pred: pd.Series) -> float:
        """
        Pearson R^2 style metric, matching the statistics sheet naming.
        """
        if len(y_true) < 2:
            return np.nan
        corr = np.corrcoef(y_true, y_pred)[0, 1]
        if pd.isna(corr):
            return np.nan
        return float(corr ** 2)

    @staticmethod
    def _infer_ad_mask(df: pd.DataFrame) -> Optional[pd.Series]:
        """
        Try to infer AD membership from available columns.

        Returns:
            Boolean mask where True means inside AD, or None if no usable AD column is found.
        """
        candidate_cols = [c for c in df.columns if c.startswith("AD") or c.startswith("Ad")]
        if not candidate_cols:
            return None

        # Prefer the union of the AD columns if multiple are present
        if len(candidate_cols) > 1:
            combined = pd.Series(True, index=df.index)
            for col in candidate_cols:
                vals = df[col]
                if vals.dtype == bool:
                    combined &= vals.fillna(False)
                else:
                    lowered = vals.astype(str).str.lower().str.strip()
                    combined &= lowered.isin(["true", "yes", "1"])
            return combined

        # Otherwise, prefer the first AD column that looks boolean-like
        for col in candidate_cols:
            vals = df[col]
            if vals.dtype == bool:
                return vals.fillna(False)

            # Common encodings: 1/0, Yes/No, True/False
            lowered = vals.astype(str).str.lower().str.strip()
            if lowered.isin(["true", "false", "yes", "no", "1", "0"]).any():
                return lowered.isin(["true", "yes", "1"])

        return None

    def _write_subset_metrics_table(
        self,
        writer: ExcelWriter,
        sheet_name: str,
        df_subset: pd.DataFrame,
        start_row: int,
        x_col: str,
        y_col: str,
    ) -> int:
        """
        Write a compact metrics table below the chart area.

        Returns:
            Next available row after the table.
        """
        workbook = writer.book
        worksheet = writer.sheets[sheet_name]

        # Formats
        header_fmt = workbook.add_format({
            "bold": True,
            "align": "center",
            "valign": "vcenter",
            "bg_color": "#D9EAD3",
            "border": 1
        })
        value_fmt = workbook.add_format({
            "align": "center",
            "num_format": "0.000",
            "border": 1
        })
        label_fmt = workbook.add_format({
            "align": "left",
            "border": 1
        })
        format_super = workbook.add_format({
            "font_script": 1
        })
        format_sub = workbook.add_format({
            "font_script": 2
        })

        # Determine metrics
        y_true = pd.to_numeric(df_subset[x_col], errors="coerce")
        y_pred = pd.to_numeric(df_subset[y_col], errors="coerce")
        valid_mask = y_true.notna() & y_pred.notna()
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]

        r2 = self._safe_r2(y_true, y_pred)
        rmse = self._safe_rmse(y_true, y_pred)
        mae = self._safe_mean_absolute_error(y_true, y_pred)

        inside_ad_mask = self._infer_ad_mask(df_subset)
        mae_inside = np.nan
        mae_outside = np.nan
        ad_coverage = np.nan

        if inside_ad_mask is not None:
            inside_ad_mask = inside_ad_mask[valid_mask]
            if inside_ad_mask.any():
                mae_inside = self._safe_mean_absolute_error(y_true[inside_ad_mask], y_pred[inside_ad_mask])
            if (~inside_ad_mask).any():
                mae_outside = self._safe_mean_absolute_error(y_true[~inside_ad_mask], y_pred[~inside_ad_mask])
            ad_coverage = float(inside_ad_mask.mean())

        # Write table
        worksheet.write(start_row, 0, "Metric", header_fmt)
        worksheet.write(start_row, 1, "Value", header_fmt)

        metrics = [
            ("R2", r2),
            ("RMSE", rmse),
            ("MAE", mae),
            ("MAE inside AD", mae_inside),
            ("MAE outside AD", mae_outside),
            ("Fraction Inside AD", ad_coverage),
        ]

        source_set = ""
        if "training" in sheet_name.lower():
            source_set = "Training"
        elif "test" in sheet_name.lower():
            source_set = "Test"
        elif "external" in sheet_name.lower():
            source_set = "External"

        row = start_row + 1
        for label, value in metrics:
            if "R2" in label:
                worksheet.write_rich_string(row, 0, "R", format_super, "2", label_fmt)
            elif "inside" in label:
                worksheet.write_rich_string(row, 0, "MAE", format_sub, source_set, " Inside AD", label_fmt)
            elif "outside" in label:
                worksheet.write_rich_string(row, 0, "MAE", format_sub, source_set, " Outside AD", label_fmt)
            else:
                worksheet.write(row, 0, label, label_fmt)
            if pd.isna(value):
                worksheet.write_blank(row, 1, None, value_fmt)
            else:
                worksheet.write_number(row, 1, float(value), value_fmt)
            row += 1

        return row

    def subset_predictions_sheet(
        self,
        writer: ExcelWriter,
        chemical_list_tsv: Union[str, Path],
        source_set: str,
        sheet_name: str,
        id_columns: dict[str, str]={"DTXCID": "DTXCID", "canon_qsar_smiles": "Canon QSAR SMILES", "smiles": "SMILES"},
        match_mode: Literal["any", "all"]="any",
        add_subtotals: bool=True,
        x_col: str=None,
        y_col: str=None,
        chart_size_px: int=520,
        pad_ratio: float=0.02,
        integer_ticks: bool=True,
        yx_offset_rows: int=3,
        col_width_pad: int=6,
        min_col_width: int=8,
        property_name: Optional[str]=None,
        property_units: Optional[str]=None,
        overwrite: bool=False,
    ) -> Optional[pd.DataFrame]:
        """
        Create a subset predictions sheet filtered by a TSV chemical list.

        Args:
            writer: ExcelWriter object.
            chemical_list_tsv: TSV file containing desired chemicals.
            source_set: One of {"training", "test", "external"}.
            sheet_name: Desired output sheet name.
            id_columns: Columns used to match chemicals between list and predictions.
            match_mode: "any" means keep a row if any ID matches, "all" requires all non-empty IDs to match.
            add_subtotals: Whether to include subtotals row and frozen panes like other prediction sheets.
            x_col: x-axis column for the plot.
            y_col: y-axis column for the plot.
            chart_size_px: Chart size.
            pad_ratio: Chart padding.
            integer_ticks: Use integer ticks.
            yx_offset_rows: Empty rows between data and y=x reference line.
            col_width_pad: Column width padding.
            min_col_width: Minimum width.
            property_name: Chart title property name.
            property_units: Units for chart labels.
            overwrite: If True, overwrite existing sheet name if present; otherwise auto-rename.

        Returns:
            Filtered dataframe, or None if no matches.
        """
        predictions_df = self._get_predictions_df_by_source(source_set)
        if predictions_df is None or predictions_df.empty:
            logging.warning(f"No predictions dataframe available for source_set='{source_set}'.")
            return None

        df_list = self._load_chemical_list_tsv(chemical_list_tsv, id_columns=id_columns)

        # Work on copies so we don't mutate stored dfs
        df_pred = predictions_df.copy()

        # Normalize matching columns when present
        usable_cols = [c for c in id_columns.values() if c in df_pred.columns and c in df_list.columns]
        if not usable_cols:
            raise ValueError(
                f"No usable join columns found. Predictions columns: {list(df_pred.columns)}; "
                f"List columns: {list(df_list.columns)}"
            )

        for col in usable_cols:
            df_pred[col] = self._normalize_chemical_key_series(df_pred[col])

        # Build filtered dataframe
        if match_mode == "all":
            merged = df_pred.merge(
                df_list[usable_cols].drop_duplicates(),
                on=usable_cols,
                how="inner"
            )
        elif match_mode == "any":
            mask = pd.Series(False, index=df_pred.index)
            for col in usable_cols:
                allowed = set(df_list[col].dropna().astype(str).str.strip())
                mask = mask | df_pred[col].isin(allowed)
            merged = df_pred.loc[mask].copy()
        else:
            raise ValueError("match_mode must be either 'any' or 'all'.")

        if merged.empty:
            logging.warning(
                f"Subset sheet '{sheet_name}' produced no rows for source_set='{source_set}'."
            )
            return None

        # Preserve original column order
        merged = merged[[c for c in predictions_df.columns if c in merged.columns]].copy()

        # Prevent accidental duplicates in output rows
        merged = merged.drop_duplicates().reset_index(drop=True)

        # Resolve sheet name collisions
        final_sheet_name = sheet_name
        if final_sheet_name in writer.sheets:
            if overwrite:
                # xlsxwriter doesn't support deleting sheets; use a unique replacement name instead
                final_sheet_name = self._make_unique_sheet_name(writer, sheet_name)
            else:
                final_sheet_name = self._make_unique_sheet_name(writer, sheet_name)

        # Write dataframe
        start_row = ExcelFormatter.get_header_row(has_subtotals=add_subtotals)
        merged.to_excel(writer, sheet_name=final_sheet_name, index=False, startrow=start_row)

        workbook = writer.book
        worksheet = writer.sheets[final_sheet_name]

        # Add subtotals / freeze panes
        if add_subtotals:
            ExcelFormatter.add_subtotals(writer, final_sheet_name, merged)
            worksheet.freeze_panes(3, 0)
        else:
            worksheet.freeze_panes(1, 0)

        # Formatting matches prediction sheets
        if source_set.lower() == "external":
            min_col_width = max(min_col_width, 15)
        
        col_widths = ExcelFormatter.set_column_width(
            writer,
            final_sheet_name,
            merged,
            min_col_width=min_col_width,
            col_width_pad=col_width_pad,
            how="header"
        )

        # Try to format the key numeric columns if present
        sig_cols = []
        for candidate in [f"Observed ({property_units})", f"Predicted ({property_units})", f"Absolute Error ({property_units})", "Mol Weight"]:
            if candidate in merged.columns:
                sig_cols.append(candidate)

        if sig_cols:
            ExcelFormatter.set_sig_figs(
                writer,
                final_sheet_name,
                merged,
                columns=sig_cols,
                sig_figs=3,
                col_widths=col_widths
            )

        ExcelFormatter.add_filter(writer, final_sheet_name, merged, has_subtotals=add_subtotals)

        # Chart using same plot builder as full test sheet
        ChartBuilder.add_plot(
            writer,
            workbook,
            final_sheet_name,
            final_sheet_name,
            merged,
            is_binary=self.model.is_binary,
            x_col=x_col,
            y_col=y_col,
            chart_size_px=chart_size_px,
            pad_ratio=pad_ratio,
            integer_ticks=integer_ticks,
            log_plot=self.log_plot,
            yx_offset_rows=yx_offset_rows,
            property_name=property_name,
            property_units=property_units,
            has_subtotals=add_subtotals
        )

        # Write summary metrics table below the plot
        # Place it a bit below the chart area so it won't overlap.
        metrics_start_row = start_row + len(merged) + 6
        self._write_subset_metrics_table(
            writer=writer,
            sheet_name=final_sheet_name,
            df_subset=merged,
            start_row=metrics_start_row,
            x_col=x_col or f"Observed ({property_units})" if f"Observed ({property_units})" in merged.columns else "Exp",
            y_col=y_col or f"Predicted ({property_units})" if f"Predicted ({property_units})" in merged.columns else "Pred",
        )

        return merged

    def subset_predictions_sheets(
        self,
        writer: ExcelWriter,
        configs: list[dict],
    ) -> dict[str, pd.DataFrame]:
        """
        Generate multiple subset prediction sheets from a list of configuration dicts.

        Each config can contain:
            - chemical_list_tsv (str or Path): Path to TSV file with chemical identifiers. (Required)
            - source_set (str): The source set to use for the subset predictions. (Required)
            - sheet_name (str): The name of the sheet to create. (Required)
            - id_columns (dict[str, str]): The columns to use as identifiers, mapping internal names to file column names.
            - match_mode (str): The mode for matching chemicals.
            - add_subtotals (bool): Whether to add subtotals to the sheet.
            - x_col (str): The column to use for the x-axis.
            - y_col (str): The column to use for the y-axis.
            - chart_size_px (Tuple[int, int]): The size of the chart in pixels.
            - pad_ratio (float): The padding ratio for the chart.
            - integer_ticks (bool): Whether to use integer ticks on the axes.
            - yx_offset_rows (int): The number of rows to offset the chart.
            - col_width_pad (float): The padding for column widths.
            - min_col_width (float): The minimum column width.
            - property_name (str): The name of the property being analyzed.
            - property_units (str): The units of the property being analyzed.
            - overwrite (bool): Whether to overwrite existing sheets.

        Returns:
            dict mapping output sheet name -> dataframe
        """
        outputs = {}
        for cfg in configs:
            cfg = cfg.copy()
            if "property_units" not in cfg:
                cfg["property_units"] = self.model.unitsModel if self.model is not None else self.cover_sheet_df["Property Units"].iloc[0] if not self.cover_sheet_df["Property Units"].empty else None
            if "property_name" not in cfg:
                property_name = self.model.propertyName if self.model is not None else self.cover_sheet_df["Property Name"].iloc[0] if not self.cover_sheet_df["Property Name"].empty else None
                if "koc" in property_name.lower():
                    property_name = "log Koc"
                cfg["property_name"] = property_name
            if "x_col" not in cfg:
                cfg["x_col"] = f"Observed ({cfg.get('property_units', '')})" if f"Observed ({cfg.get('property_units', '')})" in self.training_cv_predictions_df.columns else "Exp"
            if "y_col" not in cfg:
                cfg["y_col"] = f"Predicted ({cfg.get('property_units', '')})" if f"Predicted ({cfg.get('property_units', '')})" in self.training_cv_predictions_df.columns else "Pred"
            df = self.subset_predictions_sheet(writer=writer, **cfg)
            if df is not None:
                outputs[cfg.get("sheet_name", "Subset Predictions")] = df
        return outputs

# ============================================================
# TEST FUNCTIONS AND MISCELLANEOUS STUFF
# ============================================================


def update_excel_summaries(username: str, model_ids: Optional[list[int]]=None, upload_to_db: bool=False, excel_arguments: dict=None, unique_identifier: str=None) -> None:
    """Update Excel summaries for the specified models.

    Args:
        username: The username of the user updating the summaries.
        model_ids: A list of model IDs for which to update summaries.
        upload_to_db: Whether to upload the updated summaries to the database.
        excel_arguments: A dictionary of arguments for creating the Excel files.
        unique_identifier: A unique identifier for the Excel files.
    """
    
    if model_ids is None:
        # TODO: Implement logic to fetch all relevant model IDs
        pass
    
    repository = get_project_repository()
    session = repository if repository is not None else DataQuerier.getSession(DataQuerier.getEngine())

    for model_id in model_ids:
        logging.info(f"RUNNING EXCEL SUMMARY UPDATE FOR MODEL {model_id}")
        file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", f"{model_id}_summary{unique_identifier}.xlsx")
        mdo = ModelDataObjects(model_id=model_id, repository=repository)
        mte = ModelToExcel(mdo, file_path)
        if excel_arguments is None:
            excel_arguments = {}
        mte.create_excel(**excel_arguments)

        with open(file_path, "rb") as file:
            file_bytes = file.read()
            logging.debug(f"Model #: {model_id}, Length of Summary: {len(file_bytes)}")
        
        if len(file_bytes) == 0:
            logging.warning(f"Model {model_id} summary has 0 bytes")
            continue
        
        if upload_to_db:
            if is_mongo_repository(repository):
                from db.mongo_model_data import store_model_file
                store_model_file(repository, model_id, 2, file_bytes, filename=Path(file_path).name,
                                 mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            else:
                upload_or_update_model_file_in_db(file_bytes, username, model_id, 2, DataQuerier.ensure_static_session(session))

        logging.info(f"FINISHED RUNNING EXCEL SUMMARY UPDATE FOR MODEL {model_id}")


def custom_encoder(obj: Any) -> dict:
    """Custom JSON encoder for model objects and dataframes.
    
    Args:
        obj: Object to encode (PMMLPipeline or DataFrame).
    
    Returns:
        dict: Dictionary representation of the object, or original object if not handled.
    """
    if isinstance(obj, PMMLPipeline):
        return obj.__dict__
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')


def query_example() -> None:
    """Example: Generate Excel report for model queried from the database.
    
    Creates ModelDataObjects from model_id, which automatically queries all necessary
    data from the database, then generates the Excel workbook.
    """
    logging.info("Running query_example()")
    # model_id = 1753
    # model_id = 1847
    # model_id = 1886
    model_id = 1754
    
    try:
        file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", f"{model_id}_summary.xlsx")
        print(file_path)

        mdo = ModelDataObjects(model_id=model_id)
        mte = ModelToExcel(mdo, file_path)
        mte.create_excel()
    except Exception as e:
        logging.error(f"Error occurred while processing model_id {model_id}: {e}")


def local_example() -> None:
    """Example: Generate Excel report for a locally constructed model.
    
    Loads pre-computed model and data objects from a pickle file (local_model_data.pkl),
    then generates the Excel workbook using local data instead of querying database.
    """
    logging.info("Running local_example()")
    try:
        with open("local_model_data.pkl", "rb") as f:
            stuff = pickle.load(f)
        model = stuff.get("model")
        df_pv = stuff.get("df_pv")
        df_gmd = stuff.get("df_gmd")
        df_gmd_external = stuff.get("df_gmd_external")

        file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", "test", "test_summary_refactor_local.xlsx")
        
        mdo = ModelDataObjects(model=model, df_pv=df_pv, df_gmd=df_gmd, df_gmd_external=df_gmd_external)
        mte = ModelToExcel(mdo, file_path)
        mte.create_excel()
    except Exception as e:
        logging.error(f"Error in local_example: {e}")


def test_model_details_pv() -> None:
    """Testing/debugging: Query model and property values from database.
    
    Demonstrates direct use of DataQuerier to retrieve model object and property values,
    then saves them to JSON and pickle files for inspection and testing.
    """
    logging.info("Running test_model_details_pv()")
    engine = DataQuerier.getEngine()
    session = DataQuerier.getSession(engine)
    model_id = 1746
    test = DataQuerier(engine=engine, session=DataQuerier.ensure_static_session(session), model_id=model_id)
    model = test.model
    print(f"Model:\n\t{model.__dict__}")

    with open("test_model_details.json", "w") as f:
        json.dump(model.__dict__, f, indent=4, default=custom_encoder)
    with open("test_model.pkl", "wb") as f:
        f.write(pickle.dumps(model))

    with open("test_experimental_parameters.pkl", "wb") as f:
        f.write(pickle.dumps(test.experimental_parameters))
    
    df_pv = test.query_df_pv()
    with open("test_df_pv.pkl", "wb") as f:
        pickle.dump(df_pv, f)


def test_model_details_gmd() -> None:
    """Testing/debugging: Query descriptor values from database.
    
    Demonstrates retrieval of molecular descriptor values (GMD dataframes) for both
    training and external datasets, then saves them to pickle files for inspection.
    """
    logging.info("Running test_model_details_gmd()")
    engine = DataQuerier.getEngine()
    session = DataQuerier.getSession(engine)
    dataset_name = "KOC v1 modeling"
    df_gmd = getMappedDatapoints(DataQuerier.ensure_static_session(session), dataset_name)

    with open("test_df_gmd.pkl", "wb") as f:
        pickle.dump(df_gmd, f)
    
    dataset_name_external = "KOC v1 external"
    df_gmd_external = getMappedDatapoints(DataQuerier.ensure_static_session(session), dataset_name_external)

    with open("test_df_gmd_external.pkl", "wb") as f:
        pickle.dump(df_gmd_external, f)


def test_query_old_models() -> None:
    """Testing/debugging: Generate Excel report for multiple older models queried from the database.
    
    Creates ModelDataObjects from model_id's provided, which automatically queries all necessary
    data from the database, then generates the Excel workbook for each model.
    """
    logging.info("Running test_query_old_models()")
    model_ids = list(range(1065, 1071))
    # model_ids = [1069]
    for model_id in model_ids:
        try:
            file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", f"{model_id}_summary.xlsx")
            mdo = ModelDataObjects(model_id=model_id)
            mte = ModelToExcel(mdo, file_path)
            mte.create_excel()
        except Exception as e:
            logging.error(f"Error occurred while processing model_id {model_id}: {e}")


def test_query_binary_models() -> None:
    """Testing/debugging: Generate Excel report for binary models queried from the database.
    
    Creates ModelDataObjects from model_id's provided, which automatically queries all necessary
    data from the database, then generates the Excel workbook for each binary model.
    """
    logging.info("Running test_query_binary_models()")
    model_ids = [1567, 1568, 1569, 1570, 1571, 1577, 1578]
    for model_id in model_ids:
        try:
            file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", f"{model_id}_summary.xlsx")
            mdo = ModelDataObjects(model_id=model_id)

            model = mdo.model
            with open("test_binary_model.pkl", "wb") as f:
                f.write(pickle.dumps(model))

            mte = ModelToExcel(mdo, file_path)
            mte.create_excel()
        except Exception as e:
            logging.error(f"Error occurred while processing model_id {model_id}: {e}")


def test_query_fish_models() -> None:
    """Testing/debugging: Generate Excel report for fishtox models queried from the database.
    
    Creates ModelDataObjects from model_id's provided, which automatically queries all necessary
    data from the database, then generates the Excel workbook for each fishtox model.
    """
    logging.info("Running test_query_fish_models()")
    model_ids = list(range(1740, 1745))
    for model_id in model_ids:
        try:
            file_path = os.path.join(PROJECT_ROOT, "data", "excel_summaries", f"{model_id}_summary.xlsx")
            mdo = ModelDataObjects(model_id=model_id)
            mte = ModelToExcel(mdo, file_path)
            mte.create_excel()
        except Exception as e:
            logging.error(f"Error occurred while processing model_id {model_id}: {e}")


def update_models_in_db():
    upload_to_db = True
    username = "weston.murdock"
    
    model_ids = [
        # Physchem Models
        1065,  # HLC-XGB Martin 2024
        1066,  # WS-XGB Martin 2024
        1067,  # VP-XGB Martin 2024
        1068,  # BP-XGB Martin 2024
        1069,  # LogP-XGB Martin 2024
        1070,  # MP-XGB Martin 2024
        # Koc Models
        1763,  # Koc Tox-GCM Martin 2026
        1754,  # Koc Tox-RF Martin 2026
        1756,  # Koc Tox-XGB Martin 2026
        1757,  # Koc Tox-REG Martin 2026
        1758,  # Koc Tox-KNN Martin 2026
        # Acute Fish Toxicity
        1887,  # Koc Tox-GCM Martin 2026
        1892,  # Koc Tox-RF Martin 2026
        1895,  # Koc Tox-XGB Martin 2026
        1896,  # Koc Tox-REG Martin 2026
        1897,  # Koc Tox-KNN Martin 2026
        # RBIODEG 301F RIFM
        1877,  # RBIODEG RIFM-GCM Martin 2026
        1832,  # RBIODEG RIFM-RF_No_FS Martin 2026
        1834,  # RBIODEG RIFM-RF Martin 2026
        1833,  # RBIODEG RIFM-XGB_No_FS Martin 2026
        1837,  # RBIODEG RIFM-XGB Martin 2026
        1880,  # RBIODEG RIFM-REG Martin 2026
        1845,  # RBIODEG RIFM-KNN Martin 2026
        # RBIODEG 301 RIFM+ECHA
        1878,  # RBIODEG RIFM+ECHA-GCM Martin 2026
        1849,  # RBIODEG RIFM+ECHA-RF_No_FS Martin 2026
        1862,  # RBIODEG RIFM+ECHA-RF Martin 2026
        1852,  # RBIODEG RIFM+ECHA-XGB_No_FS Martin 2026
        1865,  # RBIODEG RIFM+ECHA-XGB Martin 2026
        1879,  # RBIODEG RIFM+ECHA-REG Martin 2026
        1869  # RBIODEG RIFM+ECHA-KNN Martin 2026
    ]
    update_excel_summaries(username, model_ids, upload_to_db)
    

def create_pfas_update_1754():
    upload_to_db = False
    username = "weston.murdock"
    model_ids = [1754]
    unique_identifier = "_pfas_update"

    pfas_chemical_list_tsv = os.path.join(PROJECT_ROOT, "resources", "pfas_chemical_list.txt")

    excel_arguments = {
        "subset_prediction_configs": [
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "training",
                "sheet_name": "PFAS Training CV Predictions",
            },
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "test",
                "sheet_name": "PFAS Test Set Predictions",
            },
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "external",
                "sheet_name": "PFAS External Predictions",
            }
        ]
    }

    update_excel_summaries(username, model_ids, upload_to_db, excel_arguments=excel_arguments, unique_identifier=unique_identifier)


def create_pfas_update():
        
    upload_to_db = False
    username = "weston.murdock"
    # model_ids = [
    #     2112,
    #     2113,
    #     2114,
    #     2115,
    #     2116,
    #     2117,
    #     2118
    # ]
    
    model_ids=[1754, 1961] # Koc models
    
    unique_identifier = "_pfas_update"

    pfas_chemical_list_tsv = os.path.join(PROJECT_ROOT, "resources", "pfas_chemical_list.txt")

    excel_arguments = {
        "subset_prediction_configs": [
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "training",
                "sheet_name": "PFAS Training CV Predictions",
            },
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "test",
                "sheet_name": "PFAS Test Set Predictions",
            },
            {
                "chemical_list_tsv": pfas_chemical_list_tsv,
                "source_set": "external",
                "sheet_name": "PFAS External Predictions",
            }
        ]
    }

    update_excel_summaries(username, model_ids, upload_to_db, excel_arguments=excel_arguments, unique_identifier=unique_identifier)


def main():
    # update_excel_summaries(username="weston.murdock", model_ids=[1065, 1066, 1067, 1068, 1069, 1070], upload_to_db=False)
    # query_example()
    
    # update_excel_summaries(username='tmarti02', [1754], upload_to_db=False)
    # update_models_in_db()
    # create_pfas_update_1754()
    create_pfas_update()
    
    # local_example()
    # test_model_details_pv()
    # test_model_details_gmd()
    # test_query_old_models()
    # test_query_binary_models()
    # test_query_fish_models()


if __name__ == "__main__":
    main()
