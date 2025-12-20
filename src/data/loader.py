"""Loader for price list data from Google Sheets."""

import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd


def load_price_list_from_csv(file_path: str) -> pd.DataFrame:
    """
    Load price list from CSV file.
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        DataFrame with price list data
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Price list file not found: {file_path}")
    
    return pd.read_csv(file_path, encoding='utf-8')


def load_price_list_from_json(file_path: str) -> List[Dict[str, Any]]:
    """
    Load price list from JSON file.
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        List of dictionaries with price list data
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Price list file not found: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def export_google_sheets_to_csv(
    sheet_url: str,
    output_path: str,
    gid: str = None
) -> None:
    """
    Export Google Sheets to CSV.
    
    Note: This function provides instructions for manual export.
    For automated export, you need to use Google Sheets API with authentication.
    
    Args:
        sheet_url: URL of Google Sheets document
        output_path: Path where to save CSV file
        gid: Optional sheet ID (gid parameter from URL)
    """
    print(f"To export Google Sheets to CSV:")
    print(f"1. Open the sheet: {sheet_url}")
    if gid:
        print(f"2. Make sure you're on the correct sheet (gid={gid})")
    print(f"3. Go to File -> Download -> Comma-separated values (.csv)")
    print(f"4. Save the file as: {output_path}")
    print(f"\nAlternatively, use the Google Sheets API with authentication.")


def get_price_list_path() -> Path:
    """
    Get the default path to price list data file.
    
    Returns:
        Path object pointing to price list CSV
    """
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data"
    csv_path = data_dir / "price_list.csv"
    
    # Try JSON as fallback
    if not csv_path.exists():
        json_path = data_dir / "price_list.json"
        if json_path.exists():
            return json_path
    
    return csv_path



