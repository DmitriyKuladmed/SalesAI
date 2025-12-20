"""Script to export price list from Google Sheets."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import export_google_sheets_to_csv


def main():
    """Export price list from Google Sheets."""
    sheet_url = "https://docs.google.com/spreadsheets/d/1YVoGrN5P1I7IM_gK5shtfenS70GG6-zj8HqiGHq5-Zc/edit?gid=2146139797"
    gid = "2146139797"
    output_path = Path(__file__).parent.parent / "data" / "price_list.csv"
    
    print("=" * 60)
    print("Google Sheets Price List Export")
    print("=" * 60)
    print()
    
    export_google_sheets_to_csv(sheet_url, str(output_path), gid)
    
    print()
    print("After exporting, you can load the data using:")
    print("  from src.data.loader import load_price_list_from_csv")
    print(f"  df = load_price_list_from_csv('{output_path}')")


if __name__ == "__main__":
    main()



