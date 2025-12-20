"""Parser for unstructured price list data."""

import re
from typing import List, Dict, Any, Optional
import pandas as pd


def parse_price_list(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse unstructured price list DataFrame into structured format.
    
    Args:
        df: Raw DataFrame from Google Sheets
        
    Returns:
        Structured DataFrame with columns: service_name, category, price, description
    """
    parsed_data = []
    
    # Try to identify columns automatically
    df_columns = [col.lower().strip() for col in df.columns]
    
    # Common column name mappings
    service_col = None
    price_col = None
    category_col = None
    description_col = None
    
    # Find service name column
    for i, col in enumerate(df_columns):
        if any(keyword in col for keyword in ['услуга', 'название', 'service', 'name', 'наименование']):
            service_col = df.columns[i]
            break
    
    # Find price column
    for i, col in enumerate(df_columns):
        if any(keyword in col for keyword in ['цена', 'стоимость', 'price', 'cost', 'руб']):
            price_col = df.columns[i]
            break
    
    # Find category column
    for i, col in enumerate(df_columns):
        if any(keyword in col for keyword in ['категория', 'category', 'тип', 'вид']):
            category_col = df.columns[i]
            break
    
    # Find description column
    for i, col in enumerate(df_columns):
        if any(keyword in col for keyword in ['описание', 'description', 'примечание']):
            description_col = df.columns[i]
            break
    
    # If columns not found, use first few columns as fallback
    if not service_col and len(df.columns) > 0:
        service_col = df.columns[0]
    if not price_col and len(df.columns) > 1:
        price_col = df.columns[1]
    if not category_col and len(df.columns) > 2:
        category_col = df.columns[2]
    
    # Parse each row
    for idx, row in df.iterrows():
        service_name = str(row[service_col]).strip() if service_col else ""
        price_str = str(row[price_col]).strip() if price_col else ""
        category = str(row[category_col]).strip() if category_col else ""
        description = str(row[description_col]).strip() if description_col else ""
        
        # Skip empty rows
        if not service_name or service_name.lower() in ['nan', 'none', '']:
            continue
        
        # Extract price number
        price = extract_price(price_str)
        
        # Build full text for search
        full_text = f"{service_name} {category} {description}".strip()
        
        parsed_data.append({
            'service_name': service_name,
            'category': category if category else 'Без категории',
            'price': price,
            'price_str': price_str,
            'description': description,
            'full_text': full_text
        })
    
    result_df = pd.DataFrame(parsed_data)
    
    # Remove duplicates
    result_df = result_df.drop_duplicates(subset=['service_name', 'price'], keep='first')
    
    return result_df


def extract_price(price_str: str) -> Optional[float]:
    """
    Extract numeric price from string.
    
    Args:
        price_str: String containing price
        
    Returns:
        Extracted price as float, or None if not found
    """
    if not price_str or str(price_str).lower() in ['nan', 'none', '']:
        return None
    
    # Remove common currency symbols and spaces
    price_str = str(price_str).replace('₽', '').replace('руб', '').replace('руб.', '')
    price_str = price_str.replace(',', '.').replace(' ', '')
    
    # Extract numbers
    numbers = re.findall(r'\d+\.?\d*', price_str)
    if numbers:
        try:
            return float(numbers[0])
        except ValueError:
            return None
    
    return None


def validate_price_list(df: pd.DataFrame) -> tuple[bool, List[str]]:
    """
    Validate parsed price list data.
    
    Args:
        df: Parsed DataFrame
        
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    if df.empty:
        errors.append("Price list is empty")
        return False, errors
    
    required_columns = ['service_name', 'price']
    for col in required_columns:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    
    # Check for services without names
    if 'service_name' in df.columns:
        empty_names = df[df['service_name'].isna() | (df['service_name'] == '')]
        if not empty_names.empty:
            errors.append(f"Found {len(empty_names)} rows with empty service names")
    
    # Check for services without prices (warn, not error)
    if 'price' in df.columns:
        no_price = df[df['price'].isna()]
        if not no_price.empty:
            errors.append(f"Warning: Found {len(no_price)} services without prices")
    
    return len([e for e in errors if not e.startswith('Warning')]) == 0, errors



