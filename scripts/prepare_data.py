import pandas as pd
import glob
import os
import numpy as np

def join_binance_data(source_path, output_filename):
    # 1. Find all CSV files in the directory
    # Note: Use recursive=True if your files are in subfolders
    all_files = glob.glob(os.path.join(source_path, "**/*.csv"), recursive=True)
    
    if not all_files:
        print(f"No CSV files found in: {source_path}")
        return

    print(f"Found {len(all_files)} files. Starting join...")

    # 2. Load all files into a single generator
    # We skip header=None because Binance historical CSVs don't have headers
    data_list = []
    for f in all_files:
        temp_df = pd.read_csv(f, header=None)
        data_list.append(temp_df)
    
    df = pd.concat(data_list, ignore_index=True)

    # 3. Assign Standard Binance Column Names
    df.columns = [
        "Open time", "Open", "High", "Low", "Close", "Volume",
        "Close time", "Quote asset volume", "Number of trades",
        "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore"
    ]

    # 4. FIX: Handle Millisecond (13-digit) vs Microsecond (16-digit) Glitch
    # Convert to numeric first to handle any scientific notation issues
    df['Open time'] = pd.to_numeric(df['Open time'], errors='coerce')
    
    # If timestamp > 1e14, it's in microseconds (common in 2024-2026 data); convert to ms
    df['Open time'] = np.where(df['Open time'] > 1e14, df['Open time'] / 1000, df['Open time'])
    
    # Convert to readable datetime
    df['Open time'] = pd.to_datetime(df['Open time'], unit='ms')

    # 5. CLEAN: Remove 'Ignore' column and sort chronologically
    # Sorting is MANDATORY for RL environments
    df = df.drop(columns=['Ignore'])
    df = df.sort_values('Open time').reset_index(drop=True)

    # 6. SAVE: Export to a single clean CSV
    df.to_csv(output_filename, index=False)
    
    print("-" * 30)
    print(f"Successfully joined data!")
    print(f"Total Rows: {len(df)}")
    print(f"Time Range: {df['Open time'].min()} to {df['Open time'].max()}")
    print(f"Saved to: {output_filename}")
    print("-" * 30)

if __name__ == "__main__":
    # Update this to your local data folder path
    SOURCE_DIR = r"C:\Users\bhard\OneDrive\Desktop\RL\data\spot"
    OUTPUT_FILE = "BTCUSDT_1h_RL_Ready.csv"
    
    join_binance_data(SOURCE_DIR, OUTPUT_FILE)
