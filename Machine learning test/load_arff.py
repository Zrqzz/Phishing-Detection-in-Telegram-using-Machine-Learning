# Import necessary libraries
import pandas as pd
from scipy.io import arff
from pathlib import Path

# Path to your ARFF file (adjust this path if needed)
file_path = 'Phishing_Legitimate_full.arff'  # Pastikan fail ada di path yang betul

# Alternative: Check in dataset directory
dataset_path = Path('dataset') / 'Phishing_Legitimate_full.arff'
if not Path(file_path).exists() and dataset_path.exists():
    file_path = str(dataset_path)

try:
    # Load the ARFF file
    print(f"Loading ARFF file from: {file_path}")
    data, meta = arff.loadarff(file_path)
    
    # Convert to pandas DataFrame for easy manipulation
    df = pd.DataFrame(data)
    
    # Decode byte strings to regular strings if needed
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = df[col].str.decode('utf-8')
            except (AttributeError, TypeError):
                pass  # Already decoded or not a string column
    
    # Print the first few rows of the dataframe
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Print dataset info
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:")
    print(df.dtypes)
    
    # Print summary statistics
    print("\nSummary statistics:")
    print(df.describe())
    
    # Optionally save as CSV for use with existing system
    csv_path = Path('dataset') / 'Phishing_Legitimate_full.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Dataset also saved as CSV: {csv_path}")
    
except FileNotFoundError:
    print(f"❌ Error: File '{file_path}' not found.")
    print("Please ensure the ARFF file exists in the current directory or dataset/ folder.")
except Exception as e:
    print(f"❌ Error loading ARFF file: {e}")
    import traceback
    traceback.print_exc()

