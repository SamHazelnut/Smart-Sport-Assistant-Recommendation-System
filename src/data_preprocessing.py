import pandas as pd

def inspect_dataset(file_path):
    # Load dataset
    df = pd.read_csv(file_path)
    
    print("=== Dataset Summary ===")
    print(f"Total rows: {df.shape[0]}")
    print(f"Total columns: {df.shape[1]}")
    print("\n=== Column Names & Data Types ===")
    print(df.dtypes)
    
    print("\n=== Missing Values ===")
    print(df.isnull().sum())
    
    print("\n=== First 3 Rows ===")
    print(df.head(3))

if __name__ == "__main__":
    inspect_dataset("data/workout_dataset.csv")