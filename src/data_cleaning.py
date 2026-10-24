import pandas as pd

def load_and_clean_data(file_path):
    """Loads dataset and performs basic cleaning."""
    df = pd.read_csv(file_path)
    
    # Drop unnecessary index column if it exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    # Standardize column values by stripping extra whitespace
    string_cols = ['Title', 'Desc', 'Type', 'BodyPart', 'Equipment', 'Level']
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()
        
    return df
    
def create_combined_features(df):
    """Combines key categorical attributes and description into a single text feature representation."""
    # Convert text to lowercase and concatenate features
    combined_tags = (
        df['Type'].str.lower() + " " +
        df['BodyPart'].str.lower() + " " +
        df['Equipment'].str.lower() + " " +
        df['Level'].str.lower() + " " +
        df['Desc'].str.lower()
    )
    
    df['combined_features'] = combined_tags
    return df

if __name__ == "__main__":
    df = load_and_clean_data("data/workout_dataset.csv")
    df = create_combined_features(df)
    
    print("=== Preprocessed Data Sample ===")
    print(df[['Title', 'combined_features']].head(2))
    print(f"\nSuccessfully cleaned and transformed {len(df)} workout entries.")