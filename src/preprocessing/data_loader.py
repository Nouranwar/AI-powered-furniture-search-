import pandas as pd
from pathlib import Path
import torch

# -----------------------------------------------
# 1. Device Setup (CPU vs GPU)
# -----------------------------------------------
# We check if a GPU is available to make sure the models run fast
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if device == "cpu":
    print("WARNING: You are running on CPU. Image embeddings will be very slow.")

# -----------------------------------------------
# 2. Paths to our Data
# -----------------------------------------------
# Define where the CSV files and images live
DATA_DIR = Path("data/raw/furniture data") 
if not DATA_DIR.exists():
    DATA_DIR = Path("../data/raw/furniture data")

IMAGES_DIR = DATA_DIR / "database_images"
CSV1 = DATA_DIR / "manzzeli_clean.csv"
CSV2 = DATA_DIR / "ro2yahome_clean_with_no_nans.csv"

# -----------------------------------------------
# 3. Load & Preprocess Data
# -----------------------------------------------
SAMPLE_SIZE = 50

# Load CSV files into Pandas DataFrames and take a small random sample
df1 = pd.read_csv(CSV1).sample(n=SAMPLE_SIZE, random_state=42)
df2 = pd.read_csv(CSV2).sample(n=SAMPLE_SIZE, random_state=42)

# Keep track of where the data came from
df1["source"] = "manzzeli"
df2["source"] = "ro2yahome"

# Combine them into one big table
df = pd.concat([df1, df2], ignore_index=True)

# Clean up column names (lowercase and remove extra spaces)
df.columns = df.columns.str.strip().str.lower()

# Fill missing values
# For numbers, fill with 0. For text, fill with "unknown"
for col in df.columns:
    if df[col].dtype in ["float64", "int64"]:
        df[col] = df[col].fillna(0)
    else:
        df[col] = df[col].fillna("unknown")

# -----------------------------------------------
# 4. Verify Image Paths
# -----------------------------------------------
# Create a new column with the full path to the image file
valid_image_paths = []

for image_name in df["product_image"]:
    full_path = IMAGES_DIR / str(image_name)
    
    # Check if the file actually exists on our hard drive
    if full_path.exists():
        valid_image_paths.append(str(full_path))
    else:
        valid_image_paths.append(None) # None means missing

df["image_path"] = valid_image_paths

# Create a final dataframe that ONLY has rows where the image exists
df_with_images = df[df["image_path"].notna()].reset_index(drop=True)
print(f"Total valid images loaded: {len(df_with_images)}")
