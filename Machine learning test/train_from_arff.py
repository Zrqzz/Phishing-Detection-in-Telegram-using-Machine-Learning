# Import necessary libraries
import pandas as pd
from scipy.io import arff
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Path to your ARFF file
file_path = 'Phishing_Legitimate_full.arff'
dataset_path = Path('dataset') / 'Phishing_Legitimate_full.arff'

# Check which path exists
if not Path(file_path).exists() and dataset_path.exists():
    file_path = str(dataset_path)
elif Path(file_path).exists():
    file_path = file_path
else:
    raise FileNotFoundError(f"ARFF file not found. Please place 'Phishing_Legitimate_full.arff' in current directory or dataset/ folder.")

print(f"Loading ARFF file from: {file_path}")

# Load the ARFF file
data, meta = arff.loadarff(file_path)

# Convert to pandas DataFrame
df = pd.DataFrame(data)

# Decode byte strings to regular strings if needed
for col in df.columns:
    if df[col].dtype == 'object':
        try:
            df[col] = df[col].str.decode('utf-8')
        except (AttributeError, TypeError):
            pass  # Already decoded or not a string column

print(f"\nDataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Check if CLASS_LABEL exists
if 'CLASS_LABEL' not in df.columns:
    print("\n⚠️ Warning: 'CLASS_LABEL' column not found.")
    print(f"Available columns: {list(df.columns)}")
    print("\nPlease check the column name for the target label.")
    raise KeyError("'CLASS_LABEL' column not found in dataset")

# Mengasingkan features dan labels
X = df.drop('CLASS_LABEL', axis=1)  # Semua columns kecuali 'CLASS_LABEL'
y = df['CLASS_LABEL']  # Target labels

# Convert labels to numeric if they're strings
if y.dtype == 'object':
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y)
    print(f"\nLabel encoding applied. Classes: {le.classes_}")

print(f"\nFeatures shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Label distribution:\n{pd.Series(y).value_counts()}")

# Split data ke dalam train dan test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Train a RandomForestClassifier
print("\n" + "="*60)
print("Training Random Forest Classifier...")
print("="*60)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict menggunakan data test
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Detailed evaluation
print("\n" + "="*60)
print("Classification Report:")
print("="*60)
print(classification_report(y_test, y_pred))

print("\n" + "="*60)
print("Confusion Matrix:")
print("="*60)
print(confusion_matrix(y_test, y_pred))

# Save the model
model_path = Path('dataset') / 'rf_phishing_model_arff.pkl'
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)
print(f"\n✅ Model saved to: {model_path}")

# Also save to the main model location if you want to use it with the bot
main_model_path = Path('dataset') / 'rf_phishing_model.pkl'
joblib.dump(model, main_model_path)
print(f"✅ Model also saved to: {main_model_path} (for bot use)")

print("\n" + "="*60)
print("Training completed successfully!")
print("="*60)

