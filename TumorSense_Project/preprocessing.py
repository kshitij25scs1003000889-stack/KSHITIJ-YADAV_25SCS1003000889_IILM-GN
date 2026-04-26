import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# Load Dataset
df = pd.read_csv("TumorSense.csv")

# Data Check
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())

# Drop ID column
df.drop("Patient_ID", axis=1, inplace=True)

# Encode categorical data
le = LabelEncoder()
categorical_cols = [
    'Gender', 'City', 'Family_History',
    'Smoking_Habit', 'Alcohol_Consumption', 'Tumor_Type'
]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Normalize numerical data
numerical_cols = [
    'Age', 'BMI', 'Blood_Pressure',
    'Tumor_Size_mm', 'Tumor_Area',
    'MRI_Result_Score', 'CT_Result_Score'
]

scaler = MinMaxScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Train Test Split
X = df.drop('Tumor_Type', axis=1)
y = df['Tumor_Type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Set:", X_train.shape)
print("Testing Set :", X_test.shape)