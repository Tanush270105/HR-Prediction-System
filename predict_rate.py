import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime, timedelta
import joblib

# --- STEP 1: Load the dataset ---
file_path = "/Users/tanushzutshi/Downloads/development/Final_Merged_Report_With_Experience.xlsx"  # ← update to your actual file path
df = pd.read_excel(file_path)

# --- STEP 2: Preprocess Skills ---
df[['First Skill', 'Second Skill', 'Third Skill']] = df['Skills'].str.split(',', expand=True).iloc[:, :3]
df['First Skill'] = df['First Skill'].str.strip().str.lower()
df['Second Skill'] = df['Second Skill'].str.strip().str.lower()
df['Third Skill'] = df['Third Skill'].str.strip().str.lower()

# --- STEP 3: Categorize Experience ---
def categorize_experience(years):
    if pd.isnull(years):
        return 'Unknown'
    if years <= 5:
        return 'Junior'
    elif 6 <= years <= 9:
        return 'Intermediate'
    else:
        return 'Senior'

df['Experience Level'] = df['Years of Experience'].apply(categorize_experience)

# --- STEP 4: Handle Hire Date ---
df['Hire Date'] = pd.to_datetime(df['Hire Date'], errors='coerce')
df['Hire Year'] = df['Hire Date'].dt.year

# Only use necessary columns — drop datetime column to avoid dtype issues
df = df[['Work Location Override State Code', 'First Skill', 'Years of Experience', 'Base Rate', 'Hire Year']]
df = df.dropna()

# --- STEP 5: Encode categorical variables ---
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_features = encoder.fit_transform(df[['Work Location Override State Code', 'First Skill']])
encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out())

# --- STEP 6: Create final feature set ---
X = pd.concat([
    encoded_df.reset_index(drop=True),
    df[['Years of Experience', 'Hire Year']].reset_index(drop=True)
], axis=1)
y = df['Base Rate'].reset_index(drop=True)

# --- STEP 7: Train with randomized splits ---
best_model = None
lowest_mse = float('inf')

for i in range(5):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=np.random.uniform(0.2, 0.3), random_state=i)
    model = RandomForestRegressor(n_estimators=100, random_state=i, n_jobs = -1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    if mse < lowest_mse:
        best_model = model
        lowest_mse = mse
        best_metrics = {
            'RMSE': np.sqrt(mse),
            'MAE': mean_absolute_error(y_test, y_pred),
            'R2': r2_score(y_test, y_pred),
            'Best Random State': i
        }
        # Store feature importances for internal use
        feature_names = list(encoded_df.columns) + ['Years of Experience', 'Hire Year']
        feature_importances = best_model.feature_importances_
        feature_importance_dict = dict(zip(feature_names, feature_importances))

# --- STEP 8: Save best model and encoder ---
joblib.dump(best_model, "base_rate_predictor.pkl")
joblib.dump(encoder, "feature_encoder.pkl")

# --- STEP 9: Display model evaluation ---
print("\n✅ Best Model Evaluation:")
for k, v in best_metrics.items():
    print(f"{k}: {round(v, 4)}")

# --- STEP 10: Predict with user input ---
def predict_base_rate():
    location = input("Enter Work Location Override State Code (e.g. NY): ").strip().upper()
    skill = input("Enter Primary Skill (e.g. python): ").strip().lower()
    experience = float(input("Enter Years of Experience: ").strip())

    # Approximate hire date as within the last 6 months
    assumed_hire_year = (datetime.today() - timedelta(days=180)).year

    category = categorize_experience(experience)
    print(f"Experience Level: {category}")

    # Encode input
    input_df = pd.DataFrame([[location, skill]], columns=['Work Location Override State Code', 'First Skill'])
    encoded_input = encoder.transform(input_df)
    input_features = np.append(encoded_input[0], [experience, assumed_hire_year]).reshape(1, -1)

    # Predict
    predicted_rate = best_model.predict(input_features)[0]
    print(f"\n✅ Predicted Base Rate: ${round(predicted_rate, 2)}")

# Run prediction
predict_base_rate()
