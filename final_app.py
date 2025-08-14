from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import os
import tempfile
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import requests
from time import sleep
import joblib
from typing import Optional
import numpy as np
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

app = FastAPI()

model_path = "base_rate_predictor.pkl"
encoder_path = "feature_encoder.pkl"
skills_path = "valid_first_skills.pkl"

rf_model = None
rf_recent_model = None
encoder = None
valid_first_skills = []

if os.path.exists(model_path) and os.path.exists(encoder_path) and os.path.exists(skills_path):
    rf_model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    valid_first_skills = joblib.load(skills_path)
    print("✅ Model, encoder, and skills loaded successfully")
else:
    print("⚠️ Model not found. Upload & train first.")

class AnalyseRequest(BaseModel):
    state: str
    skill: str
    experience: float

@app.get("/upload_page.html")
def serve_upload_page():
    filepath = os.path.join(os.getcwd(), "static", "upload_page.html")
    return FileResponse(filepath)

@app.get("/analyse.html")
def serve_analyse_page():
    filepath = os.path.join(os.getcwd(), "static", "analyse.html")
    return FileResponse(filepath)

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLIENTID = 94
USERNAME = "tanush.zutshi@celsiortech.com"
PASSWORD = "North@123"
AUTH_URL = "https://api.jobdiva.com/apiv2/v2/authenticate"
PROFILE_SEARCH_URL = "https://api.jobdiva.com/apiv2/jobdiva/quickCandidateProfileSearch"
EXPERIENCE_DETAIL_URL = "https://api.jobdiva.com/apiv2/bi/CandidateExperienceDetail"
BATCH_SIZE = 250
MAX_THREADS = 15

# LATEST_MERGED_FILE = None
# rf_model = None
# encoder = None
# feature_names = None

def authenticate():
    for attempt in range(3):
        try:
            payload = {"clientid": CLIENTID, "username": USERNAME, "password": PASSWORD}
            response = requests.get(AUTH_URL, params=payload, timeout=10)
            response.raise_for_status()
            return response.json()["token"]
        except:
            sleep(1)
    raise HTTPException(status_code=500, detail="Authentication failed.")

def detect_file_type(df: pd.DataFrame):
    """Return 'magic' or 'dayforce' based on expected columns"""
    cols = [c.lower() for c in df.columns]
    if "dayforce employee number" in cols:
        return "magic"
    elif "employee identifier" in cols:
        return "dayforce"
    return None

def fetch_candidate_id(email, headers):
    try:
        resp = requests.get(PROFILE_SEARCH_URL, headers=headers, params={"value": email}, timeout=10)
        if resp.status_code == 200 and resp.json():
            return email, resp.json()[0].get("id")
    except:
        pass
    return email, None

def fetch_experience_years(emp_id, headers):
    try:
        resp = requests.get(EXPERIENCE_DETAIL_URL, headers=headers, params={"employeeId": int(emp_id)}, timeout=10)
        if resp.status_code != 200:
            return emp_id, None
        experience = resp.json().get("data", [])
        start_dates, end_dates = [], []
        for record in experience:
            date_range = record.get("DATE", "").strip()
            if " - " in date_range:
                try:
                    start_str, end_str = date_range.split(" - ")
                    start_date = datetime.strptime(start_str.strip(), '%m/%Y')
                    end_date = datetime.strptime(end_str.strip(), '%m/%Y')
                    start_dates.append(start_date)
                    end_dates.append(end_date)
                except:
                    continue
        if start_dates and end_dates:
            total_days = (max(end_dates) - min(start_dates)).days
            return emp_id, int(total_days / 365)
    except:
        pass
    return emp_id, None

def categorize_experience(years: float):
    if years <= 5:
        return 'Junior'
    elif 6 <= years <= 9:
        return 'Intermediate'
    else:
        return 'Senior'

@app.post("/upload")
async def upload_files(magicBoxUpload: UploadFile = File(...), dayforceUpload: UploadFile = File(...)):
    global rf_model, encoder, valid_first_skills

    # Save temp files
    with tempfile.TemporaryDirectory() as tmpdir:
        magic_path = os.path.join(tmpdir, magicBoxUpload.filename)
        dayforce_path = os.path.join(tmpdir, dayforceUpload.filename)

        with open(magic_path, "wb") as f:
            f.write(await magicBoxUpload.read())
        with open(dayforce_path, "wb") as f:
            f.write(await dayforceUpload.read())

        # Load DataFrames
        magic_df = pd.read_excel(magic_path)
        dayforce_df = pd.read_excel(dayforce_path, skiprows=1)

        # Validate files
        type1, type2 = detect_file_type(magic_df), detect_file_type(dayforce_df)
        if type1 == type2:
            return JSONResponse(status_code=400, content={"error": "Could not distinguish Magic Box vs Dayforce."})

        # Assign correctly
        if type1 == "dayforce":
            magic_df, dayforce_df = dayforce_df, magic_df

        magic_df.columns = magic_df.columns.str.strip()
        dayforce_df.columns = dayforce_df.columns.str.strip()

        merged = pd.merge(
            dayforce_df,
            magic_df,
            left_on='Employee Identifier',
            right_on='Dayforce Employee Number',
            how='inner'
        )

        # Authenticate & Fetch experience
        access_token = authenticate()
        headers = {"Authorization": f"Bearer {access_token}"}

        final_df = pd.DataFrame()
        emails = merged["Email"].fillna("").unique().tolist()
        total_batches = (len(emails) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num in range(total_batches):
            start, end = batch_num * BATCH_SIZE, (batch_num + 1) * BATCH_SIZE
            email_batch = emails[start:end]

            # Email to JobDiva ID mapping
            with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
                email_id_results = list(executor.map(lambda e: fetch_candidate_id(e, headers), email_batch))
            email_to_id = dict(email_id_results)

            batch_df = merged[merged["Email"].isin(email_batch)].copy()
            batch_df["employeeId"] = batch_df["Email"].map(email_to_id)

            # Experience fetching
            emp_ids = batch_df["employeeId"].dropna().unique().tolist()
            with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
                exp_results = list(executor.map(lambda eid: fetch_experience_years(eid, headers), emp_ids))
            id_to_exp = dict(exp_results)

            batch_df["Years of Experience"] = batch_df["employeeId"].map(id_to_exp)

            batch_df = batch_df.rename(columns={
                "First Name_x": "First Name",
                "Last Name_x": "Last Name"
            })

            final_columns = [
                'First Name', 'Last Name', 'Email', 'Employee Identifier', 'MB ID', 'Job Ref Num',
                'Job Title', 'Skills', 'Employment Status Name', 'Hire Date', 'Termination Date', 'Customer',
                'Work Location Override State Code', 'Base Rate', 'employeeId', 'Years of Experience'
            ]

            final_df = pd.concat([final_df, batch_df[final_columns]], ignore_index=True)

        # Save final file for download
        filename = f"Final_Merged_Report_With_Experience_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        output_path = os.path.join(os.getcwd(), filename)
        final_df.to_excel(output_path, index=False)

        # --- Train model and update globals ---
        rf_model, rf_recent_model, encoder, valid_first_skills = train_model(output_path)

        print("✅ Model trained and saved after upload. Skills:", valid_first_skills[:10])
        return FileResponse(output_path, filename=filename,
                            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

def train_model(file_path: str):
    global rf_model, rf_recent_model, encoder, valid_first_skills

    df = pd.read_excel(file_path)
    df[['First Skill', 'Second Skill', 'Third Skill']] = df['Skills'].str.split(',', expand=True).iloc[:, :3]
    df['First Skill'] = df['First Skill'].str.strip().str.lower()
    df['Hire Date'] = pd.to_datetime(df['Hire Date'], errors='coerce')
    df['Hire Year'] = df['Hire Date'].dt.year

    # Keep necessary columns and drop NA
    df = df[['Work Location Override State Code', 'First Skill', 'Years of Experience', 'Base Rate', 'Hire Year']]
    df = df.dropna()

    # --- Encode categorical features ---
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded_features = encoder.fit_transform(df[['Work Location Override State Code', 'First Skill']])
    encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out())

    X = pd.concat([
        encoded_df.reset_index(drop=True),
        df[['Years of Experience', 'Hire Year']].reset_index(drop=True)
    ], axis=1)
    y = df['Base Rate'].reset_index(drop=True)

    # --- 1) Train on full historical data ---
    rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X, y)

    # --- 2) Train on last 1-year data ---
    recent_year = datetime.today().year - 1
    recent_df = df[df['Hire Year'] >= recent_year]
    if len(recent_df) >= 10:  # make sure there is enough data
        encoded_recent = encoder.transform(recent_df[['Work Location Override State Code', 'First Skill']])
        X_recent = pd.concat([
            pd.DataFrame(encoded_recent, columns=encoder.get_feature_names_out()).reset_index(drop=True),
            recent_df[['Years of Experience', 'Hire Year']].reset_index(drop=True)
        ], axis=1)
        y_recent = recent_df['Base Rate'].reset_index(drop=True)

        rf_recent_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf_recent_model.fit(X_recent, y_recent)
    else:
        rf_recent_model = rf_model  # fallback to historical model

    # --- Save files ---
    joblib.dump(rf_model, "rf_model.pkl")
    joblib.dump(rf_recent_model, "rf_recent_model.pkl")
    joblib.dump(encoder, "encoder.pkl")

    valid_first_skills = df['First Skill'].dropna().unique().tolist()
    joblib.dump(valid_first_skills, "valid_first_skills.pkl")

    print(f"✅ Models trained. Recent model trained on {len(recent_df)} rows.")
    return rf_model, rf_recent_model, encoder, valid_first_skills

STATE_TO_CODE = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
    "District of Columbia": "DC"
}

@app.post("/analyse")
async def analyse(req: AnalyseRequest):
    if rf_model is None or encoder is None:
        raise HTTPException(status_code=500, detail="Model not trained yet. Upload files first.")

    state_code = STATE_TO_CODE.get(req.state.strip(), req.state.strip()[:2].upper())
    first_skill = req.skill.strip().lower()

    if first_skill not in valid_first_skills:
        raise HTTPException(status_code=400, detail=f"Invalid skill '{req.skill}'.")

    input_df = pd.DataFrame([[state_code, first_skill]],
                            columns=['Work Location Override State Code', 'First Skill'])
    encoded_input = encoder.transform(input_df)
    input_features = np.append(encoded_input[0], [req.experience, datetime.today().year]).reshape(1, -1)

    # Prefer recent model if available
    model_to_use = rf_recent_model if rf_recent_model is not None else rf_model
    predicted_rate = model_to_use.predict(input_features)[0]

    return {
        "base_rate": float(predicted_rate),
        "experience_level": categorize_experience(req.experience)
    }



