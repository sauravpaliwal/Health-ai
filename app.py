import pandas as pd
import pickle
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import json
import requests 
from dotenv import load_dotenv # Import the library to load .env files

# --- NEW: Load environment variables from .env file ---
load_dotenv()

# --- 1. Initialize Flask App ---
app = Flask(__name__)
CORS(app) 

# --- 2. Load Pre-trained Model and Data ---
print("Loading model and data...")
try:
    with open('random_forest_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('symptom_columns.pkl', 'rb') as f:
        symptom_columns = pickle.load(f)

    info_df = pd.read_csv('consolidated_disease_data.csv')
    info_df['Disease'] = info_df['Disease'].str.lower().str.strip()
    info_df.fillna('Not available', inplace=True)
    info_df.set_index('Disease', inplace=True)
    
    print("Data and model loaded successfully.")

except FileNotFoundError as e:
    print(f"Fatal Error: Could not load a necessary file: {e.filename}.")
    model = None

# --- 3. Define Helper Functions ---

def clean_list_string(text: str):
    if isinstance(text, str) and text.startswith('[') and text.endswith(']'):
        return text.strip("[]").replace("'", "").replace('"', '').strip()
    return text

def get_hybrid_diagnosis(user_description: str):
    matched_symptoms = []
    text_lower = user_description.lower()
    for symptom in symptom_columns:
        if symptom.replace('_', ' ') in text_lower:
            matched_symptoms.append(symptom)
            
    if not matched_symptoms:
        return {'disease': 'Undetermined', 'message': 'Could not identify any known symptoms.'}

    input_vector = [0] * len(symptom_columns)
    for i, symptom in enumerate(symptom_columns):
        if symptom in matched_symptoms:
            input_vector[i] = 1
    
    input_df = pd.DataFrame([input_vector], columns=symptom_columns)
    predicted_disease = model.predict(input_df)[0]
    
    try:
        disease_info = info_df.loc[predicted_disease].to_dict()
        cleaned_info = {k: clean_list_string(v) for k, v in disease_info.items()}
        
        response = {
            'disease': predicted_disease.title(),
            'matched_symptoms': ', '.join([s.replace('_', ' ').title() for s in matched_symptoms]),
            'info': cleaned_info
        }
        return response
    except KeyError:
        return {'error': f'Could not find info for {predicted_disease}'}

def call_gemini_api(prompt):
    """Generic function to call the Gemini API."""
    # --- NEW: Load the API key securely from the environment ---
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        return None

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    headers = {'Content-Type': 'application/json'}
    
    try:
        api_response = requests.post(api_url, headers=headers, data=json.dumps(payload))
        api_response.raise_for_status()
        result = api_response.json()
        
        if (result.get('candidates') and result['candidates'][0].get('content') and 
            result['candidates'][0]['content'].get('parts')):
            return result['candidates'][0]['content']['parts'][0].get('text')
        return None
    except requests.exceptions.RequestException as e:
        print(f"Error calling Gemini API: {e}")
        return None

# --- 4. Create API and Webpage Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model is not loaded.'}), 500
    if not request.json or 'description' not in request.json:
        return jsonify({'error': 'Missing "description"'}), 400

    user_text = request.json['description']
    result = get_hybrid_diagnosis(user_text)
    return jsonify(result)

@app.route('/chat', methods=['POST'])
def chat():
    if not request.json or 'message' not in request.json:
        return jsonify({'error': 'Missing "message" in request body'}), 400
    user_prompt = request.json['message']
    reply_text = call_gemini_api(user_prompt)
    
    if reply_text:
        return jsonify({'reply': reply_text})
    else:
        return jsonify({'error': 'Failed to get a response from the AI service.'}), 503

# --- GEMINI-POWERED ENDPOINTS ---
@app.route('/explain_symptoms', methods=['POST'])
def explain_symptoms():
    data = request.json
    if not data or 'symptoms' not in data or 'disease' not in data:
        return jsonify({'error': 'Missing symptoms or disease in request'}), 400
    
    prompt = f"In simple and easy-to-understand terms for a non-medical person, briefly explain how the following symptoms: '{data['symptoms']}' are related to the medical condition: '{data['disease']}'. Keep the explanation concise and clear."
    explanation = call_gemini_api(prompt)
    
    if explanation:
        return jsonify({'explanation': explanation})
    else:
        return jsonify({'error': 'Failed to generate an explanation.'}), 503

@app.route('/suggest_meal', methods=['POST'])
def suggest_meal():
    data = request.json
    if not data or 'diet' not in data or 'disease' not in data:
        return jsonify({'error': 'Missing diet information or disease in request'}), 400

    prompt = f"Based on the following dietary recommendations for '{data['disease']}': '{data['diet']}', suggest a simple recipe for a single meal (breakfast, lunch, or dinner). Provide a name for the meal, a short list of ingredients, and simple instructions."
    suggestion = call_gemini_api(prompt)
    
    if suggestion:
        return jsonify({'suggestion': suggestion})
    else:
        return jsonify({'error': 'Failed to generate a meal suggestion.'}), 503

# --- 5. Run the Flask App ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
