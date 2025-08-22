import pandas as pd
import pickle
df=pd.read_csv(r"C:\\Users\\Lenovo\\Desktop\\Health ai\\Data\\consolidated_disease_data.csv")
df1=pd.read_csv(r"C:\\Users\\Lenovo\\Desktop\\Health ai\\Data\\Diseases_and_Symptoms_dataset.csv")
df1.rename(columns={'diseases': 'Disease'}, inplace=True)
df1['Disease'] = df1['Disease'].str.lower().str.strip()
df['Disease'] = df['Disease'].str.lower().str.strip()




X = df1.drop('Disease', axis=1)
y = df1['Disease']
print("Features (X) shape:", X.shape)
print("Target (y) shape:", y.shape)


symptom_columns = X.columns.tolist()

# Save this list to a file using pickle

with open('symptom_columns.pkl', 'wb') as f:
    pickle.dump(symptom_columns, f)
print("Symptom list saved to 'symptom_columns.pkl'")


from sklearn.metrics import accuracy_score
#from sklearn.base import accuracy_score
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print( X_train.shape)
print( X_test.shape)

from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Train the model on the same training data
rf_model.fit(X_train, y_train)

# 3. Evaluate the new model
y_pred_rf = rf_model.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"Random Forest Model Accuracy: {accuracy_rf * 100:.2f}%")
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("Model successfully saved to 'random_forest_model.pkl'")

# --- 4. Create the Main Diagnostic Function ---
def get_hybrid_diagnosis(user_description: str):
  
    # Step 1: NLP - Extract keywords from the user's text
    matched_symptoms = []
    text_lower = user_description.lower()
    for symptom in symptom_columns:
        # Replace underscores with spaces for better matching (e.g., 'back_pain' -> 'back pain')
        if symptom.replace('_', ' ') in text_lower:
            matched_symptoms.append(symptom)
            
    if not matched_symptoms:
        print("\nCould not identify any known symptoms in your description. Please be more specific.")
        return

    # Step 2: Vectorization - Create the input vector for the model
    input_vector = [0] * len(symptom_columns)
    for i, symptom in enumerate(symptom_columns):
        if symptom in matched_symptoms:
            input_vector[i] = 1
    
    # Step 3: Prediction - Use the Random Forest model
    predicted_disease = rf_model.predict([input_vector])[0]
    
    # Step 4: Information Retrieval - Look up the info for the predicted disease
    disease_info = df[df['Disease'] == predicted_disease]

    if disease_info.empty:
        print(f"\nPredicted disease '{predicted_disease}' but could not find its information.")
        return

    # --- Display the Results ---
    print("\n--- Diagnostic Suggestion Based on Your Description ---\n")
    print(f"**Identified Symptoms:** {', '.join(matched_symptoms)}\n")
    print(f"**Predicted Disease:** {predicted_disease}\n")
    print(f"**Description:** {disease_info['Description'].values[0]}\n")
    print(f"**Suggested Diet:**\n{disease_info['Diet'].values[0]}\n")
    print(f"**Suggested Medication:**\n{disease_info['Medication'].values[0]}\n")
    print(f"**Suggested Workouts:**\n{disease_info['Workouts'].values[0]}\n")
    print(f"**Suggested Precautions:**\n{disease_info['Precautions'].values[0]}\n")
    print("---")
    print("⚠️ **Disclaimer:** This is an informational suggestion and not a substitute for professional medical advice. Please consult a doctor.")

