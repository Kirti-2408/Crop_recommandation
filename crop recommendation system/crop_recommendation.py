import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ==========================================
# STEP 1: LOAD & EXPLORE DATA
# ==========================================
print("📂 Loading dataset...")
# Make sure 'Crop_recommendation.csv' is in the same folder!
try:
    df = pd.read_csv('Crop_recommendation.csv')
    print(f"✅ Data loaded! Shape: {df.shape}")
except FileNotFoundError:
    print("❌ Error: 'Crop_recommendation.csv' not found.")
    exit()

# Separate features (X) and target label (y)
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# ==========================================
# STEP 2: SPLIT DATA
# ==========================================
# 80% for training the model, 20% for testing it
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# STEP 3: TRAIN THE MODEL (Random Forest)
# ==========================================
print("\n🔄 Training Random Forest Model...")
# n_estimators=100 means we use 100 Decision Trees
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ Training Complete!")

# ==========================================
# STEP 4: EVALUATE PERFORMANCE
# ==========================================
print("\n📊 Evaluating Model...")
y_pred = model.predict(X_test)

# 1. Accuracy Score
acc = accuracy_score(y_test, y_pred)
print(f"🏆 Model Accuracy: {acc * 100:.2f}%")

# 2. Confusion Matrix Visualization
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix (Actual vs Predicted)')
plt.xlabel('Predicted Crop')
plt.ylabel('Actual Crop')
plt.show()

# 3. Detailed Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

# ==========================================
# STEP 5: SAVE THE MODEL
# ==========================================
# This saves the trained brain to a file so we can use it in a website later
joblib.dump(model, 'crop_app.pkl')
print("💾 Model saved to 'crop_app.pkl'")

# ==========================================
# STEP 6: REAL-TIME PREDICTION
# ==========================================
print("\n--- 🧪 Test with Custom Values ---")
# Example inputs: Nitrogen, Phosphorus, Potassium, Temp, Humidity, pH, Rainfall
# Let's try conditions suitable for Coffee
user_input = [[100, 20, 30, 25, 60, 6.5, 180]] 

prediction = model.predict(user_input)
print(f"Inputs: {user_input}")
print(f"🌾 Recommended Crop: {prediction[0]}")