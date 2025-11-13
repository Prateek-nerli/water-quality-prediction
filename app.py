# # FINAL FLASK APP WITH EXPERT SYSTEM

# This integrates the Expert System directly into Flask for consistent,
# high-confidence predictions using both ML and water quality standards.

# ```python
import matplotlib.pyplot as plt
import io
import base64

from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, template_folder='Templates')

print("="*70)
print("Loading model and scaler...")
try:
    model = joblib.load('svm.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✓ Model loaded successfully!")
    print("✓ Scaler loaded successfully!")
    print("="*70)
except Exception as e:
    print(f"Error loading files: {e}")

class WaterQualityExpertSystem:
    """Expert System with water quality standards"""
    
    def apply_expert_rules(self, features_dict):
        """Apply WHO/EPA water quality standards"""
        
        ph = features_dict['ph']
        hardness = features_dict['Hardness']
        chloramines = features_dict['Chloramines']
        sulfate = features_dict['Sulfate']
        organic_carbon = features_dict['Organic_carbon']
        trihalomethanes = features_dict['Trihalomethanes']
        
        expert_score = 0
        
        # Rule 1: pH (WHO/EPA: 6.5-8.5)
        if 6.5 <= ph <= 8.5:
            expert_score += 3
        elif 6.0 <= ph <= 9.0:
            expert_score += 1
        else:
            expert_score -= 2
        
        # Rule 2: Hardness (< 300 is good)
        if hardness < 300:
            expert_score += 2
        elif hardness < 500:
            expert_score += 1
        
        # Rule 3: Chloramines (disinfectant)
        if chloramines <= 4:
            expert_score += 2
        elif chloramines <= 8:
            expert_score += 1
        
        # Rule 4: Sulfate (EPA limit: 250)
        if sulfate < 250:
            expert_score += 2
        elif sulfate < 400:
            expert_score += 1
        
        # Rule 5: Organic Carbon (lower is better)
        if organic_carbon < 15:
            expert_score += 2
        elif organic_carbon < 20:
            expert_score += 1
        
        # Rule 6: Trihalomethanes (EPA limit: 80)
        if trihalomethanes < 80:
            expert_score += 2
        elif trihalomethanes < 100:
            expert_score += 1
        
        return expert_score / 10.0

expert_system = WaterQualityExpertSystem()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        ph = float(request.form.get('ph', 0))
        hardness = float(request.form.get('hardness', 0))
        solids = float(request.form.get('solids', 0))
        chloramines = float(request.form.get('chloramines', 0))
        sulfate = float(request.form.get('sulfate', 0))
        conductivity = float(request.form.get('conductivity', 0))
        organic_carbon = float(request.form.get('organic_carbon', 0))
        trihalomethanes = float(request.form.get('trihalomethanes', 0))
        turbidity = float(request.form.get('turbidity', 0))

        # DataFrame for model and expert system
        features_df = pd.DataFrame({
            'ph': [ph],
            'Hardness': [hardness],
            'Solids': [solids],
            'Chloramines': [chloramines],
            'Sulfate': [sulfate],
            'Conductivity': [conductivity],
            'Organic_carbon': [organic_carbon],
            'Trihalomethanes': [trihalomethanes],
            'Turbidity': [turbidity]
        })

        # ML Prediction (as before)
        features_scaled = scaler.transform(features_df)
        ml_pred = model.predict(features_scaled)[0]
        ml_proba = model.predict_proba(features_scaled)[0]
        ml_safe_prob = ml_proba[1]
        expert_prob = expert_system.apply_expert_rules(features_df.iloc[0].to_dict())
        hybrid_prob = (ml_safe_prob * 0.6) + (expert_prob * 0.4)
        hybrid_pred = 1 if hybrid_prob >= 0.5 else 0

        # Prepare result variables
        if hybrid_pred == 1:
            result = "✓ Safe for Drinking Water"
            status = "POTABLE"
            confidence = hybrid_prob * 100
            color = "green"
        else:
            result = "✗ Not Safe for Drinking Water"
            status = "NOT POTABLE"
            confidence = (1 - hybrid_prob) * 100
            color = "red"

        # --- GRAPH GENERATION ---
        param_names = ['pH', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic Carbon', 'Trihalomethanes', 'Turbidity']
        input_vals = [ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]
        safe_min = [6.5, 0, 0, 0, 0, 0, 0, 0, 0]
        safe_max = [8.5, 300, 20000, 4, 250, 600, 15, 80, 5]
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.bar(param_names, input_vals, alpha=0.6, label="Your Value")
        ax.plot(param_names, safe_max, color='g', linestyle='--', label="Safe Max")
        ax.plot(param_names, safe_min, color='b', linestyle='--', label="Safe Min")
        plt.xticks(rotation=30, ha='right')
        plt.legend()
        plt.tight_layout()
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        graph_url = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        # --- END GRAPH GENERATION ---

        return render_template(
            'result.html',
            prediction=result,
            status=status,
            confidence=f"{confidence:.2f}",
            color=color,
            ph=f"{ph:.2f}",
            hardness=f"{hardness:.2f}",
            solids=f"{solids:.2f}",
            chloramines=f"{chloramines:.2f}",
            sulfate=f"{sulfate:.2f}",
            conductivity=f"{conductivity:.2f}",
            organic_carbon=f"{organic_carbon:.2f}",
            trihalomethanes=f"{trihalomethanes:.2f}",
            turbidity=f"{turbidity:.2f}",
            graph_url=graph_url
        )
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        print(f"ERROR: {error_msg}")
        return render_template('error.html', error=error_msg)


if __name__ == '__main__':
    print("\n" + "="*70)
    print("FLASK APP WITH EXPERT SYSTEM")
    print("="*70)
    print("Using Hybrid Predictions: 60% ML + 40% Expert Rules")
    print("Go to: http://127.0.0.1:5000/")
    print("="*70 + "\n")
    app.run(debug=True)
