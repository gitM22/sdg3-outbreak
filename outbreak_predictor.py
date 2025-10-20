"""
SDG 3 - Good Health and Well-Being 🌍
AI Project: Disease Outbreak Prediction

Objective:
Use machine learning to predict disease outbreaks (like malaria or flu)
based on environmental and health data.

Approach:
- Use Supervised Learning (Regression/Classification)
- Train a model on example dataset (e.g., temperature, rainfall, population, cases)
- Predict outbreak risk for future scenarios

Libraries:
pandas, numpy, scikit-learn, matplotlib, seaborn
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
# Load sample dataset

#Simulated dataset for demonstration purposes
data = {
    'temperature': np.random.uniform(20, 40, 1000),
    'rainfall': np.random.uniform(0, 200, 1000),
    'population_density': np.random.uniform(50, 5000, 1000),
    'previous_cases': np.random.randint(0, 100, 1000),
    'outbreak': np.random.randint(0, 2, 1000)  # 0: No outbreak, 1: Outbreak
}

df = pd.DataFrame(data)
print(df.head)()    
