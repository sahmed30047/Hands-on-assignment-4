import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pyod.models.auto_encoder import AutoEncoder
import matplotlib.pyplot as plt

# Load and explore data
df = pd.read_csv('creditcard.csv')
print(df.head())
print(df['Class'].value_counts())

# Preprocess data
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df.drop('Class', axis=1))
X_train, X_test, y_train, y_test = train_test_split(df_scaled, df['Class'], test_size=0.2, random_state=42)

# Build and train model
model = AutoEncoder(hidden_neurons=[64, 32, 32, 64], epochs=10, contamination=0.001)
model.fit(X_train)

# Evaluate model
y_pred = model.predict(X_test)
errors = model.decision_function(X_test)

# Visualize
plt.hist(errors[y_test == 0], bins=50, alpha=0.5, label='Normal')
plt.hist(errors[y_test == 1], bins=50, alpha=0.5, label='Fraud')
plt.legend()
plt.xlabel('Reconstruction Error')
plt.ylabel('Frequency')
plt.title('Reconstruction Errors for Normal vs. Fraud Transactions')
plt.show()
