import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv('C:/Users/TARUNKUMARREDDY/Downloads/Project/user_behavior_dataset.csv')

# Drop the 'User ID' column
df.drop(['User ID'], axis=1, inplace=True)

# Preprocessing: Convert 'User Behavior Class' to binary for ROC curve
le = LabelEncoder()
df['User Behavior Class'] = le.fit_transform(df['User Behavior Class'])

# Define features and target
X = df[['App Usage Time (min/day)', 'Screen On Time (hours/day)', 'Battery Drain (mAh/day)', 'Number of Apps Installed', 'Data Usage (MB/day)']]
y = df['User Behavior Class']

# Scale features
scaler = MinMaxScaler()
X['Data Usage (MB/day)'] = scaler.fit_transform(df[['Data Usage (MB/day)']])
X['Battery Drain (mAh/day)'] = scaler.fit_transform(df[['Battery Drain (mAh/day)']])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Train Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=1)
rf.fit(X_train, y_train)

# Predict probabilities for ROC curve
y_pred_proba = rf.predict(X_test)

# Compute ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")

# Save the plot as an image
plt.savefig('roc_curve.png')

# Display the plot
plt.show()

print("ROC curve image saved as 'roc_curve.png'")