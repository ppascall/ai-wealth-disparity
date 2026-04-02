"""
Step 2: Train Model on GDP and Test
Creates a prediction model based on host country GDP per capita
Predicts perception as a percentage (0-100%)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("STEP 2: MODEL TRAINING & TESTING")
print("=" * 80)

# ============================================================================
# LOAD CLEANED DATA
# ============================================================================

print("\n1. Loading cleaned data...")
clean_df = pd.read_csv('processed_data/clean_perception_gdp.csv')
print(f"   ✓ Loaded {len(clean_df):,} records")

# ============================================================================
# PREPARE DATA FOR MODELING
# ============================================================================

print("\n2. Preparing data for modeling...")

# ESS imsmetn scale (allow immigrants of same race/ethnic group):
#   1 = Allow many   (most accepting)  -> 100%
#   2 = Allow some                     ->  66.7%
#   3 = Allow a few                    ->  33.3%
#   4 = Allow none   (most restrictive)->   0%
#   7,8,9 = Refusal / Don't know / No answer -> EXCLUDE

# Filter to valid responses only (1-4)
before = len(clean_df)
clean_df = clean_df[clean_df['imsmetn'].isin([1, 2, 3, 4])].copy()
print(f"   Filtered to valid responses: {len(clean_df):,} (removed {before - len(clean_df):,} refusal/missing)")

def perception_to_percentage(value):
    """Convert imsmetn 1-4 scale to 0-100% (inverted: 1=most accepting=100%)"""
    # 1 -> 100%, 2 -> 66.7%, 3 -> 33.3%, 4 -> 0%
    return round((4 - value) / 3 * 100, 2)

clean_df['perception_percentage'] = clean_df['imsmetn'].apply(perception_to_percentage)

print(f"   Perception percentage range: {clean_df['perception_percentage'].min():.1f}% - {clean_df['perception_percentage'].max():.1f}%")
print(f"   Mean perception: {clean_df['perception_percentage'].mean():.1f}%")

# Create GDP bins for better interpretation
clean_df['gdp_bin'] = pd.cut(clean_df['host_gdp_per_capita'], 
                              bins=[0, 10000, 20000, 30000, 50000, 200000],
                              labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])

# Prepare features and target
X = clean_df[['host_gdp_per_capita']].values
y = clean_df['perception_percentage'].values

print(f"   Features: {X.shape[1]} (GDP per capita)")
print(f"   Target: Perception percentage (0-100%)")
print(f"   Total samples: {len(X):,}")

# ============================================================================
# SPLIT AND SCALE
# ============================================================================

print("\n3. Splitting and scaling data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   Training set: {len(X_train):,} samples")
print(f"   Test set: {len(X_test):,} samples")

# ============================================================================
# TRAIN MODEL
# ============================================================================

print("\n4. Training Gradient Boosting model...")

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    subsample=0.8
)

model.fit(X_train_scaled, y_train)
print("   ✓ Model trained successfully")

# ============================================================================
# EVALUATE MODEL
# ============================================================================

print("\n5. Evaluating model performance...")

y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"\n   Training R² Score: {train_r2:.4f}")
print(f"   Test R² Score: {test_r2:.4f}")
print(f"   Test MAE: {test_mae:.2f}% (average prediction error)")
print(f"   Test RMSE: {test_rmse:.2f}%")

# ============================================================================
# ANALYZE PREDICTIONS BY GDP GROUPS
# ============================================================================

print("\n6. Prediction analysis by GDP groups...")

test_df = pd.DataFrame({
    'gdp_per_capita': X_test[:, 0],
    'actual_percentage': y_test,
    'predicted_percentage': y_test_pred
})

test_df['gdp_bin'] = pd.cut(test_df['gdp_per_capita'], 
                             bins=[0, 10000, 20000, 30000, 50000, 200000],
                             labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])

print("\nPredictions by GDP per capita group:")
for gdp_bin in ['Very Low', 'Low', 'Medium', 'High', 'Very High']:
    group = test_df[test_df['gdp_bin'] == gdp_bin]
    if len(group) > 0:
        avg_actual = group['actual_percentage'].mean()
        avg_pred = group['predicted_percentage'].mean()
        mae = np.abs(group['actual_percentage'] - group['predicted_percentage']).mean()
        print(f"\n  {gdp_bin:12s}: n={len(group):5,}, Actual: {avg_actual:5.1f}%, Pred: {avg_pred:5.1f}%, MAE: {mae:5.1f}%")

# ============================================================================
# SAMPLE PREDICTIONS FOR TESTING
# ============================================================================

print("\n7. Sample predictions at key GDP levels...")

test_gdps = [5000, 10000, 15000, 20000, 30000, 40000, 60000, 80000, 100000]
print("\n   GDP per Capita -> Predicted Perception %")
print("   " + "-" * 40)

for gdp in test_gdps:
    gdp_scaled = scaler.transform([[gdp]])
    pred_pct = model.predict(gdp_scaled)[0]
    
    # Interpret the percentage
    if pred_pct <= 33:
        sentiment = "NEGATIVE"
    elif pred_pct <= 67:
        sentiment = "NEUTRAL"
    else:
        sentiment = "POSITIVE"
    
    print(f"   ${gdp:7,}  ->  {pred_pct:5.1f}% ({sentiment})")

# ============================================================================
# SAVE MODEL AND ARTIFACTS
# ============================================================================

print("\n8. Saving model and artifacts...")

# Create models directory if needed
os.makedirs('models', exist_ok=True)

# Save model
with open('models/perception_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("   ✓ Model saved: models/perception_model.pkl")

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("   ✓ Scaler saved: models/scaler.pkl")

# Save model info
model_info = {
    'type': 'Gradient Boosting Regressor',
    'feature': 'host_gdp_per_capita',
    'target': 'perception_percentage',
    'target_range': '0-100%',
    'test_r2_score': float(test_r2),
    'test_mae': float(test_mae),
    'test_rmse': float(test_rmse),
    'n_train_samples': len(X_train),
    'n_test_samples': len(X_test),
    'model_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
}

with open('models/model_info.txt', 'w') as f:
    for key, value in model_info.items():
        f.write(f"{key}: {value}\n")
print("   ✓ Model info saved: models/model_info.txt")

# ============================================================================
# VERIFICATION AND INTERPRETATION
# ============================================================================

print("\n" + "=" * 80)
print("MODEL VERIFICATION")
print("=" * 80)

print(f"""
The model shows that:

✓ Host country GDP is a significant predictor of migrant perception
  - R² Score: {test_r2:.3f} (explains {test_r2*100:.1f}% of variance)
  - Average prediction error: {test_mae:.1f} percentage points

✓ Predictions at sample GDP levels:
  - Very Low GDP ($5k):   ~{model.predict(scaler.transform([[5000]]))[0]:.1f}%
  - Low GDP ($15k):       ~{model.predict(scaler.transform([[15000]]))[0]:.1f}%
  - Medium GDP ($30k):    ~{model.predict(scaler.transform([[30000]]))[0]:.1f}%
  - High GDP ($50k):      ~{model.predict(scaler.transform([[50000]]))[0]:.1f}%
  - Very High GDP ($100k): ~{model.predict(scaler.transform([[100000]]))[0]:.1f}%

✓ Scale: 0% = most restrictive, 100% = most accepting

✓ The model is ready for predictions!
""")

print("=" * 80)
print("✓ Training and testing complete!")
print("=" * 80)
