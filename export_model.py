"""
Run this script ONCE to export your trained model and column names.
Place this file next to your model.ipynb and bengaluru_house_prices.csv
Then run: python export_model.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pickle
import json

# ── Reproduce the exact cleaning pipeline from your notebook ──────────────

df1 = pd.read_csv('bengaluru_house_prices.csv')
df2 = df1.drop(columns=['area_type', 'availability', 'society'])
df3 = df2.dropna()
df3 = df3.copy()
df3['bhk'] = df3['size'].apply(lambda x: int(x.split(' ')[0]))

def is_float(x):
    try:
        float(x)
        return True
    except:
        return False

df4 = df3[df3['total_sqft'].apply(is_float)].copy()
df4['total_sqft'] = df4['total_sqft'].astype(float)
df5 = df4.copy()
df5['price_per_sqft'] = df5['price'] * 100000 / df5['total_sqft']

# Location consolidation (keep locations with >10 entries, rest → 'other')
df5['location'] = df5['location'].apply(lambda x: x.strip())
location_stats = df5.groupby('location')['location'].agg('count').sort_values(ascending=False)
location_stats_less_than_10 = location_stats[location_stats <= 10]
df5['location'] = df5['location'].apply(
    lambda x: 'other' if x in location_stats_less_than_10 else x
)

# Remove outliers: price per sqft
df6 = df5.copy()
def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.price_per_sqft)
        st = np.std(subdf.price_per_sqft)
        reduced = subdf[(subdf.price_per_sqft > (m - st)) & (subdf.price_per_sqft <= (m + st))]
        df_out = pd.concat([df_out, reduced], ignore_index=True)
    return df_out

df7 = remove_pps_outliers(df6)

# Remove outliers: bhk vs sqft
def remove_bhk_outliers(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('bhk'):
            bhk_stats[bhk] = {
                'mean': np.mean(bhk_df.total_sqft),
                'std': np.std(bhk_df.total_sqft),
                'count': bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby('bhk'):
            stats = bhk_stats.get(bhk - 1)
            if stats and stats['count'] > 5:
                exclude_indices = np.append(
                    exclude_indices,
                    bhk_df[bhk_df.total_sqft < stats['mean']].index.values
                )
    return df.drop(exclude_indices, axis='index')

df8 = remove_bhk_outliers(df7)
df9 = df8[df8.bath < df8.bhk + 2]
df10 = df9.drop(['size', 'price_per_sqft'], axis='columns')

# One-hot encode locations
df11 = pd.get_dummies(df10, columns=['location'])
df12 = df11.drop(['location_other'] if 'location_other' in df11.columns else [], axis='columns', errors='ignore')

# Rename boolean location columns (remove 'location_' prefix if present)
df12.columns = [c.replace('location_', '') if c.startswith('location_') else c for c in df12.columns]

X = df12.drop(columns=['price'])
y = df12['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

model = LinearRegression()
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
print(f"Model R² score: {score:.4f}")

# ── Save artifacts ─────────────────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

columns = {'data_columns': [col.lower() for col in X.columns.tolist()]}
with open('columns.json', 'w') as f:
    json.dump(columns, f)

print("✅ Saved model.pkl and columns.json")
print(f"   Total features: {len(X.columns)}")
print(f"   Locations: {len([c for c in X.columns if c not in ['total_sqft','bath','balcony','bhk']])}")
