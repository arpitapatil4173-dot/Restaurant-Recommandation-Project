import pandas as pd
import numpy as np
import pickle
import re
import warnings
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

print("Loading dataset from restaurant1.csv...")
df = pd.read_csv(os.path.join(os.path.dirname(__file__), 'restaurant1.csv'))
print(f"Dataset Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Drop rows missing key fields
required_cols = ['name', 'cuisines', 'rest_type', 'location']
for col in required_cols:
    if col in df.columns:
        df = df.dropna(subset=[col])

df.drop_duplicates(subset='name', keep='first', inplace=True)
df = df.reset_index(drop=True)
print(f"After dedup: {df.shape}")

# Feature Engineering
def create_soup(x):
    cuisines = str(x['cuisines']).replace(', ', ' ') if 'cuisines' in x else ''
    rest_type = str(x['rest_type']).replace(', ', ' ') if 'rest_type' in x else ''
    city = str(x['listed_in(city)']).replace(' ', '') if 'listed_in(city)' in x else ''
    return f"{cuisines} {rest_type} {city}"

df['soup'] = df.apply(create_soup, axis=1)
df['soup'] = df['soup'].apply(lambda x: re.sub('[^a-zA-Z ]', ' ', x).lower())

print("Calculating cosine similarity matrix...")
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(df['soup'])
cosine_sim = cosine_similarity(count_matrix, count_matrix)

indices = pd.Series(df.index, index=df['name']).drop_duplicates()

# Determine cost column name
cost_col = 'approx_cost(for two people)' if 'approx_cost(for two people)' in df.columns else df.columns[-1]

model_data = {
    'similarity_matrix': cosine_sim,
    'indices': indices,
    'restaurant_data': df[['name', 'cuisines', 'location', 'rate', cost_col]].rename(columns={cost_col: 'approx_cost(for two people)'})
}

pkl_path = os.path.join(os.path.dirname(__file__), 'restaurant.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump(model_data, f)

print(f"Model saved to: {pkl_path}")
print(f"Total restaurants indexed: {len(indices)}")
