import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
import os
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple

# --- Configuration ---
# You must set your actual OpenAI API Key here
# os.environ["OPENAI_API_KEY"] = "YOUR_API_KEY"
# EMBEDDING_MODEL = "text-embedding-ada-002"

# Mocking the OpenAI API Key for a runnable prototype
if "OPENAI_API_KEY" not in os.environ:
    print("WARNING: OPENAI_API_KEY not set. Using mock embeddings.")
    # Set a dummy key to prevent simple import errors in a real setup
    # os.environ["OPENAI_API_KEY"] = "DUMMY_KEY"
    MOCK_EMBEDDING_DIM = 1536  # Standard dimension for text-embedding-ada-002
    USE_MOCK = True
else:
    USE_MOCK = False


# 1. Create Mock Product Data
data = {
    "name": [
        "Boho Maxi Dress",
        "Classic Leather Jacket",
        "Oversized Knit Sweater",
        "Neon Athleisure Leggings",
        "Minimalist Slip Skirt",
        "Vintage Floral Blouse",
        "Sleek Pinstripe Blazer",
        "Cozy Fleece Joggers",
        "Edgy Chain Belt",
        "Tie-Dye Lounge Set"
    ],
    "desc": [
        "Flowy, earthy tones and delicate lace for festival vibes and free spirits.",
        "Timeless black leather, perfect for adding a structured, rebellious edge to any outfit.",
        "Chunky, wool-blend knit in soft cream, ideal for cozy evenings and relaxation.",
        "High-performance stretch fabric in vibrant neon colors for energetic urban workouts.",
        "Simple, elegant satin midi skirt with a clean silhouette for refined, subtle style.",
        "Lightweight cotton with a ditsy print, evoking a soft, nostalgic, and romantic mood.",
        "Sharp tailoring and dark pinstripes; the essence of modern, powerful business chic.",
        "Ultra-soft fleece material, designed for ultimate comfort and lazy weekend wear.",
        "Heavy silver chain hardware for a bold, statement-making, and slightly punk aesthetic.",
        "Bright, swirling pastel colors in a relaxed fit; a cheerful and playful vibe."
    ],
    "tags": [
        ["boho", "festival", "earthy"],
        ["edgy", "classic", "rebellious"],
        ["cozy", "warm", "minimalist"],
        ["energetic", "urban", "sporty"],
        ["minimalist", "elegant", "chic"],
        ["romantic", "vintage", "soft"],
        ["business", "chic", "powerful"],
        ["cozy", "relaxed", "comfort"],
        ["edgy", "statement", "punk"],
        ["playful", "relaxed", "cheerful"]
    ]
}

df = pd.DataFrame(data)
print("Product Data:")
print(df.head())
print("\n---")
# --- Mock Embedding Function ---
# IMPORTANT: This function generates random vectors for demonstration.
# You must replace it with the actual OpenAI API call for real results.
def get_mock_embedding(text: str) -> List[float]:
    """Generates a mock vector of the correct dimension."""
    # Ensure a constant seed for reproducible mock results
    np.random.seed(hash(text) % (2**32 - 1))
    return np.random.rand(MOCK_EMBEDDING_DIM).tolist()

# --- Real Embedding Function Placeholder (Uncomment/Implement for real test) ---
# import openai
# from openai import OpenAI
# client = OpenAI()
# def get_openai_embedding(text: str) -> List[float]:
#     """Calls the OpenAI API to get the embedding."""
#     try:
#         response = client.embeddings.create(
#             input=text,
#             model=EMBEDDING_MODEL
#         )
#         return response.data[0].embedding
#     except Exception as e:
#         print(f"Error getting embedding: {e}")
#         return get_mock_embedding(text) # Fallback to mock

# Define the function to use
if USE_MOCK:
    get_embedding = get_mock_embedding
    print(f"Using **Mock Embeddings** with dimension {MOCK_EMBEDDING_DIM}.")
else:
    # get_embedding = get_openai_embedding
    # Placeholder for the real logic
    get_embedding = get_mock_embedding 
    print("Using real (placeholder) embedding function.")


# 2. Generate Embeddings for all products
print("\nGenerating product embeddings...")
df['embedding'] = df['desc'].apply(get_embedding)
print(f"Embedding generated for {len(df)} products.")
print(f"Example embedding vector shape: {np.array(df['embedding'].iloc[0]).shape}")
print("---")
# The core matching logic
def get_vibe_matches(query: str, df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """
    Computes cosine similarity between the query and all product embeddings
    and returns the top N matches.
    """
    start_time = time.time()
    
    # 1. Embed the Query
    query_vector = np.array(get_embedding(query)).reshape(1, -1)
    
    # Edge Case: Check for empty vector (shouldn't happen with API, but good for robustness)
    if query_vector.size == 0:
        print("ERROR: Query vector is empty.")
        return pd.DataFrame()

    # 2. Extract Product Vectors
    product_vectors = np.vstack(df['embedding'].values)
    
    # 3. Compute Cosine Similarity
    # cosine_similarity returns a 2D array: [[score_1, score_2, ...]]
    sim_scores = cosine_similarity(query_vector, product_vectors)[0]
    
    # 4. Rank Results
    df['similarity_score'] = sim_scores
    ranked_results = df.sort_values(by='similarity_score', ascending=False).head(top_n)
    
    latency = time.time() - start_time
    
    return ranked_results[['name', 'desc', 'similarity_score', 'tags']], latency

# Define the sample query
SAMPLE_QUERY = "energetic urban chic"
print(f"Running match for sample query: **'{SAMPLE_QUERY}'**")

# Run the match
results, latency = get_vibe_matches(SAMPLE_QUERY, df.copy())
print(f"Latency for search: {latency:.4f} seconds")
print("\nTop 3 Matches:")
print(results)
print("---")
# The core matching logic
def get_vibe_matches(query: str, df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """
    Computes cosine similarity between the query and all product embeddings
    and returns the top N matches.
    """
    start_time = time.time()
    
    # 1. Embed the Query
    query_vector = np.array(get_embedding(query)).reshape(1, -1)
    
    # Edge Case: Check for empty vector (shouldn't happen with API, but good for robustness)
    if query_vector.size == 0:
        print("ERROR: Query vector is empty.")
        return pd.DataFrame()

    # 2. Extract Product Vectors
    product_vectors = np.vstack(df['embedding'].values)
    
    # 3. Compute Cosine Similarity
    # cosine_similarity returns a 2D array: [[score_1, score_2, ...]]
    sim_scores = cosine_similarity(query_vector, product_vectors)[0]
    
    # 4. Rank Results
    df['similarity_score'] = sim_scores
    ranked_results = df.sort_values(by='similarity_score', ascending=False).head(top_n)
    
    latency = time.time() - start_time
    
    return ranked_results[['name', 'desc', 'similarity_score', 'tags']], latency

# Define the sample query
SAMPLE_QUERY = "energetic urban chic"
print(f"Running match for sample query: **'{SAMPLE_QUERY}'**")

# Run the match
results, latency = get_vibe_matches(SAMPLE_QUERY, df.copy())
print(f"Latency for search: {latency:.4f} seconds")
print("\nTop 3 Matches:")
print(results)
print("---")
test_queries = [
    "cozy cottage core",
    "sharp, powerful business look",
    "bold, punk statement"
]

all_results = []
latency_log = {}
SIM_THRESHOLD = 0.7

print("### Running Test & Evaluation ###")
print(f"Good Match Threshold: **Similarity Score > {SIM_THRESHOLD}**")

for i, query in enumerate(test_queries):
    print(f"\n--- Query {i+1}: '{query}' ---")
    
    # Run Match
    match_df, latency = get_vibe_matches(query, df.copy())
    
    # Log Data
    all_results.append({
        "query": query,
        "results": match_df,
        "latency": latency,
        "good_matches": (match_df['similarity_score'] > SIM_THRESHOLD).sum()
    })
    latency_log[query] = latency
    
    # Print Results
    print(f"Latency: {latency:.4f}s")
    print(f"Top Match: {match_df.iloc[0]['name']} (Score: {match_df.iloc[0]['similarity_score']:.3f})")
    print(f"Total 'Good' Matches (>{SIM_THRESHOLD}): {all_results[-1]['good_matches']}/3")


# --- Edge Case Handling Example: No Match Fallback ---
# For a real system, 'no match' often means a low score across the board.
# We'll simulate a fallback prompt if the top score is poor (e.g., < 0.5)

LOW_SCORE_THRESHOLD = 0.5
test_query_low = "I need a unicorn horn and glitter boots" # Likely poor match
match_df_low, _ = get_vibe_matches(test_query_low, df.copy())

print(f"\n--- Edge Case: Low Match Score ---")
print(f"Test Query: '{test_query_low}'")

top_score = match_df_low.iloc[0]['similarity_score']
print(f"Top Match Score: {top_score:.3f}")

if top_score < LOW_SCORE_THRESHOLD:
    print(f"**EDGE CASE HANDLED**: Top score ({top_score:.3f}) is below {LOW_SCORE_THRESHOLD}.")
    print("FALLBACK PROMPT: 'Your request is unique! Please try a different vibe, or browse our **New Arrivals**.'")
else:
    print("**EDGE CASE NOT TRIGGERED**: Match found with score >= 0.5.")
    
# --- Plot Latency ---
plt.figure(figsize=(8, 4))
queries = list(latency_log.keys())
latencies = list(latency_log.values())
plt.bar(queries, latencies, color='skyblue')
plt.ylabel('Latency (Seconds)')
plt.title('Vibe Matcher Search Latency (Mock)')
plt.ylim(0, max(latencies) * 1.2 if latencies else 0.1) # Set y-limit
plt.xticks(rotation=15, ha="right")
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show() #
