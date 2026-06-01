"""
Bigram Language Model for Sentence Probability
Dataset: IMDB Dataset of 50K Movie Reviews
Assignment: Build a bigram model, calculate probabilities, and analyze its effectiveness
"""

# ====================================================================================
# PART 1: Download and Load the Dataset (1 Mark)
# ====================================================================================

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np

print("=" * 80)
print("PART 1: Download and Load the Dataset")
print("=" * 80)

# Load the latest version from Kaggle
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews",
    "",  # Load all files
)

print(f"Dataset loaded successfully!")
print(f"Total reviews in dataset: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Use the first 5,000 reviews
df = df.head(5000)
print(f"Using first 5,000 reviews for analysis")
print(f"\nFirst 5 records:")
print(df.head())
print(f"\nDataset shape: {df.shape}")

# ====================================================================================
# PART 2: Text Preprocessing (2 Marks)
# ====================================================================================

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

print("\n" + "=" * 80)
print("PART 2: Text Preprocessing")
print("=" * 80)

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Define preprocessing function
def preprocess_text(text):
    """
    Remove punctuations, special characters, and stopwords.
    Convert to lowercase and tokenize.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags and special characters
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    
    return tokens

# Apply preprocessing
print("Preprocessing text (removing punctuation, special characters, stopwords)...")
df['tokens'] = df['review'].apply(preprocess_text)

# Display preprocessing results
print("\nPreprocessing Results:")
print(f"Sample original review:\n{df['review'].iloc[0][:200]}...")
print(f"\nCorresponding tokens (first 20):\n{df['tokens'].iloc[0][:20]}")
print(f"Total tokens after preprocessing: {sum(len(tokens) for tokens in df['tokens'])}")

# ====================================================================================
# PART 3: Build Bigram Language Model (3 Marks)
# ====================================================================================

from nltk import ngrams
from collections import Counter
import math

print("\n" + "=" * 80)
print("PART 3: Build Bigram Language Model")
print("=" * 80)

# Create a single corpus from all reviews
corpus_tokens = []
for tokens in df['tokens']:
    # Add START and END tags
    tokens_with_tags = ['<START>'] + tokens + ['</END>']
    corpus_tokens.extend(tokens_with_tags)

print(f"Total tokens in corpus: {len(corpus_tokens)}")

# Create bigrams
bigrams_list = list(ngrams(corpus_tokens, 2))
print(f"Total bigrams generated: {len(bigrams_list)}")

# Create bigram count table
bigram_counts = Counter(bigrams_list)
print(f"Unique bigrams: {len(bigram_counts)}")

# Display top 10 most common bigrams
print("\nTop 10 most common bigrams:")
for (word1, word2), count in bigram_counts.most_common(10):
    print(f"  ({word1}, {word2}): {count}")

# Calculate MLE probability for the bigram ("like", "deep")
target_bigram = ("like", "deep")
print(f"\n--- MLE Probability for '{target_bigram}' ---")

if target_bigram in bigram_counts:
    bigram_count = bigram_counts[target_bigram]
    # P(like, deep) = count(like, deep) / total_bigrams
    p_like_deep = bigram_count / len(bigrams_list)
    print(f"Count of (like, deep): {bigram_count}")
    print(f"Total bigrams: {len(bigrams_list)}")
    print(f"P(like, deep) = {bigram_count} / {len(bigrams_list)} = {p_like_deep:.6f}")
else:
    print(f"Bigram {target_bigram} not found in corpus")
    p_like_deep = 0

# Create conditional probability table P(w2|w1)
print("\n--- Conditional Probability Table P(word2|word1) ---")

# Count occurrences of each word as first word in bigrams
first_word_counts = Counter([w1 for w1, w2 in bigrams_list])

# Create conditional probability dictionary
conditional_probs = {}
for (w1, w2), count in bigram_counts.items():
    if w1 not in conditional_probs:
        conditional_probs[w1] = {}
    p_w2_given_w1 = count / first_word_counts[w1]
    conditional_probs[w1][w2] = p_w2_given_w1

# Display probabilities for key words
print("\nP(word2|'like'):")
if 'like' in conditional_probs:
    for word2, prob in sorted(conditional_probs['like'].items(), 
                              key=lambda x: x[1], reverse=True)[:10]:
        print(f"  P({word2}|like) = {prob:.6f}")

print("\nP(word2|'deep'):")
if 'deep' in conditional_probs:
    for word2, prob in sorted(conditional_probs['deep'].items(), 
                              key=lambda x: x[1], reverse=True)[:10]:
        print(f"  P({word2}|deep) = {prob:.6f}")

# ====================================================================================
# PART 4: Calculate P("I like deep learning") using Chain Rule (2 Marks)
# ====================================================================================

print("\n" + "=" * 80)
print("PART 4: Calculate P('I like deep learning') using Chain Rule")
print("=" * 80)

sentence = "I like deep learning"
words = sentence.split()
words_with_tags = ['<START>'] + words + ['</END>']

print(f"Sentence: '{sentence}'")
print(f"Words with tags: {words_with_tags}")

# Laplace smoothing parameter (add-1 smoothing)
alpha = 1
vocabulary_size = len(set(corpus_tokens))
total_bigrams = len(bigrams_list)

print(f"\nUsing Laplace Smoothing (alpha = {alpha})")
print(f"Vocabulary size: {vocabulary_size}")
print(f"Total bigrams: {total_bigrams}")

# Calculate probability using chain rule
# P(I like deep learning) = P(I|<START>) × P(like|I) × P(deep|like) × P(learning|deep) × P(</END>|learning)

prob_components = []
overall_probability = 1.0

print("\n--- Probability Calculation ---")
print("Using: P(w1, w2, ..., wn) = P(w1|<START>) × P(w2|w1) × P(w3|w2) × ... × P(</END>|wn)")

for i in range(len(words_with_tags) - 1):
    w1 = words_with_tags[i]
    w2 = words_with_tags[i + 1]
    
    # Count occurrences
    if (w1, w2) in bigram_counts:
        count = bigram_counts[(w1, w2)]
    else:
        count = 0
    
    # Laplace smoothing
    numerator = count + alpha
    denominator = first_word_counts.get(w1, 0) + alpha * vocabulary_size
    
    if denominator == 0:
        prob = 0
    else:
        prob = numerator / denominator
    
    overall_probability *= prob
    prob_components.append((w1, w2, count, numerator, denominator, prob))
    
    print(f"P({w2}|{w1}) = ({count} + {alpha}) / ({first_word_counts.get(w1, 0)} + {alpha} × {vocabulary_size}) = {prob:.8f}")

print(f"\n{'=' * 60}")
print(f"Overall Probability = {' × '.join([f'{p:.8f}' for _, _, _, _, _, p in prob_components])}")
print(f"P(\"I like deep learning\") = {overall_probability:.10f}")
print(f"Log probability = {math.log(overall_probability) if overall_probability > 0 else 'undefined':.4f}")
print(f"{'=' * 60}")

# ====================================================================================
# PART 5: Analysis - Bigram vs Unigram Models (3 Marks)
# ====================================================================================

print("\n" + "=" * 80)
print("PART 5: Comparative Analysis - Bigram vs Unigram Models")
print("=" * 80)

# Create unigram model
unigrams_list = corpus_tokens
unigram_counts = Counter(unigrams_list)

print("\n1. UNIGRAM MODEL:")
print("-" * 60)
print(f"Total unigrams: {len(unigrams_list)}")
print(f"Unique unigrams: {len(unigram_counts)}")
print(f"\nTop 10 most common unigrams:")
for word, count in unigram_counts.most_common(10):
    prob = count / len(unigrams_list)
    print(f"  {word}: {count} (P={prob:.6f})")

# Calculate P(sentence) using unigram model
print(f"\n--- P('I like deep learning') using UNIGRAM model ---")
unigram_prob = 1.0
for word in words:
    if word in unigram_counts:
        count = unigram_counts[word]
    else:
        count = 0
    
    # With Laplace smoothing
    numerator = count + 1
    denominator = len(unigrams_list) + vocabulary_size
    prob = numerator / denominator
    unigram_prob *= prob
    print(f"P({word}) = {prob:.8f}")

print(f"\nP('I like deep learning') using unigrams = {unigram_prob:.10f}")

print("\n2. BIGRAM vs UNIGRAM COMPARISON:")
print("-" * 60)

print(f"""
BIGRAM MODEL ADVANTAGES:
✓ Captures local word dependencies and sequential patterns
✓ Models context with immediate preceding word
✓ Better at predicting next word based on previous word
✓ More accurate for short-range relationships
✓ Example: P(like|I) captures that "like" often follows "I"
✓ Example: P(deep|like) captures that "deep" often follows "like"

UNIGRAM MODEL ADVANTAGES:
✓ Simpler and faster computation
✓ Requires less training data
✓ More robust with sparse data
✓ Lower memory requirements
✓ Independent probability for each word

BIGRAM MODEL LIMITATIONS:
✗ Cannot capture long-range dependencies (e.g., subject-verb agreement beyond 1 word)
✗ Still affected by data sparsity (many bigrams appear 0-2 times)
✗ Struggles with long sentences - probabilities multiply, leading to very small values
✗ Requires more data than unigrams for good coverage
✗ Cannot model semantic relationships between distant words
✗ Example: In "The bank executives were surprised", bigram model can't capture 
  that "executives" depends on "bank", not just on preceding word
✗ Exponential growth of possible bigrams limits scalability

WHY BIGRAMS WORK BETTER THAN UNIGRAMS FOR LOCAL DEPENDENCIES:
• Bigrams condition on previous word, unigrams ignore all context
• Bigrams can distinguish: P(deep|like) vs P(deep|hate) - same word, different context
• Unigrams only know: P(deep) - no context at all
• This is crucial for sensible text generation and probability assignment

LONG SENTENCE PROBLEM (Brevity Penalty):
• For a 20-word sentence: P(sentence) = P(w1) × P(w2|w1) × ... × P(w20|w19)
• Each probability multiplied is < 1.0
• Product becomes exponentially smaller: 0.5^20 ≈ 9.5×10^-7
• Very difficult to compare sentences of different lengths fairly
• Solution: Use log probabilities or normalize by sentence length

DATA SPARSITY ISSUES:
• Bigram "movie masterpiece" might appear 0 times in training data
• Without smoothing: P(masterpiece|movie) = 0 (impossible!)
• With Laplace smoothing: P(masterpiece|movie) ≈ 1/(N + V²) (very small but non-zero)
• More complex ngrams (trigrams, 4-grams) suffer even more from sparsity

PRACTICAL IMPLICATIONS:
• Bigrams are good for: spell checking, word prediction, basic language tasks
• Need n-grams beyond bigrams for: machine translation, speech recognition, complex tasks
• Modern solution: Neural language models (RNNs, Transformers) overcome these limitations
  by learning distributed representations that capture both local and long-range dependencies
""")

print("=" * 80)
print("ASSIGNMENT COMPLETE")
print("=" * 80)
