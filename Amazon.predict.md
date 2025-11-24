import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score


import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

df = pd.read_csv('Reviews.csv')
df.head()

df.describe()

for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")


missing_vals = df.isnull().sum()
print(missing_vals[missing_vals > 0])

if missing_vals.sum() > 0:
    print(f"Total missing values: {missing_vals.sum():,}")
    print(f"Missing value percentage: {(missing_vals.sum()/len(df))*100:.2f}%")
else:
    print("No missing values found!")


print("Rating Distribution:")
rating_dist = df['Score'].value_counts().sort_index()
print(rating_dist)
print(f"Most common: {rating_dist.idxmax()} stars ({rating_dist.max():,} reviews)")
print(f"Least common: {rating_dist.idxmin()} stars ({rating_dist.min():,} reviews)")



# %% 
# Visualization - EDA
import matplotlib.pyplot as plt
import seaborn as sns


%matplotlib inline

fig, axes = plt.subplots(2, 2, figsize=(16, 10))


rating_counts = df['Score'].value_counts().sort_index()
axes[0, 0].bar(rating_counts.index, rating_counts.values, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Score Distribution', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Score (Stars)', fontsize=12)
axes[0, 0].set_ylabel('Number of Reviews', fontsize=12)
axes[0, 0].grid(axis='y', alpha=0.3)


missing_data = df.isnull().sum()
axes[0, 1].barh(missing_data.index, missing_data.values, color='coral', edgecolor='black')
axes[0, 1].set_title('Missing Values', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Number of Missing Values', fontsize=12)
axes[0, 1].grid(axis='x', alpha=0.3)


text_lengths = df['Text'].dropna().str.len()
axes[1, 0].hist(text_lengths, bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
axes[1, 0].set_title('Review Length Distribution', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Character Count', fontsize=12)
axes[1, 0].set_ylabel('Frequency', fontsize=12)
axes[1, 0].axvline(text_lengths.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {text_lengths.mean():.0f}')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)


axes[1, 1].pie(rating_counts.values, labels=rating_counts.index, autopct='%1.1f%%', 
               startangle=90, colors=sns.color_palette("husl", len(rating_counts)))
axes[1, 1].set_title('Score Percentage Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('01_eda_analysis.png', dpi=300, bbox_inches='tight')
plt.show()  

print("\nEDA visualization saved as '01_eda_analysis.png'!")


df_clean = df.dropna(subset=['Text', 'Score']).copy()
print(f"After cleaning: {len(df_clean):,} rows")
print(f"Removed rows: {len(df) - len(df_clean):,}")


duplicates = df_clean.duplicated(subset=['Text']).sum()
duplicates.sum()


if duplicates > 0:
    df_clean = df_clean.drop_duplicates(subset=['Text'])
    print(f"New row count: {len(df_clean):,}")

def rating_to_sentiment(rating):
    if rating <= 2:
        return 0  # Negative
    elif rating >= 4:
        return 1  # Positive
    else:
        return 2  # Neutral

df_clean['sentiment'] = df_clean['Score'].apply(rating_to_sentiment)

print("\nSentiment Distribution (including Neutral):")
print(df_clean['sentiment'].value_counts())


df_final = df_clean[df_clean['sentiment'] != 2].copy()

print(f"\nNeutral reviews removed")
print(f"Final dataset size: {len(df_final):,} rows")


sentiment_counts = df_final['sentiment'].value_counts()


def clean_text_simple(text):
    
    if pd.isna(text):
        return ''
    
    
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    
    return text

df_final['cleaned_text'] = df_final['Text'].apply(clean_text_simple)


df_final['text_length'] = df_final['cleaned_text'].apply(len)
df_final['word_count'] = df_final['cleaned_text'].apply(lambda x: len(x.split()))
df_final['avg_word_length'] = df_final['cleaned_text'].apply(
    lambda x: np.mean([len(word) for word in x.split()]) if len(x.split()) > 0 else 0
)


feature_stats = df_final[['text_length', 'word_count', 'avg_word_length', 'sentiment']].groupby('sentiment').agg(['mean', 'median', 'std'])
feature_stats


X = df_final['cleaned_text']
y = df_final['sentiment']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Data split completed:")
print(f"Training set: {len(X_train):,} samples")
print(f"Test set: {len(X_test):,} samples")
print(f"\nTraining set ratio: {len(X_train)/len(df_final)*100:.1f}%")
print(f"Test set ratio: {len(X_test)/len(df_final)*100:.1f}%")


print("\n Class Distribution:")
print("\nTraining Set:")
print(y_train.value_counts())
print("\nTest Set:")
print(y_test.value_counts())


tfidf = TfidfVectorizer(
    max_features=5000,      
    ngram_range=(1, 2),     
    min_df=2,               
    max_df=0.95             
)


print("\nFitting TF-IDF vectorizer on training data...")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"✓ TF-IDF vectorization completed!")
print(f"\nMatrix Shape:")
print(f"Training: {X_train_tfidf.shape}")
print(f"Test: {X_test_tfidf.shape}")
print(f"\n  Features (vocabulary size): {len(tfidf.vocabulary_):,}")


feature_names = tfidf.get_feature_names_out()
print(f"\nSample Features (first 20):")
print(feature_names[:20])


print("\nTraining Logistic Regression model...")
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    C=1.0,
    solver='lbfgs'
)

lr_model.fit(X_train_tfidf, y_train)
print("Model training completed!")


lr_pred = lr_model.predict(X_test_tfidf)
lr_pred_proba = lr_model.predict_proba(X_test_tfidf)


lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

print(f"\nLogistic Regression Results:")
print(f"Accuracy:  {lr_accuracy*100:.2f}%")
print(f"Precision: {lr_precision*100:.2f}%")
print(f"Recall:    {lr_recall*100:.2f}%")
print(f"F1-Score:  {lr_f1*100:.2f}%")





