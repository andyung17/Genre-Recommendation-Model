import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# import data
data = {
}
df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
vector_matrix = vectorizer.fit_transform(df['features'])

similarity_matrix = cosine_similarity(vector_matrix)