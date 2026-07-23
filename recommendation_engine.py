import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import datetime

# import data
data = {
}
df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
vector_matrix = vectorizer.fit_transform(df['features'])

similarity_matrix = cosine_similarity(vector_matrix)


# -------------------------------------------
# rows
# appid	name	release_date	required_age	price	dlc_count	detailed_description	about_the_game	short_description	reviews	header_image	website	support_url	support_email	windows	mac	linux	metacritic_score	metacritic_url	achievements	recommendations	notes	supported_languages	full_audio_languages	packages	developers	publishers	categories	genres	screenshots	movies	user_score	score_rank	positive	negative	estimated_owners	average_playtime_forever	average_playtime_2weeks	median_playtime_forever	median_playtime_2weeks	discount	peak_ccu	tags	pct_pos_total	num_reviews_total	pct_pos_recent	num_reviews_recent

# feature list 
# release_date, price, windows, linux, tags, pct_pos_total, num_reviews_total => (appid, name)

# release date 
# [any, New releases, < 5 years, 10 + years]

# price
# [0-10, 10-20, 20-30, 30+]

# windows
# binary: [0,1]

# linux
# binary: [0,1]

# tags
# [.....]

# pct_pos_total
# [< 50, 50-69, 70-79, 80-94, 95+]
# -------------------------------------------

# last date for file
newest_date = datetime.datetime(2025, 3, 31)
def categorize_release_date(release_date, newest_date=datetime(2025, 3, 31)):
    if pd.isna(release_date):
        return "unknown"
    
    delta_days = (newest_date - release_date).days
    
    if delta_days <= 365:
        return 0 # "new_release"
    elif delta_days <= (365 * 5):
        return 1 # "mid_age"
    else:
        return 2 #"legacy"

# cost category
def categorize_cost(price):
    if pd.isna(price):
        return "unknown"
    
    if price <= 10:
        return 0 # "cheap"
    elif price <= 20:
        return 1 # "indie"
    elif price <= 30:
        return 2 # "AA"
    elif price >= 30:
        return 3 # "AAA"
    
# review reception
def categorize_review_reception(pct_pos_total):
    if pd.isna(pct_pos_total):
        return "unknown"
    
    if pct_pos_total <= 50:
        return 0 # "negative"
    elif pct_pos_total <= 69:
        return 1 # "mixed"
    elif pct_pos_total <= 79:
        return 2 # "mostly positive"
    elif pct_pos_total <= 94:
        return 3 # "very positive"
    elif pct_pos_total >= 95:
        return 4 # "overwhelmingly positive"

binary_features = df[['windows', 'linux']].values
