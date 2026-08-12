import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from datetime import datetime

from flasgger import Swagger, swag_from
from flask import Flask
from flask import Response, request
from flask_cors import CORS
import ast

app = Flask(__name__)
CORS(app)
app.config['SWAGGER'] = {
    'title': 'Game Recommendation API',
    'uiversion': 3,
}
swagger_config = {
    "headers": [],
    "specs": [{"endpoint": 'apispec', "route": '/apispec.json'}],
    "static_url_path": "/flasgger_static",
    "swagger_ui": True,
    "specs_route": "/apidocs/"
}
Swagger(app, config=swagger_config)
df = pd.read_csv("data/games.csv")

# feature list used: appid, name, release_date, price, windows, linux, tags, pct_pos_total, num_reviews_total
# release_date bins: [any, new, <5yrs, 10+yrs]
# price bins: [0-10, 10-20, 20-30, 30+]
# windows/linux: binary
# pct_pos_total bins: [<50, 50-69, 70-79, 80-94, 95+]

def parse_tags(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            parsed = ast.literal_eval(x)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, SyntaxError):
            return {}
    return {}

def has_any_tag(tag_dict, selected_tags):
    return any(tag in tag_dict for tag in selected_tags)

def has_min_tag_count(tag_dict, selected_tags, min_count=4):
    matches = sum(1 for tag in selected_tags if tag in tag_dict)
    return matches >= min_count

def categorize_release_date(release_date, newest_date=datetime(2025, 3, 31)):
    if pd.isna(release_date):
        return 4
    delta_days = (newest_date - release_date).days
    if delta_days <= 365:
        return 0  # new_release
    elif delta_days <= (365 * 5):
        return 1  # mid_age
    else:
        return 2  # legacy

def categorize_cost(price):
    if pd.isna(price):
        return 4
    if price <= 10:
        return 0  # cheap
    elif price <= 20:
        return 1  # indie
    elif price <= 30:
        return 2  # AA
    else:
        return 3  # AAA

def categorize_review_reception(pct_pos_total):
    if pd.isna(pct_pos_total):
        return -1
    if pct_pos_total <= 50:
        return 0  # negative
    elif pct_pos_total <= 69:
        return 1  # mixed
    elif pct_pos_total <= 79:
        return 2  # mostly positive
    elif pct_pos_total <= 94:
        return 3  # very positive
    else:
        return 4  # overwhelmingly positive

def apply_filters(df, min_release_bin=None, max_price=None, min_review_bin=None,
                   require_windows=False, require_linux=False):
    filtered = df.copy()

    if min_release_bin is not None:
        filtered = filtered[filtered['release_bin'] <= min_release_bin]

    if max_price is not None and max_price < 30: # only filter if max_price is less than 30
        filtered = filtered[filtered['price'] <= max_price]

    if min_review_bin is not None:
        filtered = filtered[filtered['review_bin'] >= min_review_bin]
    if require_windows:
        filtered = filtered[filtered['windows'] == 1]
    if require_linux:
        filtered = filtered[filtered['linux'] == 1]

    return filtered

def get_query_idx(meta, appid=None, name=None):
    if appid is not None:
        matches = meta[meta['appid'] == appid]
    elif name is not None:
        matches = meta[meta['name'] == name]
    else:
        raise ValueError("Provide either appid or name")
    if matches.empty:
        raise ValueError(f"No game found for appid={appid}, name={name}")
    return matches.index[0]

def build_query_vector(min_release_bin, min_price, min_review_bin,
                        require_windows, require_linux, selected_tags,
                        dv, svd, numeric_scaler, tag_scaler, sqrt_weights):
    release_val = min_release_bin if min_release_bin is not None else 1
    cost_val = categorize_cost(min_price) if min_price is not None else 1
    review_val = 4
    windows_val = 1 if require_windows else 0
    linux_val = 1 if require_linux else 0

    numeric_part = np.array([[release_val, cost_val, review_val, windows_val, linux_val]])

    numeric_scaled = numeric_scaler.transform(numeric_part)

    synthetic_tag_dict = {tag: 1 for tag in (selected_tags or [])}
    tag_vec = dv.transform([synthetic_tag_dict])
    tag_reduced_vec = svd.transform(tag_vec)

    tag_scaled = tag_scaler.transform(tag_reduced_vec)

    combined = np.hstack([numeric_scaled, tag_scaled])

    weighted = combined[0] * sqrt_weights 

    return weighted


# Cleaning up features
newest_date = datetime(2025, 3, 31)
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

df = df[['appid', 'name', 'header_image', 'metacritic_score', 'release_date', 'price', 'windows', 'linux',
         'tags', 'pct_pos_total', 'num_reviews_total']]

df['tags'] = df['tags'].apply(parse_tags)
df['release_bin'] = df['release_date'].apply(categorize_release_date)
df['cost_bin'] = df['price'].apply(categorize_cost)
df['review_bin'] = df['pct_pos_total'].apply(categorize_review_reception)

meta = df[['appid', 'name', 'header_image', 'metacritic_score']].reset_index(drop=True)

dv = DictVectorizer(sparse=True)
tag_matrix = dv.fit_transform(df['tags'])
svd = TruncatedSVD(n_components=30, random_state=42)
tag_reduced = svd.fit_transform(tag_matrix)
ALL_TAGS = sorted(dv.feature_names_) if hasattr(dv, 'feature_names_') else sorted(dv.get_feature_names_out())

numeric_array = df[['release_bin', 'cost_bin', 'review_bin', 'windows', 'linux']].to_numpy(dtype=np.float64)
numeric_scaler = StandardScaler()
numeric_scaled = numeric_scaler.fit_transform(numeric_array)

tag_scaler = StandardScaler()
tag_scaled = tag_scaler.fit_transform(tag_reduced)

weights = np.array([
    1.0,   # release_bin
    1.0,   # cost_bin
    3.0,   # review_bin -- weighted higher
    1.0,   # windows
    1.0,   # linux
] + [1.0] * 30)
sqrt_weights = np.sqrt(weights)

final_features = np.hstack([numeric_scaled, tag_scaled])
final_features_weighted = final_features * sqrt_weights

sqrt_weights = np.sqrt(weights)

nn = NearestNeighbors(algorithm='auto')
nn.fit(final_features_weighted)


# based on a game, find similar games
def recommend_similar_to_game(appid, min_release_bin=None, max_price=None,
                               min_review_bin=None, require_windows=False,
                               require_linux=False, selected_tags=None, top_n=10):
    query_idx = get_query_idx(meta, appid=appid)
    distances, indices = nn.kneighbors(final_features_weighted[query_idx].reshape(1, -1), n_neighbors=200)

    candidate_appids = meta.iloc[indices[0][1:]]['appid']
    candidates_df = df[df['appid'].isin(candidate_appids)]

    filtered = apply_filters(
        candidates_df,
        min_release_bin=min_release_bin,
        max_price=max_price,
        min_review_bin=min_review_bin,
        require_windows=require_windows,
        require_linux=require_linux
    )

    if selected_tags:
        filtered = filtered[filtered['tags'].apply(lambda d: has_any_tag(d, selected_tags))]

        # filtered = filtered[filtered['tags'].apply(lambda d: has_min_tag_count(d, selected_tags, min_count=2))]

    return filtered[['appid', 'name', 'header_image', 'metacritic_score']].head(top_n)


# based on tags and filters (history), find games that match the profile
def recommend_by_profile(min_release_bin=None, max_price=None, min_review_bin=None,
                          require_windows=False, require_linux=False,
                          selected_tags=None, top_n=10):
    filtered = df.copy()
    filtered['_orig_idx'] = filtered.index

    filtered = apply_filters(
        filtered,
        min_release_bin=min_release_bin,
        max_price=max_price,
        min_review_bin=min_review_bin,
        require_windows=require_windows,
        require_linux=require_linux
    )
    if selected_tags:
        # match 4 req tags
        filtered = filtered[filtered['tags'].apply(lambda d: has_min_tag_count(d, selected_tags, min_count=4))]

    if filtered.empty:
        return filtered[['appid', 'name', 'distances']]

    query_vector = build_query_vector(
        min_release_bin, max_price, min_review_bin,
        require_windows, require_linux, selected_tags, dv, svd,
        numeric_scaler, tag_scaler, sqrt_weights
    )

    surviving_indices = filtered['_orig_idx'].values
    surviving_features = final_features_weighted[surviving_indices]
    distances = np.linalg.norm(surviving_features - query_vector, axis=1)
    filtered = filtered.assign(distance=distances)

    return filtered.sort_values('distance')[['appid', 'name', 'distance', 'header_image', 'metacritic_score']].head(top_n)

def is_it_true(value):
  return value.lower() == 'true'

RECOMMEND_BY_PROFILE_SPEC = {
    'parameters': [
        {
            'name': 'min_release_bin',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                '0 = new release (within 1 year), 1 = mid-age (1-5 years), 2 = legacy (5+ years), '
                '4 = unknown release date. Example: 1 includes new AND mid-age games.'
            )
        },
        {
            'name': 'max_price',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                'Maximum price in dollars (not a bin — this is a raw price cutoff applied directly, '
                'e.g. max_price=10 keeps games priced $10 or less). '
                'Note: filter only applies if max_price < 30; values of 30+ are treated as "no price limit."'
            )
        },
        {
            'name': 'min_review_bin',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                'Minimum review reception bin — filters to games with review_bin >= this value. '
                '0 = negative (<=50% positive), 1 = mixed (51-69%), 2 = mostly positive (70-79%), '
                '3 = very positive (80-94%), 4 = overwhelmingly positive (95%+). '
            )
        },
        {
            'name': 'require_windows', 'in': 'query', 'type': 'boolean', 'required': False
        },
        {
            'name': 'require_linux', 'in': 'query', 'type': 'boolean', 'required': False
        },
        {
            'name': 'selected_tags',
            'in': 'query',
            'type': 'array',
            'items': {
                'type': 'string'
            },
            'collectionFormat': 'csv',
            'required': True,
            'description': (
                'Tag assignments for the game. The API will return games that have at least 4 of the selected tags. '
            )
        },
    ],
    'responses': {
        200: {'description': 'List of recommended games'}
    }
}

@app.route("/recommend_by_profile", methods=["GET"])
@swag_from(RECOMMEND_BY_PROFILE_SPEC)
def recommend_by_profile_endpoint():
    min_release_bin = request.args.get("min_release_bin", type=int)
    max_price = request.args.get("max_price", type=int)
    min_review_bin = request.args.get("min_review_bin", type=int)
    require_windows = request.args.get("require_windows", default=True, type=is_it_true)
    require_linux = request.args.get("require_linux", default=False, type=is_it_true)
    raw_tags = request.args.get("selected_tags", default=None, type=str)
    selected_tags = raw_tags.split(",") if raw_tags else []

    recommendations = recommend_by_profile(
        min_release_bin=min_release_bin,
        max_price=max_price,
        min_review_bin=min_review_bin,
        require_windows=require_windows,
        require_linux=require_linux,
        selected_tags=selected_tags
    )

    json_data = recommendations.to_json(orient="records")
    return Response(json_data, mimetype="application/json")

RECOMMEND_SIMILAR_TO_GAME_SPEC = {
    'parameters': [
        {
            'name': 'appid',
            'in': 'query',
            'type': 'integer',
            'required': True,
            'description': (
                'The Steam appid of the game to find similar games for. '
            )
        },
        {
            'name': 'min_release_bin',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                '0 = new release (within 1 year), 1 = mid-age (1-5 years), 2 = legacy (5+ years), '
                '4 = unknown release date. Example: 1 includes new AND mid-age games.'
            )
        },
        {
            'name': 'max_price',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                'Maximum price in dollars (not a bin — this is a raw price cutoff applied directly, '
                'e.g. max_price=10 keeps games priced $10 or less). '
                'Note: filter only applies if max_price < 30; values of 30+ are treated as "no price limit."'
            )
        },
        {
            'name': 'min_review_bin',
            'in': 'query',
            'type': 'integer',
            'required': False,
            'description': (
                'Minimum review reception bin — filters to games with review_bin >= this value. '
                '0 = negative (<=50% positive), 1 = mixed (51-69%), 2 = mostly positive (70-79%), '
                '3 = very positive (80-94%), 4 = overwhelmingly positive (95%+). '
            )
        },
        {
            'name': 'require_windows', 'in': 'query', 'type': 'boolean', 'required': False
        },
        {
            'name': 'require_linux', 'in': 'query', 'type': 'boolean', 'required': False
        },
        {
            'name': 'selected_tags',
            'in': 'query',
            'type': 'array',
            'items': {
                'type': 'string'
            },
            'collectionFormat': 'csv',
            'required': True,
            'description': (
                'Tag assignments for the game. The API will return games that have at least 4 of the selected tags. '
            )
        },
    ],
    'responses': {
        200: {'description': 'List of recommended games'}
    }
}

@app.route("/recommend_similar_to_game", methods=["GET"])
@swag_from(RECOMMEND_SIMILAR_TO_GAME_SPEC)
def recommend_similar_to_game_endpoint():
    appid = request.args.get("appid", type=int)
    min_release_bin = request.args.get("min_release_bin", type=int)
    max_price = request.args.get("max_price", type=int)
    min_review_bin = request.args.get("min_review_bin", type=int)
    require_windows = request.args.get("require_windows", default=True, type=is_it_true)
    require_linux = request.args.get("require_linux", default=False, type=is_it_true)
    raw_tags = request.args.get("selected_tags", default=None, type=str)
    selected_tags = raw_tags.split(",") if raw_tags else []

    recommendations = recommend_similar_to_game(
        appid=appid,
        min_release_bin=min_release_bin,
        max_price=max_price,
        min_review_bin=min_review_bin,
        require_windows=require_windows,
        require_linux=require_linux,
        selected_tags=selected_tags
    )

    json_data = recommendations.to_json(orient="records")
    return Response(json_data, mimetype="application/json")

if __name__ == "__main__":
    app.run() 

