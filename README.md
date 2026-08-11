# Game-Recommendation-Model

A data-driven game recommendation engine built using historical gaming datasets **(March, 2024)**

## Setup & Installation

### 1. Install Dependencies

It is recommended to use a virtual environment. Install the required packages using:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
chmod +x setup_data.sh
./setup_data.sh
```

*(Note: If you use `pip-compile`, run `pip install -r requirements.txt` instead).*

### 2. Launch the Server

Start the Flask application by running:

```bash
python3 recommendation_engine.py
```

### 3. Access the API

The server runs locally by default. You can access it at:

* **Base URL:** `http://127.0.0.1:5000` or `http://localhost:5000`

## Core Functions

### 1. `recommend_similar_to_game`

Finds the top 5 most similar games based on an existing game's feature vector (using Nearest Neighbors) and applies post-filtering on the candidate set.

**Signature:**

```python
recommend_similar_to_game(
    appid, 
    min_release_bin=None, 
    max_price=None, 
    min_review_bin=None, 
    require_windows=False, 
    require_linux=False, 
    selected_tags=None, 
    top_n=5
)
```

### 2. `recommend_by_profile`

**Signature:**

```python
recommend_by_profile(
    min_release_bin=None, 
    max_price=None, 
    min_review_bin=None, 
    require_windows=False, 
    require_linux=False, 
    selected_tags=None, 
    top_n=5
)
```

## API Endpoints

### Get Recommend Similar to Game

Gather game recommendations adjacent to provided game

* **URL:** `/recommend_similar_to_game`
* **Method:** `GET`

#### Query Parameters

* `appid` (integer, required) - The unique Steam AppID of the base game (e.g., `1097150`).
* `min_release_bin` (integer, optional) - Minimum release date recency bucket score.
* `max_price` (integer, optional) - Maximum price limit for recommendations.
* `min_review_bin` (integer, optional) - Minimum review score rating bucket.
* `require_windows` (boolean, optional) - Filter for Windows compatibility (`True`/`False`).
* `require_linux` (boolean, optional) - Filter for Linux compatibility (`True`/`False`).
* `selected_tags` (string, optional) - Comma-separated list of game tags to match.

#### Example Request

```bash
curl -X GET "http://127.0.0" \
  -H "Accept: application/json"
```

#### Example Response (200 OK)

```json
[
    {
        "appid": 553850,
        "name": "HELLDIVERS™ 2"
    },
    {
        "appid": 945360,
        "name": "Among Us"
    },
    {
        "appid": 960090,
        "name": "Bloons TD 6"
    },
    {
        "appid": 1172620,
        "name": "Sea of Thieves: 2024 Edition"
    },
    {
        "appid": 1426210,
        "name": "It Takes Two"
    }
]
```

### Get Game Recommendations by Profile

Gather game recommendations based on filters only with no need for app id

* **URL:** `/recommend_by_profile`
* **Method:** `GET`

#### Query Parameters

* `min_release_bin` (integer, optional) - Minimum release date recency bucket score.
* `max_price` (integer, optional) - Maximum price limit for recommendations.
* `min_review_bin` (integer, optional) - Minimum review score rating bucket.
* `require_windows` (boolean, optional) - Filter for Windows compatibility (`True`/`False`).
* `require_linux` (boolean, optional) - Filter for Linux compatibility (`True`/`False`).
* `selected_tags` (string, optional) - Comma-separated list of game tags to match.

#### Example Request

```bash
curl -X GET "http://127.0.0" \
  -H "Accept: application/json"
```

#### Example Response (200 OK)

```json
[
    {
        "appid": 1432860,
        "name": "Sun Haven",
        "distance": 1206.3195885303
    },
    {
        "appid": 413150,
        "name": "Stardew Valley",
        "distance": 19755.6060833161
    }
]
```

## Limitations

* **Temporal scope** — Built on a March 2024 snapshot, so games released afterward aren't in the recommendation pool.
* **Third-party data dependency** — Metadata and tags come from the SteamSpy API; titles without native tag support are excluded from the model.
* **Partial dataset coverage** — Covers ~89,000 titles, roughly 74% of Steam's estimated 120,000 games.
* **Cold-start gap** — New or low-visibility games without enough reviews or SteamSpy data won't surface in recommendations, even if they'd otherwise be a good fit.
* **Stale pricing snapshots** — Prices reflect a single point-in-time scrape; games captured during free weekends, demos, or short-term promotions may show $0 or discounted prices that no longer reflect current storefront pricing.

## Roadmap
* [x] Filter weighting adjustments
  * ~~[ ] cheaper > expensive~~
  * [x] min_review_bin : prefer higher rated games
