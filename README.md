# Genre-Recommendation-Model

A data-driven game recommendation engine built using historical gaming datasets **(March, 2024)**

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

## Input Format

The recommendation engine expects a JSON input structured as follows:

```json
{
  "data": {
    "app_id": 0,
    "name": "string",
    "max_price": 0.0,
    "min_review": 0,
    "require_windows": true,
    "require_linux": false,
    "tags": ["tag1", "tag2"]
  }
}
```

## Sample Output

```      appid                          name
15   553850                 HELLDIVERS™ 2
21   945360                      Among Us
43   960090                   Bloons TD 6
44  1172620  Sea of Thieves: 2024 Edition
92  1426210                  It Takes Two
```