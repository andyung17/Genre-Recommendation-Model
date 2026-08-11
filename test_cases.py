from recommendation_engine import recommend_by_profile, recommend_similar_to_game

def test_profile_only():
    print("\n--- Mode 1: profile only, no anchor game ---")
    result = recommend_by_profile(
        min_release_bin=0,
        max_price=30,
        min_review_bin=2,
        require_windows=True,
        require_linux=False,
        selected_tags=["Early Access", "Multiplayer", "Co-op", "Open World", "Sandbox"]
    )
    print(result)
    return result

def test_similar_to_game():
    print("\n--- Mode 2: similar to anchor game ---")
    result = recommend_similar_to_game(
        appid=1097150,
        max_price=30,
        min_review_bin=2,
        require_windows=True,
        require_linux=False,
        selected_tags=["Multiplayer", "Party Game", "Battle Royale", "Family Friendly", "Massively Multiplayer"]
    )
    print(result)
    return result

if __name__ == "__main__":
    test_profile_only()
    test_similar_to_game()