"""Stateの最小限の動作確認。実APIを叩かないスモーク用。"""

from travel_planner.state import TravelState


def test_state_is_typed_dict():
    s: TravelState = {
        "user_intent": "test",
        "trip_context": {"trip_type": "family"},
        "past_trips": [],
        "replan_count": 0,
    }
    assert s["user_intent"] == "test"
    assert s["trip_context"]["trip_type"] == "family"
