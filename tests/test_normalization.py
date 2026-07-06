from app.model_service import normalize_text
from app.text_preprocessing import CAR_MODEL_TOKEN, normalize_for_model


def test_normalize_text_removes_control_characters():
    text, truncated = normalize_text("  Toyota\x00 Vios\n\nđi phố ổn  ")
    assert text == "Toyota Vios đi phố ổn"
    assert truncated is False


def test_normalize_text_truncates_long_input():
    text, truncated = normalize_text("x" * 2500)
    assert len(text) == 2000
    assert truncated is True


def test_normalize_for_model_replaces_known_car_model_names():
    assert (
        normalize_for_model("Mazda CX-5 chạy êm, nội thất đẹp")
        == f"{CAR_MODEL_TOKEN} chạy êm, nội thất đẹp"
    )
    assert (
        normalize_for_model("VF3 chạy êm, nội thất đẹp")
        == f"{CAR_MODEL_TOKEN} chạy êm, nội thất đẹp"
    )
