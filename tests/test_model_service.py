from app.model_service import SentimentService


class FakeModel:
    classes_ = ["negative", "neutral", "positive"]

    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.seen_texts = []

    def predict_proba(self, texts):
        self.seen_texts = texts
        return [self.probabilities]


def make_service(probabilities):
    service = SentimentService()
    service._model = FakeModel(probabilities)  # noqa: SLF001
    return service


def test_predict_falls_back_to_neutral_when_confidence_is_low():
    result = make_service([0.37, 0.32, 0.31]).predict("honda")

    assert result["label"] == "neutral"
    assert result["confidence"] == 0.32
    assert result["scores"]["negative"] == 0.37


def test_predict_keeps_model_label_when_confidence_is_high():
    result = make_service([0.1, 0.2, 0.7]).predict("xe nay chay em")

    assert result["label"] == "positive"
    assert result["confidence"] == 0.7


def test_predict_normalizes_car_model_name_before_calling_model():
    service = make_service([0.1, 0.2, 0.7])

    service.predict("Mazda CX-5 chạy êm")

    assert service._model.seen_texts == ["car_model chạy êm"]  # noqa: SLF001
