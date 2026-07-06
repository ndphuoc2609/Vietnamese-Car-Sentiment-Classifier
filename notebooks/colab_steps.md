# Colab Training Steps

Use this when the local machine does not have a ready Python environment.

```bash
!git clone <YOUR_REPOSITORY_URL>
%cd <YOUR_REPOSITORY_FOLDER>
!pip install -r requirements.txt
!python scripts/generate_mock_data.py --n 900 --output data/vi_car_sentiment_mock.csv
!python scripts/train.py --data data/vi_car_sentiment_mock.csv
```

Download these files after training if you want to run the API elsewhere:

- `models/sentiment_pipeline.joblib`
- `models/metrics.json`

For a stronger GPU-based extension, fine-tune a Vietnamese transformer such as
PhoBERT/ViSoBERT on the same CSV and keep the same `/predict` response contract.
