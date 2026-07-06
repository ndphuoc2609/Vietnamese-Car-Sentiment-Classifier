# Vietnamese Car Sentiment Classifier

Project này dựng một REST API nhỏ để phân loại cảm xúc bình luận tiếng Việt về
xe ô tô thành 3 nhãn:

- `positive`
- `negative`
- `neutral`

API dùng FastAPI, model baseline là `TF-IDF char n-gram + LogisticRegression`.
Cách này đủ nhẹ để chạy local hoặc Colab CPU, đồng thời vẫn có `predict_proba`
để trả thêm confidence score.

## Cấu trúc

```text
app/
  main.py                 FastAPI app, demo web, endpoint /predict
  model_service.py        Load model, chuẩn hóa input, predict
  text_preprocessing.py   Normalize text và tên mẫu xe
  logging_config.py       Cấu hình log cho API, training, system
  schemas.py              Request/response schema
  templates/index.html    Trang demo đơn giản
data/
  vi_car_sentiment_mock.csv  Dataset mock để train
  real_eval.csv              Một vài câu thật/ngắn để thử nhanh
scripts/
  generate_mock_data.py   Sinh lại dataset mock
  train.py                Train, evaluate, lưu model và metrics
models/
  sentiment_pipeline.joblib
  metrics.json
notebooks/
  colab_steps.md          Các bước chạy trên Colab
tests/
  test_logging_config.py
  test_main.py
  test_model_service.py
  test_normalization.py
```

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nếu đang dùng sẵn một virtual environment khác thì chỉ cần activate môi trường đó
rồi chạy `pip install -r requirements.txt`.

## Dữ liệu

File train chính là `data/vi_car_sentiment_mock.csv`, gồm 900 dòng và 3 cột:
`id`, `text`, `label`.

Phân bố hiện tại:

- 300 dòng `positive`
- 300 dòng `negative`
- 300 dòng `neutral`

Dữ liệu được sinh từ các nhóm mẫu câu về khen, chê, hỏi thông tin, so sánh xe,
bối cảnh sử dụng và các câu ngắn/dài khác nhau. Vì đây là mock data nên nhãn khá
rõ ràng; kết quả validation cao không nên hiểu là model đã tốt trên dữ liệu mạng
xã hội thật.

Sinh lại dataset:

```bash
python scripts/generate_mock_data.py --n 900 --seed 42 --output data/vi_car_sentiment_mock.csv
```

File `data/real_eval.csv` chỉ là tập nhỏ để thử cảm giác model với vài câu gần
thực tế hơn; file này không được dùng trong lệnh train mặc định.

## Train Model

```bash
python scripts/train.py --data data/vi_car_sentiment_mock.csv
```

Sau khi train, script tạo/cập nhật:

- `models/sentiment_pipeline.joblib`
- `models/metrics.json`
- `logs/train_results.log`
- `logs/system.log`

Pipeline hiện tại:

```text
normalize text -> normalize car model name -> TF-IDF char n-gram -> LogisticRegression
```

Tên mẫu xe quen thuộc được chuẩn hóa thành token `car_model`. Ví dụ:

```text
Mazda CX-5 chạy êm  ->  car_model chạy êm
VF3 chạy êm         ->  car_model chạy êm
```

Mục đích là giảm việc model học lệch theo tên xe, để tập trung hơn vào từ/cụm từ
thể hiện cảm xúc.

Metric được lưu gồm `accuracy`, `macro_f1`, `classification_report` và
`confusion_matrix`. Kết quả hiện tại trên split 80/20:

```text
Train size: 720
Validation size: 180
Accuracy: 1.0000
Macro F1: 1.0000
```

Con số này cao vì train/validation cùng đến từ bộ mock data có pattern rõ. Khi có
dữ liệu thật hơn, nên đánh giá lại với câu viết tắt, sai chính tả, mỉa mai, hoặc
câu vừa khen vừa chê.

## Chạy API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Predict:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Mazda CX-5 chạy cao tốc ổn định, cách âm tốt hơn mình nghĩ."}'
```

Response mẫu:

```json
{
  "label": "positive",
  "confidence": 0.669012,
  "scores": {
    "negative": 0.229643,
    "neutral": 0.101345,
    "positive": 0.669012
  },
  "truncated": false
}
```

Trang demo web nằm tại:

```text
http://127.0.0.1:8000/
```

## Edge Cases Đã Xử Lý

API có xử lý một số trường hợp dễ gây lỗi:

- Text rỗng hoặc toàn khoảng trắng: trả `400`.
- Ký tự điều khiển như `\x00`: được thay bằng khoảng trắng rồi normalize lại.
- Text quá dài: cắt theo `MAX_TEXT_CHARS`, mặc định `2000`, và trả
  `truncated: true`.
- Model chưa tồn tại: trả `503` và báo cần train trước.
- Confidence thấp hơn `MIN_CONFIDENCE`, mặc định `0.4`: fallback về nhãn
  `neutral`.

Các phần này có test trong `tests/test_normalization.py`,
`tests/test_model_service.py` và `tests/test_main.py`.

## Logging

Log mặc định nằm trong thư mục `logs/`:

- `api_calls.log`: method, path, status code, duration, client.
- `train_results.log`: dataset, seed, train/validation size, accuracy, macro F1,
  đường dẫn model và metrics.
- `system.log`: trạng thái train, lỗi input, lỗi model hoặc lỗi hệ thống.

Có thể đổi thư mục log:

```bash
LOG_DIR=/tmp/car-sentiment-logs python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
python scripts/train.py --data data/vi_car_sentiment_mock.csv --log-dir /tmp/car-sentiment-logs
```

## Test

```bash
pytest -q
```

Các test hiện có kiểm tra normalize text, service predict/fallback, FastAPI
handler, middleware logging và cấu hình log file.

## Chạy Trên Colab

Nếu local khó cài môi trường, có thể làm theo file `notebooks/colab_steps.md`:

```bash
!git clone <YOUR_REPOSITORY_URL>
%cd <YOUR_REPOSITORY_FOLDER>
!pip install -r requirements.txt
!python scripts/generate_mock_data.py --n 900 --output data/vi_car_sentiment_mock.csv
!python scripts/train.py --data data/vi_car_sentiment_mock.csv
```

Sau khi train trên Colab, cần tải về:

- `models/sentiment_pipeline.joblib`
- `models/metrics.json`

## Hướng Nâng Cấp

Khi có nhiều dữ liệu thật hơn, có thể:

- Bổ sung review thật từ hội nhóm, bình luận mạng xã hội hoặc form khảo sát.
- Thêm các câu khó: mỉa mai, vừa khen vừa chê, viết tắt, sai chính tả.
- Tạo một tập eval thật tách riêng khỏi mock data.
- Fine-tune PhoBERT hoặc ViSoBERT nếu cần model mạnh hơn.
- Giữ nguyên contract `/predict` để thay model mà không phải đổi client.
