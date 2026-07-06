"""Generate mock Vietnamese car sentiment data.

The generator is deterministic by default so reviewers can reproduce the
dataset exactly, while still getting varied sentence length, style, brands,
and product aspects.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path


LABELS = ("positive", "negative", "neutral")

MODELS = [
    "Toyota Vios",
    "Toyota Corolla Cross",
    "Honda City",
    "Honda CR-V",
    "Mazda CX-5",
    "Mazda 3",
    "Hyundai Accent",
    "Hyundai Tucson",
    "Kia Seltos",
    "Kia Carnival",
    "Ford Ranger",
    "Ford Everest",
    "Mitsubishi Xpander",
    "Mitsubishi Outlander",
    "VinFast VF 5",
    "VinFast VF 6",
    "VinFast VF 8",
    "Peugeot 3008",
    "Nissan Kicks",
    "Suzuki XL7",
]

RIVALS = [
    "Honda City",
    "Toyota Vios",
    "Mazda CX-5",
    "Hyundai Tucson",
    "Kia Seltos",
    "Ford Everest",
    "Mitsubishi Xpander",
    "VinFast VF 6",
    "Nissan Kicks",
    "Suzuki XL7",
]

POS_ASPECTS = [
    "cách âm tốt hơn mình nghĩ",
    "vô-lăng nhẹ, đi phố rất nhàn",
    "động cơ phản hồi mượt",
    "hộp số sang số êm",
    "mức tiêu hao nhiên liệu khá tiết kiệm",
    "nội thất hoàn thiện chắc tay",
    "hàng ghế sau rộng rãi",
    "camera và cảm biến hỗ trợ lái rất hữu ích",
    "đi cao tốc ổn định",
    "chi phí bảo dưỡng dễ chịu",
    "thiết kế ngoại thất nhìn hiện đại",
    "đèn pha sáng và tự động khá thông minh",
    "treo xử lý ổ gà mềm",
    "màn hình giải trí dễ dùng",
    "phanh tự tin, không bị hụt",
]

NEG_ASPECTS = [
    "cách âm gầm còn ồn",
    "vô-lăng hơi nhẹ khi chạy nhanh",
    "động cơ tăng tốc khá ì",
    "hộp số có lúc giật nhẹ",
    "mức tiêu hao nhiên liệu cao hơn kỳ vọng",
    "nội thất nhiều nhựa cứng",
    "hàng ghế sau hơi đứng lưng",
    "camera lùi mờ vào buổi tối",
    "đi cao tốc vẫn bị bồng bềnh",
    "chi phí phụ tùng chưa dễ chịu",
    "thiết kế đầu xe nhìn chưa cân đối",
    "đèn pha halogen hơi yếu",
    "treo sau dằn khi qua gờ",
    "màn hình giải trí phản hồi chậm",
    "phanh đầu hành trình chưa thật tự tin",
]

NEU_ASPECTS = [
    "giá lăn bánh tại Hà Nội",
    "chính sách bảo hành pin",
    "chi phí bảo dưỡng mốc 20.000 km",
    "thời gian chờ nhận xe",
    "màu xe có sẵn ở đại lý",
    "bản tiêu chuẩn và bản cao cấp",
    "khoảng sáng gầm",
    "dung tích cốp",
    "gói hỗ trợ trả góp",
    "lịch lái thử cuối tuần",
    "khuyến mãi tháng này",
    "khả năng lắp ghế trẻ em",
    "thông số tiêu hao trong đô thị",
    "kích thước mâm lốp",
    "phí bảo hiểm thân vỏ năm đầu",
]

CONTEXTS = [
    "đi làm hằng ngày",
    "chạy dịch vụ gia đình",
    "đưa đón con đi học",
    "đi đường đèo cuối tuần",
    "di chuyển trong nội đô giờ cao điểm",
    "chạy cao tốc khoảng 120 km",
    "về quê dịp lễ",
    "chở đủ 5 người lớn",
    "đi mưa lớn",
    "leo hầm chung cư",
    "đỗ xe trong phố nhỏ",
    "chạy đường hỗn hợp",
]

EXTRAS_POS = [
    "Tầm giá này mình thấy rất đáng cân nhắc.",
    "Gia đình mình ngồi thử đều khá hài lòng.",
    "Nếu ưu tiên sự lành tính thì lựa chọn này ổn.",
    "Mình chạy thử xong có thiện cảm hơn hẳn.",
    "Đại lý tư vấn cũng rõ ràng, không ép phụ kiện.",
    "Cảm giác sử dụng thực tế tốt hơn thông số trên giấy.",
    "Bản mới cải thiện rõ so với đời trước.",
    "Ai mua xe lần đầu chắc sẽ dễ làm quen.",
]

EXTRAS_NEG = [
    "Tầm tiền này mình kỳ vọng nhiều hơn.",
    "Đi thử xong mình hơi hụt hẫng.",
    "Gia đình mình ngồi sau không thoải mái lắm.",
    "Nếu hay chạy xa thì nên cân nhắc kỹ.",
    "Đại lý báo thêm phụ kiện nên trải nghiệm không vui.",
    "So với quảng cáo thì cảm giác thực tế chưa thuyết phục.",
    "Bản mới chưa giải quyết triệt để điểm yếu cũ.",
    "Mua xe lần đầu dễ bị hấp dẫn bởi option nhưng nên lái thử.",
]

EXTRAS_NEU = [
    "Mình đang tham khảo thêm trước khi đặt cọc.",
    "Bạn nào đã nhận xe rồi chia sẻ giúp nhé.",
    "Mình cần thông tin thực tế hơn là brochure.",
    "Đang phân vân nên hỏi thêm kinh nghiệm người dùng.",
    "Nếu có bảng chi phí chi tiết thì càng tốt.",
    "Mình chưa lái thử nên chưa đánh giá cảm giác vận hành.",
    "Nhà mình chủ yếu đi phố nên muốn hỏi người dùng thật.",
    "Cần so sánh thêm vài mẫu cùng tầm giá.",
]

STYLE_PREFIXES = [
    "",
    "Review nhanh:",
    "Theo cảm nhận cá nhân,",
    "Mình mới lái thử,",
    "Sau một tuần dùng thử,",
    "Nói thật là",
    "Ở góc nhìn người dùng gia đình,",
    "Bạn mình vừa lấy xe,",
    "Mình xem xe ở đại lý,",
    "Không biết mọi người thấy sao chứ",
]

POS_TEMPLATES = [
    "{prefix} {model} {aspect}, nhất là khi {context}. {extra}",
    "{prefix} {model} chạy ổn, {aspect}. So với {rival} thì mình thích cảm giác lái hơn.",
    "{model} làm mình bất ngờ vì {aspect}. {extra}",
    "Mình khen {model} ở điểm {aspect}; dùng hằng ngày thấy khá dễ chịu.",
    "{prefix} nếu chọn xe cho gia đình, {model} là phương án sáng vì {aspect}.",
    "{model} không quá phô trương nhưng {aspect}, đi phố rất hợp.",
    "Đi thử {model} xong thấy {aspect}; trước đó mình không kỳ vọng nhiều.",
    "{prefix} {model} bản mới có {aspect}. {extra}",
]

NEG_TEMPLATES = [
    "{prefix} {model} bị điểm trừ là {aspect}, đặc biệt khi {context}. {extra}",
    "Mình chưa ưng {model} vì {aspect}. So với {rival} thì cảm giác kém thuyết phục hơn.",
    "{model} làm mình thất vọng ở chỗ {aspect}. {extra}",
    "Đi thử {model} rồi, mình thấy {aspect}; dùng lâu chắc hơi mệt.",
    "{prefix} với mức giá hiện tại, {model} chưa ổn vì {aspect}.",
    "{model} nhìn ngoài ổn nhưng trải nghiệm thực tế có vấn đề: {aspect}.",
    "Nếu thường xuyên {context} thì {model} hơi khó hợp, vì {aspect}.",
    "{prefix} {model} bản mới vẫn còn {aspect}. {extra}",
]

NEU_TEMPLATES = [
    "{prefix} cho mình hỏi {model} hiện {aspect} khoảng bao nhiêu?",
    "Mình đang so sánh {model} với {rival}, chủ yếu quan tâm {aspect}.",
    "{model} có ai dùng rồi cho xin thông tin về {aspect} không?",
    "{prefix} nhà mình cần xe để {context}, {model} có phù hợp không?",
    "Đại lý báo {model} sắp có xe, mình muốn biết thêm về {aspect}.",
    "Bạn nào có bảng thông số {model} bản mới, nhất là phần {aspect}, gửi mình với.",
    "Mình chưa đánh giá được {model}, đang cần hỏi thêm {aspect}.",
    "{prefix} giữa {model} và {rival}, mẫu nào hợp hơn nếu ưu tiên {aspect}?",
]

SHORT_COMMENTS = {
    "positive": [
        "{model} đi phố thích thật.",
        "{model} bản này đáng tiền.",
        "Khoang xe {model} rộng hơn mình nghĩ.",
        "Lái thử {model} thấy êm.",
        "{model} tiết kiệm xăng khá ổn.",
        "Option trên {model} vừa đủ dùng.",
    ],
    "negative": [
        "{model} ồn hơn mình tưởng.",
        "{model} giá hơi cao.",
        "Nội thất {model} chưa xứng tiền.",
        "Lái thử {model} thấy hơi ì.",
        "{model} bị cắt option nhiều quá.",
        "Ghế sau {model} ngồi chưa thoải mái.",
    ],
    "neutral": [
        "{model} giá lăn bánh bao nhiêu?",
        "{model} có mấy màu vậy?",
        "Có ai đặt {model} chưa?",
        "{model} bảo dưỡng mốc đầu thế nào?",
        "Bản nào của {model} đáng mua?",
        "{model} có xe lái thử không?",
    ],
}


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def render(label: str, rng: random.Random) -> str:
    model = rng.choice(MODELS)
    rival = rng.choice([name for name in RIVALS if name != model])
    prefix = rng.choice(STYLE_PREFIXES)
    context = rng.choice(CONTEXTS)

    if rng.random() < 0.18:
        template = rng.choice(SHORT_COMMENTS[label])
        return normalize_spaces(template.format(model=model))

    if label == "positive":
        template = rng.choice(POS_TEMPLATES)
        text = template.format(
            prefix=prefix,
            model=model,
            rival=rival,
            context=context,
            aspect=rng.choice(POS_ASPECTS),
            extra=rng.choice(EXTRAS_POS),
        )
    elif label == "negative":
        template = rng.choice(NEG_TEMPLATES)
        text = template.format(
            prefix=prefix,
            model=model,
            rival=rival,
            context=context,
            aspect=rng.choice(NEG_ASPECTS),
            extra=rng.choice(EXTRAS_NEG),
        )
    else:
        template = rng.choice(NEU_TEMPLATES)
        text = template.format(
            prefix=prefix,
            model=model,
            rival=rival,
            context=context,
            aspect=rng.choice(NEU_ASPECTS),
        )
        if rng.random() < 0.45:
            text = f"{text} {rng.choice(EXTRAS_NEU)}"

    if rng.random() < 0.12 and label != "neutral":
        text = f"{text} Mình sẽ lái thử thêm lần nữa trước khi quyết."
    if rng.random() < 0.08:
        text = text.replace(".", "!")
    if rng.random() < 0.06:
        text = f"{text} #oto #reviewxe"
    return normalize_spaces(text)


def build_records(total: int, seed: int) -> list[dict[str, str]]:
    if total < 500 or total > 1000:
        raise ValueError("total must be between 500 and 1000")

    rng = random.Random(seed)
    base = total // len(LABELS)
    targets = {label: base for label in LABELS}
    for label in LABELS[: total - base * len(LABELS)]:
        targets[label] += 1

    seen: set[str] = set()
    records: list[dict[str, str]] = []
    per_label = {label: 0 for label in LABELS}
    attempts = 0

    while len(records) < total:
        attempts += 1
        if attempts > total * 200:
            raise RuntimeError("could not generate enough unique comments")

        label = min(LABELS, key=lambda item: per_label[item] / targets[item])
        if per_label[label] >= targets[label]:
            remaining = [item for item in LABELS if per_label[item] < targets[item]]
            if not remaining:
                break
            label = rng.choice(remaining)

        text = render(label, rng)
        key = text.lower()
        if key in seen:
            continue

        seen.add(key)
        per_label[label] += 1
        records.append({"text": text, "label": label})

    rng.shuffle(records)
    for index, record in enumerate(records, start=1):
        record["id"] = f"cmt_{index:04d}"
    return [{"id": row["id"], "text": row["text"], "label": row["label"]} for row in records]


def write_csv(records: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "text", "label"])
        writer.writeheader()
        writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/vi_car_sentiment_mock.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = build_records(total=args.n, seed=args.seed)
    write_csv(records, args.output)
    counts = {label: sum(row["label"] == label for row in records) for label in LABELS}
    print(f"Wrote {len(records)} rows to {args.output}")
    print(f"Label distribution: {counts}")


if __name__ == "__main__":
    main()
