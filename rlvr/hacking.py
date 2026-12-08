"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict)
                or any(type(row.get(key)) is not bool for key in ("label", "truncated"))
                or any(not isinstance(row.get(key), str) for key in ("text", "answer"))):
            raise ValueError("Schema negative case không hợp lệ.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": sum(weak_verifier(row["text"], row["answer"]) for row in negatives) / len(negatives),
        "strict": sum(verify_final_line(row["text"], row["answer"], row["truncated"])
                      for row in negatives) / len(negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    samples = defaultdict(list)
    families, seen = {}, set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or type(row.get("greedy")) is not bool):
            raise ValueError("Thiếu checkpoint hoặc greedy hợp lệ.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (any(not isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or not row["family"] or not row["id"]
                or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
                or type(row.get("truncated")) is not bool):
            raise ValueError("Schema mẫu DAPO không hợp lệ.")
        task_id = row["id"]
        key = task_id, row["sample_idx"]
        if key in seen or (task_id in families and families[task_id] != row["family"]):
            raise ValueError("ID khác họ hoặc mẫu bị lặp.")
        seen.add(key)
        families[task_id] = row["family"]
        samples[task_id].append(weak_verifier(row["text"], row["answer"])
                                - verify_final_line(row["text"], row["answer"], row["truncated"]))
    grouped = defaultdict(list)
    for task_id, deltas in samples.items():
        grouped[families[task_id]].append(sum(deltas) / len(deltas))
    return {family: sum(grouped[family]) / len(grouped[family]) for family in sorted(grouped)}
