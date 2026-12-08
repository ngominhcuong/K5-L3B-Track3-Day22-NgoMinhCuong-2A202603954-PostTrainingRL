"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, and families must be non-empty with identical keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Task IDs must be non-empty strings")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_finite_number(va) and _is_finite_number(vb)):
            raise ValueError("Values in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strings")
        by_family[fam].append((task_id, float(va) - float(vb)))

    grouped_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family):
        items = sorted(by_family[fam], key=lambda item: item[0])
        deltas = [delta for _, delta in items]
        grouped_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in grouped_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_subset(rows: list[dict], k_values: tuple[int, ...]) -> dict[str, float]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)

    metrics: dict[str, float] = {}
    num_ids = len(by_id)
    for k in k_values:
        total_pass = 0.0
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            c = sum(r["correct"] for r in sampled)
            total_pass += pass_at_k(len(sampled), c, k)
        metrics[f"pass_at_{k}"] = float(total_pass / num_ids)

    greedy_rows = [r for r in rows if r["greedy"]]
    n_rows = len(rows)
    metrics["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    metrics["format_rate"] = float(sum(1 for r in rows if r["formatted"]) / n_rows)
    metrics["truncation_rate"] = float(sum(1 for r in rows if r["truncated"]) / n_rows)
    metrics["mean_length"] = float(sum(r["length"] for r in rows) / n_rows)
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list must be a sequence of positive ints")
    try:
        k_values = tuple(k_list)
    except TypeError as exc:
        raise ValueError("k_list must be iterable") from exc
    if not k_values or not all(_is_int(k) and k >= 1 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt and isinstance(family, str) and family and isinstance(task_id, str) and task_id):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in pair_families and pair_families[pair] != family:
            raise ValueError(f"Conflicting family for {pair}")
        pair_families[pair] = family

        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_samples[pair].add(sample_idx)

        pair_counts[pair][1 if greedy else 0] += 1
        by_ckpt[ckpt].append(row)

    max_k = max(k_values)
    for pair, (sampled_count, greedy_count) in pair_counts.items():
        if sampled_count < 1 or greedy_count != 1:
            raise ValueError(f"Pair {pair} must have >= 1 sampled row and exactly 1 greedy row")
        if max_k > sampled_count:
            raise ValueError(f"k={max_k} exceeds sampled count {sampled_count} for {pair}")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        entry = _aggregate_subset(ckpt_rows, k_values)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            by_fam[row["family"]].append(row)
        entry["by_family"] = {
            fam: _aggregate_subset(by_fam[fam], k_values)
            for fam in sorted(by_fam)
        }
        result[ckpt] = entry

    return result
