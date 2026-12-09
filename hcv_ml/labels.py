"""Ánh xạ theo thứ tự cột điểm NumPy. Nhãn CSV là số giai đoạn."""
STAGES = [
    dict(raw=n, code=n-1, vi=f"Giai đoạn xơ hóa gan {n}",
         en=f"Fibrosis Stage {n}", short=f"Giai đoạn {n}", color=color)
    for n, color in enumerate(("#2563EB", "#CA8A04", "#EA580C", "#DC2626"), start=1)
]
ENCODE = {s["raw"]: s["code"] for s in STAGES}
DECODE = {s["code"]: s["raw"] for s in STAGES}
LABELS = [s["vi"] for s in STAGES]
SHORT = [s["short"] for s in STAGES]
