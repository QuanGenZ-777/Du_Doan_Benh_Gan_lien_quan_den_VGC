"""Kiểm tra phân bố nhãn trước khi cân nhắc lấy mẫu lại."""
from hcv_ml.hcv_data import TARGET, read_data

if __name__ == "__main__":
    print(read_data()[TARGET].value_counts().sort_index())
