"""Đọc bundle nội bộ đã lưu trước hoặc sau khi gom mã vào hcv_ml."""
import pickle


class _BundleReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("gan_ml", "hcv_data"):
            module = "hcv_ml." + module
        return super().find_class(module, name)


def load_bundle(stream):
    return _BundleReader(stream).load()
