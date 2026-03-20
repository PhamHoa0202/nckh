# preprocess.py
# -*- coding: utf-8 -*-

import re
import unicodedata
from dataclasses import dataclass


_URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+|\bhxxp://\S+"
)

# Số điện thoại VN: hỗ trợ +84 / 84 / 0 + 9-10 chữ số, hoặc chuỗi số dài (7-15) có thể là phone
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?84|84|0)(?:\s*[-.\s]?\s*\d){8,10}(?!\d)"
)

# Tiền: có ký hiệu / đơn vị (đ, vnđ, vnd, đồng), hoặc số có phân tách nghìn + đơn vị
_MONEY_RE = re.compile(
    r"(?i)(?<!\w)(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:\s*(?:đ|d|vnđ|vnd|đồng))\b"
)

# Ký tự lặp quá nhiều: vd "vuiiiii", "!!!!!"
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}", re.UNICODE)

# Khoảng trắng
_WS_RE = re.compile(r"\s+")


@dataclass
class PreprocessConfig:
    max_repeat: int = 2


def normalize_unicode_vi(text: str) -> str:
    """Chuẩn hóa Unicode tiếng Việt (NFC)."""
    if text is None:
        return ""
    return unicodedata.normalize("NFC", text)


def reduce_repeated_chars(text: str, max_repeat: int = 2) -> str:
    """
    Giảm ký tự lặp quá nhiều: 'heyyyy' -> 'heyy' nếu max_repeat=2
    """
    def _repl(m):
        ch = m.group(1)
        return ch * max_repeat

    return _REPEAT_CHAR_RE.sub(_repl, text)


def replace_patterns(text: str) -> str:
    """Thay thế URL/PHONE/MONEY theo token chuẩn."""
    text = _URL_RE.sub("<URL>", text)
    text = _PHONE_RE.sub("<PHONE>", text)
    text = _MONEY_RE.sub("<MONEY>", text)
    return text


def clean_text(text: str, cfg: PreprocessConfig = PreprocessConfig()) -> str:
    """
    Pipeline tiền xử lý:
    - Unicode NFC
    - lowercase
    - giảm ký tự lặp quá nhiều
    - chuẩn hóa khoảng trắng
    - replace URL/PHONE/MONEY
    """
    text = normalize_unicode_vi(text)
    text = text.lower()
    text = replace_patterns(text)
    text = reduce_repeated_chars(text, max_repeat=cfg.max_repeat)
    text = _WS_RE.sub(" ", text).strip()
    return text


if __name__ == "__main__":
    # Quick test
    samples = [
        'Ví điện tử của bạn bị treo, cập nhật KYC tại hxxp://example[.]net/nhan*126581 trong 2 giờ.',
        'Gọi 0909 123 456 để nhận thưởng 2.000.000đ!!!',
        'THANH TOÁN THẤT BẠI cho Shopee. Cập nhật thẻ tại https://shopee.vn/x ...'
    ]
    for s in samples:
        print("RAW:", s)
        print("CLEAN:", clean_text(s))
        print("-" * 60)