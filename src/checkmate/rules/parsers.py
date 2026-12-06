"""Deterministic parsers for Korean monetary amounts, addresses, and work hours."""

from __future__ import annotations

import re

_SINO_DIGITS: dict[str, int] = {
    "영": 0,
    "일": 1,
    "이": 2,
    "삼": 3,
    "사": 4,
    "오": 5,
    "육": 6,
    "칠": 7,
    "팔": 8,
    "구": 9,
}
_SMALL_UNITS: dict[str, int] = {"십": 10, "백": 100, "천": 1000}
_LARGE_UNITS: dict[str, int] = {"만": 10_000, "억": 100_000_000, "조": 1_000_000_000_000}


def _parse_sub_korean_number(segment: str) -> int:
    """Parse a segment under 10,000 such as '4,500', '삼천이백', '5백', or '일'."""
    seg = segment.replace(",", "").replace(" ", "").strip()
    if not seg:
        return 0
    if seg.isdigit():
        return int(seg)

    total = 0
    num_buf = ""
    pending = 0
    for ch in seg:
        if ch.isdigit():
            num_buf += ch
        elif ch in _SINO_DIGITS:
            if num_buf:
                pending = int(num_buf)
                num_buf = ""
            pending = _SINO_DIGITS[ch]
        elif ch in _SMALL_UNITS:
            unit = _SMALL_UNITS[ch]
            val = int(num_buf) if num_buf else (pending if pending else 1)
            total += val * unit
            num_buf = ""
            pending = 0
        else:
            return 0

    if num_buf:
        total += int(num_buf)
    elif pending:
        total += pending
    return total


def parse_korean_amount(raw: str | int | float | None) -> int | None:
    """Parse Korean monetary strings into exact KRW integer values.

    Examples:
        "2억 4,500만원" -> 245_000_000
        "2억 500만원"   -> 205_000_000
        "1억5천만원"    -> 150_000_000
        "8,500만원"     -> 85_000_000
        "금 삼억이천만원정" -> 320_000_000
        "2,096,270원"   -> 2_096_270
        200000000       -> 200_000_000
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw) if raw >= 0 else None

    text = str(raw).strip()
    if not text:
        return None

    text = re.sub(r"^(금|보증금|월세|급여|총액)\s*", "", text)
    text = text.replace("원정", "").replace("원", "").replace(",", "").replace(" ", "")
    if not text:
        return None

    if text.isdigit():
        return int(text)

    # Decimal notation with large unit like "2.5억" or "1.2천만"
    dec_match = re.fullmatch(r"(\d+(?:\.\d+)?)(조|억|만)", text)
    if dec_match:
        return int(round(float(dec_match.group(1)) * _LARGE_UNITS[dec_match.group(2)]))

    # Split by large Korean units (조, 억, 만)
    total = 0
    matched_large = False
    pos = 0
    for m in re.finditer(r"([0-9영일이삼사오육칠팔구십백천]+)(조|억|만)", text):
        if m.start() != pos:
            return None
        sub = _parse_sub_korean_number(m.group(1))
        if sub == 0 and m.group(1) not in ("0", "영"):
            return None
        total += sub * _LARGE_UNITS[m.group(2)]
        pos = m.end()
        matched_large = True

    remainder = text[pos:]
    if remainder:
        rem_val = _parse_sub_korean_number(remainder)
        if rem_val == 0 and remainder not in ("0", "영"):
            return None
        total += rem_val

    if not matched_large and total == 0 and text not in ("0", "영"):
        return None
    return total


_PROVINCE_ALIASES: dict[str, str] = {
    "서울특별시": "서울",
    "서울시": "서울",
    "부산광역시": "부산",
    "부산시": "부산",
    "대구광역시": "대구",
    "인천광역시": "인천",
    "광주광역시": "광주",
    "대전광역시": "대전",
    "울산광역시": "울산",
    "세종특별자치시": "세종",
    "경기도": "경기",
    "강원특별자치도": "강원",
    "강원도": "강원",
    "충청북도": "충북",
    "충청남도": "충남",
    "전북특별자치도": "전북",
    "전라북도": "전북",
    "전라남도": "전남",
    "경상북도": "경북",
    "경상남도": "경남",
    "제주특별자치도": "제주",
    "제주도": "제주",
}


def normalize_address(addr: str) -> str:
    """Normalize Korean administrative and street-level tokens for comparison."""
    cleaned = re.sub(r"\([^)]*\)", " ", addr or "")
    cleaned = re.sub(r"[,·]", " ", cleaned)
    tokens = cleaned.strip().split()
    normalized_tokens: list[str] = []
    for tok in tokens:
        normalized_tokens.append(_PROVINCE_ALIASES.get(tok, tok))
    joined = "".join(normalized_tokens)
    joined = re.sub(r"\s+", "", joined)
    return joined.lower()


def _extract_unit_numbers(addr: str) -> tuple[str | None, str | None]:
    dong_match = re.search(r"(\d+)\s*동(?!\s*\d)", addr)
    ho_match = re.search(r"(\d+)\s*호", addr)
    return (
        dong_match.group(1) if dong_match else None,
        ho_match.group(1) if ho_match else None,
    )


def addresses_match(addr_a: str, addr_b: str) -> bool:
    """Compare two Korean property addresses structurally."""
    norm_a = normalize_address(addr_a)
    norm_b = normalize_address(addr_b)
    if not norm_a or not norm_b:
        return False

    # Unit numbers (동 / 호) must not conflict if both specify them
    dong_a, ho_a = _extract_unit_numbers(addr_a)
    dong_b, ho_b = _extract_unit_numbers(addr_b)
    if ho_a and ho_b and ho_a != ho_b:
        return False
    if dong_a and dong_b and dong_a != dong_b:
        return False

    if norm_a == norm_b or norm_a in norm_b or norm_b in norm_a:
        return True

    # Fallback: match street/lot core number + district/dong tokens
    nums_a = set(re.findall(r"\d+(?:-\d+)?", norm_a))
    nums_b = set(re.findall(r"\d+(?:-\d+)?", norm_b))
    gu_a = set(re.findall(r"[가-힣]+(?:구|군|시|동|읍|면|로|길)", addr_a))
    gu_b = set(re.findall(r"[가-힣]+(?:구|군|시|동|읍|면|로|길)", addr_b))
    if nums_a and nums_b and nums_a == nums_b and len(gu_a & gu_b) >= 2:
        return True
    return False


_UNCAPPED_HOURS_PATTERNS = (
    "제한 없음",
    "제한없음",
    "무제한",
    "필요시 언제든",
    "포괄 연장",
)


def has_uncapped_work_hours(text: str) -> bool:
    """Detect phrases indicating uncapped working hours."""
    compact = (text or "").replace(" ", "")
    return any(p.replace(" ", "") in compact for p in _UNCAPPED_HOURS_PATTERNS)


def parse_weekly_hours(text: str) -> float | None:
    """Parse weekly contractual working hours from natural Korean labor contract strings.

    Examples:
        "주 40시간" -> 40.0
        "주 56시간" -> 56.0
        "1일 10시간, 주 6일" -> 60.0
        "09:00~18:00 (휴게 1시간), 주 5일" -> 40.0
        "월~토 09:00~19:00 (휴게 1시간)" -> 54.0
    """
    if not text:
        return None

    # 1. Explicit weekly hours: "주 52시간", "주당 45.5시간"
    weekly_match = re.search(r"주(?:당|간)?\s*(\d+(?:\.\d+)?)\s*시간", text)
    if weekly_match:
        return float(weekly_match.group(1))

    # Extract days per week if stated
    days: float | None = None
    days_match = re.search(r"주\s*(\d+(?:\.\d+)?)\s*일", text)
    if days_match:
        days = float(days_match.group(1))
    elif re.search(r"월\s*[~-]\s*토", text):
        days = 6.0
    elif re.search(r"월\s*[~-]\s*금", text):
        days = 5.0

    # 2. Explicit daily hours: "1일 8시간" or "하루 10시간"
    daily_match = re.search(r"(?:1일|일|하루)\s*(\d+(?:\.\d+)?)\s*시간", text)
    if daily_match:
        daily = float(daily_match.group(1))
        return daily * (days if days is not None else 5.0)

    # 3. Time range: "09:00~18:00" with optional break "(휴게 1시간 / 60분)"
    time_match = re.search(r"(\d{1,2}):(\d{2})\s*[~-]\s*(\d{1,2}):(\d{2})", text)
    if time_match:
        start_h, start_m, end_h, end_m = map(int, time_match.groups())
        span_hours = (end_h * 60 + end_m - (start_h * 60 + start_m)) / 60.0
        if span_hours <= 0:
            span_hours += 24.0
        break_hours = 0.0
        break_h_match = re.search(r"휴게[^0-9]*(\d+(?:\.\d+)?)\s*시간", text)
        break_m_match = re.search(r"휴게[^0-9]*(\d+)\s*분", text)
        if break_h_match:
            break_hours = float(break_h_match.group(1))
        elif break_m_match:
            break_hours = int(break_m_match.group(1)) / 60.0
        daily = max(0.0, span_hours - break_hours)
        return daily * (days if days is not None else 5.0)

    return None
