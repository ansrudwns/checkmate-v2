"""Unit tests for deterministic parsers."""

from checkmate.rules.parsers import (
    addresses_match,
    has_uncapped_work_hours,
    parse_korean_amount,
    parse_weekly_hours,
)


def test_parse_korean_amount_fixes_v1_concatenation_bug() -> None:
    # v1 stripped non-digits so "2억 500만원" became "2500" -> 25,000,000 instead of 205,000,000
    assert parse_korean_amount("2억 500만원") == 205_000_000
    assert parse_korean_amount("2억 4,500만원") == 245_000_000
    assert parse_korean_amount("1억5천만원") == 150_000_000
    assert parse_korean_amount("8,500만원") == 85_000_000
    assert parse_korean_amount("금 삼억이천만원정") == 320_000_000
    assert parse_korean_amount("2,096,270원") == 2_096_270
    assert parse_korean_amount("2.5억") == 250_000_000
    assert parse_korean_amount(300_000_000) == 300_000_000
    assert parse_korean_amount("") is None


def test_addresses_match_handles_korean_units_and_aliases() -> None:
    assert addresses_match(
        "서울특별시 강남구 역삼동 123-45 101동 502호",
        "서울 강남구 역삼동 123-45 101동 502호",
    )
    assert not addresses_match(
        "서울특별시 강남구 역삼동 123-45 101동 502호",
        "서울특별시 강남구 역삼동 123-45 101동 503호",
    )
    assert not addresses_match(
        "서울특별시 강남구 역삼동 123-45",
        "서울특별시 마포구 서교동 123-45",
    )


def test_parse_weekly_hours() -> None:
    assert parse_weekly_hours("주 40시간") == 40.0
    assert parse_weekly_hours("주 56시간 (연장 포함)") == 56.0
    assert parse_weekly_hours("1일 10시간, 주 6일") == 60.0
    assert parse_weekly_hours("09:00~18:00 (휴게 1시간), 주 5일") == 40.0
    assert parse_weekly_hours("월~토 09:00~19:00 (휴게 1시간)") == 54.0
    assert has_uncapped_work_hours("근무시간은 업무상 필요시 시간 제한 없음")
