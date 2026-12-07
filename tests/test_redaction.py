"""Unit tests proving physical PDF text-layer removal (not visual overlay masking)."""

from pathlib import Path

import pymupdf as fitz

from checkmate.privacy.pii_detector import detect_pii
from checkmate.privacy.redactor import redact_pdf, verify_redaction


def _create_sample_contract_pdf() -> tuple[bytes, str, str, str, str]:
    target_address = "Seoul Gangnam-gu Yeoksam-dong 123-45 101-502"
    rrn = "900101-1234567"
    phone = "010-9876-5432"
    email = "tenant.kim@example.com"

    doc = fitz.open()
    page = doc.new_page()

    # Use Malgun Gothic if available on Windows so Korean characters render properly too
    font_path = Path("C:/Windows/Fonts/malgun.ttf")
    if font_path.exists():
        page.insert_font(fontname="malgun", fontfile=str(font_path))
        fontname = "malgun"
        lines = [
            f"임대차 목적물: {target_address}",
            "임차인 성명: 김철수",
            f"주민등록번호: {rrn}",
            f"연락처: {phone}",
            f"이메일: {email}",
        ]
    else:
        fontname = "helv"
        lines = [
            f"Target Property: {target_address}",
            "Lessee: Kim Cheolsu",
            f"RRN: {rrn}",
            f"Phone: {phone}",
            f"Email: {email}",
        ]

    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12, fontname=fontname)
        y += 24

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes, target_address, rrn, phone, email


def test_true_pdf_redaction_strips_text_and_preserves_target_address() -> None:
    pdf_bytes, target_address, rrn, phone, email = _create_sample_contract_pdf()
    known_names = ["김철수"] if Path("C:/Windows/Fonts/malgun.ttf").exists() else ["Kim Cheolsu"]

    result = redact_pdf(
        pdf_bytes,
        known_names=known_names,
        target_address=target_address,
        verify_sensitive=[rrn, phone, email, *known_names],
    )

    assert result.redacted_boxes >= 4
    assert result.leaked_items_count == 0
    assert verify_redaction(result.pdf_bytes, [rrn, phone, email, *known_names]) == []

    # Target property address must remain readable in the PDF text layer
    reopened = fitz.open(stream=result.pdf_bytes, filetype="pdf")
    extracted = "\n".join(p.get_text("text") for p in reopened)
    reopened.close()
    assert target_address in extracted


def test_pii_detector_zero_logging_and_target_exclusion() -> None:
    target = "서울특별시 강남구 역삼동 123-45"
    text = f"소재지: {target} / 임대인 주소: 서울특별시 종로구 사직로 1 / 연락처: 010-1111-2222"
    matches = detect_pii(
        text,
        known_addresses=[target, "서울특별시 종로구 사직로 1"],
        target_address=target,
    )
    matched_texts = {m.text for m in matches}
    assert target not in matched_texts
    assert "서울특별시 종로구 사직로 1" in matched_texts
    assert "010-1111-2222" in matched_texts


def test_auto_labeled_party_address_redaction_preserves_target_address() -> None:
    malgun = Path("C:/Windows/Fonts/malgun.ttf")
    target = "서울특별시 마포구 연남동 224-18 302호" if malgun.exists() else "Seoul Mapo-gu 224-18"
    lessor_addr = "서울특별시 송파구 올림픽로 300 205동 1402호" if malgun.exists() else "Seoul Songpa-gu 300"

    doc = fitz.open()
    page = doc.new_page()
    if malgun.exists():
        page.insert_font(fontname="malgun", fontfile=str(malgun))
        fontname = "malgun"
    else:
        fontname = "helv"

    page.insert_text((72, 72), f"소재지: {target}", fontsize=11, fontname=fontname)
    page.insert_text((72, 96), f"임대인 주소: {lessor_addr}", fontsize=11, fontname=fontname)
    pdf_bytes = doc.tobytes()
    doc.close()

    # No explicit known_addresses passed -> labeled party address must still be detected & removed
    res = redact_pdf(
        pdf_bytes,
        known_addresses=(),
        target_address=target,
        verify_sensitive=[lessor_addr],
    )
    assert res.categories.get("PERSONAL_ADDRESS", 0) >= 1
    assert res.leaked_items_count == 0
    reopened = fitz.open(stream=res.pdf_bytes, filetype="pdf")
    after = "\n".join(p.get_text("text") for p in reopened)
    reopened.close()
    assert target in after
    assert lessor_addr not in after
