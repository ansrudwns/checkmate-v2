"""Document domain models for lease and labor contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LeaseContract(BaseModel):
    """Structured fields extracted from a Korean residential lease contract."""

    address: str = Field(..., description="임차 주택의 소재지")
    lessor_name: str = Field(..., description="임대인 성명")
    lessee_name: str = Field(default="", description="임차인 성명")
    deposit_amount: int = Field(..., ge=0, description="보증금 액수 (원)")
    rent_amount: int = Field(default=0, ge=0, description="월차임 (원, 전세면 0)")
    term_start: str = Field(default="", description="임대차 기간 시작일 (YYYY-MM-DD)")
    term_end: str = Field(default="", description="임대차 기간 종료일 (YYYY-MM-DD)")
    building_usage: str = Field(default="", description="계약서상 건축물 용도")
    special_terms: list[str] = Field(default_factory=list, description="특약 사항 목록")


class RegistryRight(BaseModel):
    """Right/encumbrance entry in the property registry (갑구/을구)."""

    type: str = Field(..., description="권리 유형 (근저당권, 전세권, 가압류, 압류, 신탁 등)")
    rank: int = Field(default=1, ge=1, description="순위 번호")
    amount: int = Field(default=0, ge=0, description="채권최고액 또는 전세금 등 금액 (원)")
    holder_name: str = Field(default="", description="권리자 성명/기관")
    date: str = Field(default="", description="접수 일자 (YYYY-MM-DD)")


class Registry(BaseModel):
    """Structured fields from a Korean real estate registry (등기사항전부증명서)."""

    property_address: str = Field(..., description="표제부 소재지")
    owner_name: str = Field(..., description="갑구 최종 소유자")
    issue_date: str = Field(default="", description="등기사항전부증명서 발급일 (YYYY-MM-DD)")
    building_usage: str = Field(default="", description="표제부 건물 내역/용도")
    rights: list[RegistryRight] = Field(default_factory=list, description="갑구/을구 권리 관계")


class MarketPriceInput(BaseModel):
    """Optional market price context for jeonse ratio diagnostics."""

    price: str | int = Field(..., description="시세 금액 (정수 원 단위 또는 '2억 4,500만원' 문자열)")
    region: str = Field(default="", description="지역명")
    source: str = Field(default="", description="시세 출처 (예: 국토교통부 실거래가)")


class LaborContract(BaseModel):
    """Structured fields from a Korean labor contract."""

    employer_name: str = Field(..., description="사업주(사용자) 성명/상호")
    employee_name: str = Field(default="", description="근로자 성명")
    start_date: str = Field(default="", description="근로개시일 (YYYY-MM-DD)")
    end_date: str | None = Field(default=None, description="근로종료일 (기간제인 경우 YYYY-MM-DD)")
    salary: int = Field(default=0, ge=0, description="급여 금액 (원)")
    salary_type: str = Field(default="monthly", description="급여 기준 ('monthly' 또는 'hourly')")
    work_hours: str = Field(default="", description="소정근로시간 설명")
    work_days: str = Field(default="", description="근무일/휴일")
    job_type: str = Field(default="", description="업무 내용")
    probation_months: int = Field(default=0, ge=0, description="수습 기간 (개월)")
    probation_pay_ratio: float = Field(default=1.0, gt=0.0, le=1.0, description="수습 급여 비율")
    special_terms: list[str] = Field(default_factory=list, description="근로계약 특약 사항")
