"""Deterministic rule-engine accuracy benchmark across 20 regression & edge cases."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from checkmate.config import get_settings
from checkmate.rules.labor_rules import LaborRuleEngine
from checkmate.rules.lease_rules import LeaseRuleEngine
from checkmate.schemas.documents import LaborContract, LeaseContract, MarketPriceInput, Registry


def main() -> None:
    cfg = get_settings()
    eval_dir = cfg.project_root / "eval"
    cases: list[dict[str, Any]] = []
    with (eval_dir / "rule_cases.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(json.loads(line))

    ref_date = date(2026, 12, 6)
    total_rules = 0
    matched_rules = 0
    exact_cases = 0
    case_reports: list[dict[str, Any]] = []

    for case in cases:
        if case["domain"] == "lease":
            contract = LeaseContract.model_validate(case["contract"])
            registry = Registry.model_validate(case["registry"])
            market = (
                MarketPriceInput.model_validate(case["market_price"])
                if case.get("market_price")
                else None
            )
            outputs = LeaseRuleEngine.run(
                contract, registry, market_price=market, reference_date=ref_date
            )
        else:
            labor_contract = LaborContract.model_validate(case["contract"])
            outputs = LaborRuleEngine.run(labor_contract, wage_year=2026)

        actual = {r.rule_id: r.status.value for r in outputs}
        expected = case["expected"]

        mismatches = {}
        for rule_id, exp_status in expected.items():
            total_rules += 1
            act_status = actual.get(rule_id)
            if act_status == exp_status:
                matched_rules += 1
            else:
                mismatches[rule_id] = {"expected": exp_status, "actual": act_status}

        if not mismatches:
            exact_cases += 1

        case_reports.append(
            {
                "case_id": case["case_id"],
                "domain": case["domain"],
                "description": case["description"],
                "exact_match": len(mismatches) == 0,
                "mismatches": mismatches,
            }
        )

    summary = {
        "total_cases": len(cases),
        "exact_case_matches": exact_cases,
        "case_accuracy": round(exact_cases / len(cases), 4),
        "total_rule_checks": total_rules,
        "matched_rule_checks": matched_rules,
        "rule_accuracy": round(matched_rules / total_rules, 4),
        "cases": case_reports,
    }

    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rule_benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Deterministic Rule Engine Benchmark (20 Cases)",
        "",
        f"- **Case Exact Match**: {exact_cases}/{len(cases)} ({summary['case_accuracy']*100:.1f}%)",
        f"- **Per-Rule Verdict Accuracy**: {matched_rules}/{total_rules} ({summary['rule_accuracy']*100:.1f}%)",
        "",
        "| Case ID | Domain | Description | Exact Match |",
        "| :--- | :---: | :--- | :---: |",
    ]
    for r in case_reports:
        md_lines.append(
            f"| `{r['case_id']}` | {r['domain']} | {r['description']} | {'PASS' if r['exact_match'] else 'FAIL'} |"
        )
    (out_dir / "rule_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
