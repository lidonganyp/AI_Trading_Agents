from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from typing import Any, Callable, Optional

import requests

from .config import get_config

SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


class SECEdgarError(RuntimeError):
    """Raised when SEC EDGAR data cannot be retrieved or normalized safely."""


@dataclass(frozen=True)
class FilingMetadata:
    form: str
    filed: str
    report_date: str | None
    accession_number: str | None


@dataclass(frozen=True)
class FundamentalsSnapshot:
    ticker: str
    cik: str
    company_name: str
    as_of_date: str
    filing: FilingMetadata | None
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "cik": self.cik,
            "company_name": self.company_name,
            "as_of_date": self.as_of_date,
            "filing": None
            if self.filing is None
            else {
                "form": self.filing.form,
                "filed": self.filing.filed,
                "report_date": self.filing.report_date,
                "accession_number": self.filing.accession_number,
            },
            "metrics": self.metrics,
        }


class SECEdgarClient:
    """Minimal SEC EDGAR client for filing-date-aware fundamentals snapshots."""

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        cache_dir: Optional[str] = None,
        user_agent: Optional[str] = None,
        get_json: Optional[Callable[[str], dict]] = None,
    ) -> None:
        config = get_config()
        self.cache_dir = cache_dir or os.path.join(
            config.get("data_cache_dir", "dataflows/data_cache"),
            "sec_edgar",
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        self.user_agent = user_agent or config.get("sec_api_user_agent") or os.getenv("SEC_API_USER_AGENT")
        if not self.user_agent:
            raise SECEdgarError(
                "SEC EDGAR access requires a descriptive User-Agent. "
                "Set SEC_API_USER_AGENT or config['sec_api_user_agent']."
            )

        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json",
            }
        )
        self._get_json = get_json

    def get_fundamentals_snapshot(self, ticker: str, as_of_date: str) -> FundamentalsSnapshot:
        as_of = datetime.strptime(as_of_date, "%Y-%m-%d").date()
        ticker_normalized = ticker.strip().upper()
        if "." in ticker_normalized:
            raise SECEdgarError(
                f"SEC EDGAR fundamentals snapshot currently supports U.S. ticker mapping only: {ticker_normalized}"
            )

        company = self._load_company_mapping(ticker_normalized)
        cik = str(company["cik_str"]).zfill(10)
        submissions = self._load_json(
            SEC_SUBMISSIONS_URL.format(cik=cik),
            cache_name=f"submissions-{cik}.json",
        )
        companyfacts = self._load_json(
            SEC_COMPANYFACTS_URL.format(cik=cik),
            cache_name=f"companyfacts-{cik}.json",
        )

        filing = self._latest_filing_before(submissions, as_of_date)
        metrics = self._extract_metrics(companyfacts, as_of_date)

        return FundamentalsSnapshot(
            ticker=ticker_normalized,
            cik=cik,
            company_name=company.get("title", ticker_normalized),
            as_of_date=as_of_date,
            filing=filing,
            metrics=metrics,
        )

    def get_statement_snapshot(
        self,
        ticker: str,
        as_of_date: str,
        statement_type: str,
    ) -> FundamentalsSnapshot:
        snapshot = self.get_fundamentals_snapshot(ticker, as_of_date)
        metric_groups = {
            "balance_sheet": {"assets", "liabilities", "equity", "shares_outstanding"},
            "cashflow": {"operating_cash_flow", "capital_expenditures", "free_cash_flow"},
            "income_statement": {"revenue", "net_income", "eps_basic", "eps_diluted"},
        }
        if statement_type not in metric_groups:
            raise SECEdgarError(f"Unsupported statement type: {statement_type}")

        filtered_metrics = {
            key: value
            for key, value in snapshot.metrics.items()
            if key in metric_groups[statement_type]
        }
        return FundamentalsSnapshot(
            ticker=snapshot.ticker,
            cik=snapshot.cik,
            company_name=snapshot.company_name,
            as_of_date=snapshot.as_of_date,
            filing=snapshot.filing,
            metrics=filtered_metrics,
        )

    def _load_company_mapping(self, ticker: str) -> dict[str, Any]:
        payload = self._load_json(SEC_COMPANY_TICKERS_URL, cache_name="company_tickers.json")
        for item in payload.values():
            if str(item.get("ticker", "")).upper() == ticker:
                return item
        raise SECEdgarError(f"Unable to resolve SEC CIK for ticker: {ticker}")

    def _load_json(self, url: str, *, cache_name: str) -> dict:
        cache_path = os.path.join(self.cache_dir, cache_name)
        metadata_path = f"{cache_path}.meta.json"
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as handle:
                return json.load(handle)

        if self._get_json is not None:
            payload = self._get_json(url)
        else:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            payload = response.json()

        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": 1,
                    "source": "sec_edgar",
                    "url": url,
                    "cache_file": os.path.basename(cache_path),
                    "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                handle,
                indent=2,
                sort_keys=True,
            )
        return payload

    @staticmethod
    def _latest_filing_before(submissions: dict, as_of_date: str) -> FilingMetadata | None:
        recent = submissions.get("filings", {}).get("recent", {})
        if not recent:
            return None

        forms = list(recent.get("form", []))
        filed_dates = list(recent.get("filingDate", []))
        report_dates = list(recent.get("reportDate", []))
        accessions = list(recent.get("accessionNumber", []))

        candidates = []
        allowed_forms = {"10-K", "10-Q", "20-F", "40-F", "6-K", "8-K"}
        for idx, form in enumerate(forms):
            if form not in allowed_forms:
                continue
            filed = filed_dates[idx]
            if filed > as_of_date:
                continue
            candidates.append(
                FilingMetadata(
                    form=form,
                    filed=filed,
                    report_date=report_dates[idx] if idx < len(report_dates) else None,
                    accession_number=accessions[idx] if idx < len(accessions) else None,
                )
            )

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item.filed, item.report_date or ""), reverse=True)
        return candidates[0]

    @staticmethod
    def _extract_metrics(companyfacts: dict, as_of_date: str) -> dict[str, float]:
        facts = companyfacts.get("facts", {})
        metric_defs = {
            "revenue": [
                ("us-gaap", "Revenues"),
                ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                ("us-gaap", "SalesRevenueNet"),
            ],
            "net_income": [("us-gaap", "NetIncomeLoss")],
            "assets": [("us-gaap", "Assets")],
            "liabilities": [("us-gaap", "Liabilities")],
            "equity": [
                ("us-gaap", "StockholdersEquity"),
                ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
            ],
            "operating_cash_flow": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities")],
            "capital_expenditures": [("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment")],
            "eps_basic": [("us-gaap", "EarningsPerShareBasic")],
            "eps_diluted": [("us-gaap", "EarningsPerShareDiluted")],
            "shares_outstanding": [("dei", "EntityCommonStockSharesOutstanding")],
        }

        extracted: dict[str, float] = {}
        for metric_name, candidates in metric_defs.items():
            fact = SECEdgarClient._select_latest_fact(facts, candidates, as_of_date)
            if fact is not None:
                extracted[metric_name] = float(fact["val"])
        if "operating_cash_flow" in extracted and "capital_expenditures" in extracted:
            extracted["free_cash_flow"] = extracted["operating_cash_flow"] - abs(extracted["capital_expenditures"])
        return extracted

    @staticmethod
    def _select_latest_fact(
        facts: dict,
        candidates: list[tuple[str, str]],
        as_of_date: str,
    ) -> dict[str, Any] | None:
        allowed_forms = {"10-K", "10-Q", "20-F", "40-F", "6-K", "8-K"}
        best_fact: dict[str, Any] | None = None
        best_key: tuple[str, str] | None = None

        for namespace, concept in candidates:
            concept_payload = facts.get(namespace, {}).get(concept, {})
            units = concept_payload.get("units", {})
            for unit_values in units.values():
                for fact in unit_values:
                    filed = fact.get("filed")
                    if not filed or filed > as_of_date:
                        continue
                    if fact.get("form") not in allowed_forms:
                        continue
                    key = (filed, fact.get("end", ""))
                    if best_key is None or key > best_key:
                        best_key = key
                        best_fact = fact
        return best_fact


def create_sec_edgar_client(**kwargs) -> SECEdgarClient:
    return SECEdgarClient(**kwargs)
