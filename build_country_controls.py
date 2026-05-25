from __future__ import annotations

import re
from io import StringIO
from pathlib import Path

import pandas as pd
import pycountry
import requests

ROOT = Path(r"c:\Users\gence\Desktop\BACI_HS92_V202601")
CODES_PATH = ROOT / "country_codes_V202601.csv"
OUT_PATH = ROOT / "country_controls.csv"
OUT_YEARLY_PATH = ROOT / "country_controls_by_year.csv"
WTO_AUDIT_PATH = ROOT / "wto_membership_audit.csv"
WTO_MEMBERS_URL = "https://en.wikipedia.org/wiki/Member_states_of_the_World_Trade_Organization"
YEARS = tuple(range(1995, 2025))
SPECIAL_UNKNOWN_ISO2 = {
    "", "AN", "BL", "BQ", "CS", "CW", "DD", "FK", "IO", "PM", "PU", "SU", "SX", "TF", "YT"
}


def fetch_world_bank_countries() -> pd.DataFrame:
    url = "https://api.worldbank.org/v2/country"
    data = requests.get(url, params={"format": "json", "per_page": 400}, timeout=60).json()[1]
    rows = []
    for r in data:
        rows.append(
            {
                "wb_iso2": str(r.get("iso2Code") or "").upper(),
                "wb_name": str(r.get("name") or ""),
                "wb_region": str((r.get("region") or {}).get("value") or ""),
                "wb_income_group": str((r.get("incomeLevel") or {}).get("value") or ""),
            }
        )
    return pd.DataFrame(rows)


def fetch_restcountries_subregions() -> pd.DataFrame:
    url = "https://restcountries.com/v3.1/all"
    data = requests.get(url, params={"fields": "cca2,cca3,region,subregion"}, timeout=60).json()
    rows = []
    for r in data:
        rows.append(
            {
                "rc_iso2": str(r.get("cca2") or "").upper(),
                "rc_iso3": str(r.get("cca3") or "").upper(),
                "rc_region": str(r.get("region") or ""),
                "rc_subregion": str(r.get("subregion") or ""),
            }
        )
    return pd.DataFrame(rows)


def fetch_world_bank_indicator_latest(indicator_code: str) -> pd.DataFrame:
    url = f"https://api.worldbank.org/v2/country/all/indicator/{indicator_code}"
    payload = requests.get(url, params={"format": "json", "per_page": 20000}, timeout=90).json()[1]

    latest = {}
    for rec in payload:
        iso2 = str((rec.get("country") or {}).get("id") or "").upper()
        val = rec.get("value", None)
        year_str = str(rec.get("date") or "0")
        if not iso2 or val is None:
            continue
        try:
            year = int(year_str)
            num = float(val)
        except Exception:
            continue
        prev = latest.get(iso2)
        if prev is None or year > prev[0]:
            latest[iso2] = (year, num)

    rows = []
    for iso2, (year, num) in latest.items():
        rows.append({"iso2": iso2, f"{indicator_code}_year": year, f"{indicator_code}_value": num})
    return pd.DataFrame(rows)


def quantile_bin(series: pd.Series, labels: tuple[str, str, str]) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(["UNKNOWN"] * len(series), index=series.index)
    q1 = valid.quantile(1 / 3)
    q2 = valid.quantile(2 / 3)

    out = []
    for x in series:
        if pd.isna(x):
            out.append("UNKNOWN")
        elif x <= q1:
            out.append(labels[0])
        elif x <= q2:
            out.append(labels[1])
        else:
            out.append(labels[2])
    return pd.Series(out, index=series.index)


def clean_wto_name(value: str) -> str:
    value = str(value)
    value = re.sub(r"\[.*?\]", "", value)
    value = value.replace("\xa0", " ")
    value = value.strip()
    return re.sub(r"\s+", " ", value)


def extract_year(value: object) -> int | None:
    match = re.search(r"(?:19|20)\d{2}", clean_wto_name(str(value)))
    if not match:
        return None
    return int(match.group(0))


def wto_name_to_iso2(name: str) -> str | None:
    alias = {
        "Bolivia": "BO",
        "Cape Verde": "CV",
        "Congo, Democratic Republic of the": "CD",
        "Congo, Republic of the": "CG",
        "Côte d'Ivoire": "CI",
        "Eswatini": "SZ",
        "Hong Kong, China": "HK",
        "Korea, Republic of": "KR",
        "Lao People's Democratic Republic": "LA",
        "Laos": "LA",
        "Macao, China": "MO",
        "Moldova": "MD",
        "North Macedonia": "MK",
        "Russia": "RU",
        "Saint Kitts and Nevis": "KN",
        "Saint Lucia": "LC",
        "Saint Vincent and the Grenadines": "VC",
        "Tanzania": "TZ",
        "Turkey": "TR",
        "Türkiye": "TR",
        "Venezuela": "VE",
        "Vietnam": "VN",
    }
    if name in alias:
        return alias[name]

    try:
        return pycountry.countries.search_fuzzy(name)[0].alpha_2
    except Exception:
        return None


def fetch_wto_status_lookup() -> tuple[dict[str, dict[str, str | int]], list[str], list[str]]:
    html = requests.get(WTO_MEMBERS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).text
    tables = pd.read_html(StringIO(html))
    members_table = tables[0]
    observers_table = tables[1]

    lookup: dict[str, dict[str, str | int]] = {}
    unresolved_members: list[str] = []
    unresolved_observers: list[str] = []

    for _, row in members_table.iterrows():
        raw_name = row.iloc[0]
        cleaned_name = clean_wto_name(raw_name)
        iso2 = wto_name_to_iso2(cleaned_name)
        if iso2:
            accession_year = extract_year(row.iloc[1])
            gatt_year = extract_year(row.iloc[2])
            effective_year = 1995 if gatt_year is not None else accession_year
            lookup[iso2] = {
                "current_status": "YES",
                "source_name": cleaned_name,
                "status_start_year": int(effective_year) if effective_year is not None else 1995,
                "status_basis": "gatt_founder" if gatt_year is not None else "accession",
            }
        else:
            unresolved_members.append(cleaned_name)

    for _, row in observers_table.iterrows():
        raw_name = row.iloc[0]
        cleaned_name = clean_wto_name(raw_name)
        iso2 = wto_name_to_iso2(cleaned_name)
        if iso2:
            application_year = extract_year(row.iloc[1])
            lookup[iso2] = {
                "current_status": "OBSERVER",
                "source_name": cleaned_name,
                "status_start_year": int(max(1995, application_year)) if application_year is not None else 1995,
                "status_basis": "application",
            }
        else:
            unresolved_observers.append(cleaned_name)

    return lookup, unresolved_members, unresolved_observers


def current_wto_status_for_iso2(iso2: str, wto_lookup: dict[str, dict[str, str | int]]) -> str:
    if iso2 in SPECIAL_UNKNOWN_ISO2:
        return "UNKNOWN"
    record = wto_lookup.get(iso2)
    if record is None:
        return "NO"
    return str(record["current_status"])


def yearly_wto_status_for_iso2(year: int, iso2: str, wto_lookup: dict[str, dict[str, str | int]]) -> str:
    if iso2 in SPECIAL_UNKNOWN_ISO2:
        return "UNKNOWN"
    record = wto_lookup.get(iso2)
    if record is None:
        return "NO"
    start_year = int(record["status_start_year"])
    return str(record["current_status"]) if year >= start_year else "NO"


def fill_wto_membership(
    df: pd.DataFrame,
    wto_lookup: dict[str, dict[str, str | int]],
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    statuses = []
    matched_names = []
    status_start_years = []
    status_basis = []
    for iso2 in df["country_iso2"].fillna("").astype(str).str.upper():
        record = wto_lookup.get(iso2)
        statuses.append(current_wto_status_for_iso2(iso2, wto_lookup))
        matched_names.append(str(record["source_name"]) if record is not None else "")
        status_start_years.append(int(record["status_start_year"]) if record is not None else pd.NA)
        status_basis.append(str(record["status_basis"]) if record is not None else "")

    return (
        pd.Series(statuses, index=df.index),
        pd.Series(matched_names, index=df.index),
        pd.Series(status_start_years, index=df.index, dtype="Int64"),
        pd.Series(status_basis, index=df.index),
    )


def build_yearly_controls(static_controls: pd.DataFrame, wto_lookup: dict[str, dict[str, str | int]]) -> pd.DataFrame:
    yearly_frames: list[pd.DataFrame] = []
    base = static_controls.copy()
    base["country_iso2"] = base["country_iso2"].fillna("").astype(str).str.upper()

    for year in YEARS:
        frame = base.copy()
        frame.insert(1, "year", year)
        frame["wto_member"] = [
            yearly_wto_status_for_iso2(year, iso2, wto_lookup)
            for iso2 in frame["country_iso2"].tolist()
        ]
        yearly_frames.append(frame)

    return pd.concat(yearly_frames, axis=0, ignore_index=True)


def assign_pta_bloc(iso3: str) -> str:
    iso3 = (iso3 or "").upper()

    blocs = {
        "EU": {
            "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC", "HUN",
            "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE"
        },
        "ASEAN": {"BRN", "KHM", "IDN", "LAO", "MYS", "MMR", "PHL", "SGP", "THA", "VNM"},
        "USMCA": {"USA", "CAN", "MEX"},
        "MERCOSUR": {"ARG", "BRA", "PRY", "URY", "BOL"},
        "BRICS": {"BRA", "RUS", "IND", "CHN", "ZAF"},
        "GCC": {"BHR", "KWT", "OMN", "QAT", "SAU", "ARE"},
        "AU": {
            "DZA", "AGO", "BEN", "BWA", "BFA", "BDI", "CMR", "CPV", "CAF", "TCD", "COM", "COG", "COD", "DJI",
            "EGY", "GNQ", "ERI", "SWZ", "ETH", "GAB", "GMB", "GHA", "GIN", "GNB", "CIV", "KEN", "LSO", "LBR",
            "LBY", "MDG", "MWI", "MLI", "MRT", "MUS", "MAR", "MOZ", "NAM", "NER", "NGA", "RWA", "STP", "SEN",
            "SYC", "SLE", "SOM", "ZAF", "SSD", "SDN", "TZA", "TGO", "TUN", "UGA", "ZMB", "ZWE"
        },
    }

    member_of = [name for name, members in blocs.items() if iso3 in members]
    return "|".join(member_of) if member_of else "NONE"


def main() -> None:
    codes = pd.read_csv(CODES_PATH)
    controls = codes[["country_code", "country_name", "country_iso2", "country_iso3", "continent"]].copy()

    wb_countries = fetch_world_bank_countries()
    rc = fetch_restcountries_subregions()

    # Indicators for derived bins.
    gdp = fetch_world_bank_indicator_latest("NY.GDP.MKTP.CD")
    manuf_share = fetch_world_bank_indicator_latest("TX.VAL.MANF.ZS.UN")
    fuel_share = fetch_world_bank_indicator_latest("TX.VAL.FUEL.ZS.UN")
    voice_rank = fetch_world_bank_indicator_latest("VA.PER.RNK")

    controls["country_iso2"] = controls["country_iso2"].fillna("").astype(str).str.upper()
    controls["country_iso3"] = controls["country_iso3"].fillna("").astype(str).str.upper()

    merged = controls.merge(wb_countries, left_on="country_iso2", right_on="wb_iso2", how="left")
    merged = merged.merge(rc, left_on="country_iso2", right_on="rc_iso2", how="left")

    merged = merged.merge(gdp[["iso2", "NY.GDP.MKTP.CD_value"]], left_on="country_iso2", right_on="iso2", how="left")
    merged = merged.merge(manuf_share[["iso2", "TX.VAL.MANF.ZS.UN_value"]], left_on="country_iso2", right_on="iso2", how="left", suffixes=("", "_manuf"))
    merged = merged.merge(fuel_share[["iso2", "TX.VAL.FUEL.ZS.UN_value"]], left_on="country_iso2", right_on="iso2", how="left", suffixes=("", "_fuel"))
    merged = merged.merge(voice_rank[["iso2", "VA.PER.RNK_value"]], left_on="country_iso2", right_on="iso2", how="left", suffixes=("", "_voice"))

    wto_lookup, unresolved_members, unresolved_observers = fetch_wto_status_lookup()

    merged["income_group"] = merged["wb_income_group"].replace({"": "UNKNOWN"}).fillna("UNKNOWN")

    merged["subregion"] = merged["rc_subregion"].replace("", pd.NA)
    merged["subregion"] = merged["subregion"].fillna(merged["wb_region"]).replace({"": "UNKNOWN"}).fillna("UNKNOWN")

    wto_status, wto_source_name, wto_status_start_year, wto_status_basis = fill_wto_membership(merged, wto_lookup)
    merged["wto_member"] = wto_status
    merged["wto_source_name"] = wto_source_name
    merged["wto_status_start_year"] = wto_status_start_year
    merged["wto_status_basis"] = wto_status_basis
    merged["pta_bloc"] = merged["country_iso3"].map(assign_pta_bloc)

    merged["gdp_size_bin"] = quantile_bin(
        merged["NY.GDP.MKTP.CD_value"],
        labels=("small_gdp", "medium_gdp", "large_gdp"),
    )

    # Higher manufacturing export share tends to reflect more diversified export structure.
    manuf = merged["TX.VAL.MANF.ZS.UN_value"]
    merged["export_diversification_bin"] = pd.Series(
        [
            "UNKNOWN" if pd.isna(x) else ("low_diversification" if x < 25 else "medium_diversification" if x < 55 else "high_diversification")
            for x in manuf
        ],
        index=merged.index,
    )

    fuel = merged["TX.VAL.FUEL.ZS.UN_value"]
    merged["resource_dependence_bin"] = pd.Series(
        [
            "UNKNOWN" if pd.isna(x) else ("low_resource_dependence" if x < 10 else "medium_resource_dependence" if x < 35 else "high_resource_dependence")
            for x in fuel
        ],
        index=merged.index,
    )

    va = merged["VA.PER.RNK_value"]
    merged["political_regime_bin"] = pd.Series(
        [
            "UNKNOWN" if pd.isna(x) else ("authoritarian" if x < 33 else "hybrid" if x < 66 else "democratic")
            for x in va
        ],
        index=merged.index,
    )

    out_cols = [
        "country_code",
        "continent",
        "income_group",
        "subregion",
        "wto_member",
        "pta_bloc",
        "gdp_size_bin",
        "export_diversification_bin",
        "resource_dependence_bin",
        "political_regime_bin",
    ]

    out = merged[out_cols].copy()

    # Keep historical/special entities but mark missing controls conservatively.
    for col in out_cols[2:]:
        out[col] = out[col].fillna("UNKNOWN").astype(str)

    out = out.sort_values("country_code").reset_index(drop=True)
    out.to_csv(OUT_PATH, index=False)

    yearly_controls_cols = ["country_code", "country_iso2", *out_cols[1:]]
    yearly_controls = build_yearly_controls(merged[yearly_controls_cols], wto_lookup)
    yearly_controls = yearly_controls.drop(columns=["country_iso2"])
    yearly_controls = yearly_controls.sort_values(["year", "country_code"]).reset_index(drop=True)
    yearly_controls.to_csv(OUT_YEARLY_PATH, index=False)

    audit = merged[
        [
            "country_code",
            "country_name",
            "country_iso2",
            "country_iso3",
            "continent",
            "wto_member",
            "wto_source_name",
            "wto_status_start_year",
            "wto_status_basis",
        ]
    ].copy()
    audit = audit.sort_values(["wto_member", "country_code"]).reset_index(drop=True)
    audit.to_csv(WTO_AUDIT_PATH, index=False)

    print(f"Wrote {OUT_PATH} with {len(out)} rows")
    print(f"Wrote {OUT_YEARLY_PATH} with {len(yearly_controls)} rows")
    print(f"Wrote {WTO_AUDIT_PATH} with {len(audit)} rows")
    for c in out_cols[2:]:
        unknown_share = (out[c] == "UNKNOWN").mean()
        print(f"{c}: UNKNOWN share = {unknown_share:.1%}")
    if unresolved_members:
        print(f"Unresolved WTO member names: {sorted(set(unresolved_members))}")
    if unresolved_observers:
        print(f"Unresolved WTO observer names: {sorted(set(unresolved_observers))}")


if __name__ == "__main__":
    main()
