import re
import pandas as pd


def to_num(series):
    s = series.astype(str)
    s = s.str.replace(r"\(.*?\)", "", regex=True)
    s = s.str.replace(r"[,\s]", "", regex=True)
    s = s.replace({"": None, "-": None, "--": None, ".": None})
    return pd.to_numeric(s, errors="coerce")

def parse_feeder_code(feeder):
    f = str(feeder)
    m = re.search(r"(\d{11})(.{0,3})", f)
    if not m:
        return (None, None)
    prefix, suffix = m.group(1), m.group(2)[:3]
    if re.fullmatch(r"[A-Za-z]{3}", suffix):
        return (prefix + suffix, prefix)
    return (None, prefix)

def cap_outliers(series, limit):
    return series.where(series.abs() <= limit)

def feeder_name(feeder):
    f = str(feeder)
    if "_" in f:
        name = f.rsplit("_", 1)[0].strip()
        return name if name else None
    return None

def clean_name(s):
    return re.sub(r"\s+", " ", str(s).upper().strip())

def normalise_feeder_name(name):
    n = clean_name(name)
    for pat in [r"\bSUB ?STATION FEEDER\b", r"\bSUBSTATION FEEDER\b",
                r"\bSUB ?STATION\b", r"\bSUBSTATION\b", r"\bFEEDER\b",
                r"\bS/S\b", r"\bZPS\b", r"\b33/11 ?KV\b"]:
        n = re.sub(pat, "", n)
    n = re.sub(r"\(.*?\)", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n

import numpy as np
KEEP_COLS = [
    "acct_id", "div_code", "div name", "sdo_code", "feeder", "substation",
    "consumption_curr_mnth", "consumption_prev_mnth", "supply_voltage",
    "connection_type", "bill_units_prepaid", "multiply_factor", "con_status",
    "bill_basis", "meter_status", "mtr_no_recorded", "met_faulty_cnt",
    "inf_bill", "manul_bill_excep",
    "current_assessment", "billed_amount", "pay_amt", "total_pay_amt",
    "pay_date", "payment_mode", "arrear", "total_outstanding",
    "lpsc", "current_cycle_lpsc",
]

UNIT_CAP = 5e5
RS_CAP = 5e6
LT_VOLTAGES = ["0.230kV", "0.400kV"]
ESTIMATED_BASES = ["PROV", "ASS", "CEIL"]


def load_master(path):
    all_cols = pd.read_csv(path, nrows=0).columns.tolist()
    use = [c for c in KEEP_COLS if c in all_cols]
    return pd.read_csv(path, usecols=use, dtype=str, on_bad_lines="skip")


def clean_master(m):
    parsed = m["feeder"].map(parse_feeder_code)
    m["feeder_code"] = parsed.map(lambda x: x[0])
    m["ss_code"] = parsed.map(lambda x: x[1])

    num_cols = ["consumption_curr_mnth", "consumption_prev_mnth", "bill_units_prepaid",
                "current_assessment", "billed_amount", "pay_amt", "total_pay_amt",
                "arrear", "total_outstanding", "lpsc", "current_cycle_lpsc"]
    for c in num_cols:
        if c in m.columns:
            m[c] = to_num(m[c])

    m["current_assessment"] = cap_outliers(m["current_assessment"], RS_CAP)
    m["billed_amount"] = cap_outliers(m["billed_amount"], RS_CAP)
    m["consumption_curr_mnth"] = cap_outliers(m["consumption_curr_mnth"], UNIT_CAP)

    m["supply_voltage"] = m["supply_voltage"].astype(str).str.strip()
    m["LT"] = m["supply_voltage"].isin(LT_VOLTAGES)

    m["connection_type"] = m["connection_type"].astype(str).str.upper().str.strip()
    is_pp = m["connection_type"] == "PREPAID"
    m["prepaid"] = is_pp
    m["units"] = np.where(
        is_pp & m["bill_units_prepaid"].notna() & (m["bill_units_prepaid"] > 0),
        m["bill_units_prepaid"], m["consumption_curr_mnth"])

    m["con_status"] = m["con_status"].astype(str).str.strip()
    m["meter_status"] = m["meter_status"].astype(str).str.strip()
    m["bill_basis"] = m["bill_basis"].astype(str).str.strip()

    m["in_service"] = m["con_status"].str.contains("Service", case=False, na=False)
    m["theft_suspect"] = m["in_service"] & (m["units"] == 0)
    m["estimated_bill"] = m["bill_basis"].isin(ESTIMATED_BASES)
    m["faulty_meter"] = m["meter_status"] == "F"
    m["no_meter"] = m["meter_status"].isin(["nan", "None", ""]) | m["meter_status"].isna()
    return m

def load_energy(path):
    en = pd.read_csv(path, dtype=str)
    en["dt"] = en["dt"].astype(str).str.strip()
    fr = en[en["dt"] == "--"].copy()
    fr["input_kwh"] = to_num(fr["Feeder Consumption"])
    fr["fname_norm"] = fr["feeder"].map(normalise_feeder_name)
    fr["div_name_e"] = fr["Division"].map(clean_name)
    return fr


def compute_metrics(m, energy, feeder_map):
    m = m.copy()
    m["fname_norm"] = m["feeder_code"].map(
        lambda c: normalise_feeder_name(feeder_map[c]) if c in feeder_map else None)

    valid = energy[energy["input_kwh"] > 0]
    matched = set(m["fname_norm"].dropna()) & set(valid["fname_norm"])
    input_matched = valid.loc[valid["fname_norm"].isin(matched), "input_kwh"].sum()
    lt_billed = m.loc[m["LT"] & m["fname_norm"].isin(matched), "units"].sum()
    billing_eff = lt_billed / input_matched * 100 if input_matched else np.nan

    demand = m["current_assessment"].clip(lower=0).sum()
    collected = np.minimum(m["pay_amt"].fillna(0),
                           m["current_assessment"].clip(lower=0).fillna(0)).sum()
    collection_eff = collected / demand * 100 if demand else np.nan

    pos_bill = m.loc[m["billed_amount"] > 0, "billed_amount"].sum()
    coll_dues = m["total_pay_amt"].clip(lower=0).sum() / pos_bill * 100 if pos_bill else np.nan

    be, ce = billing_eff / 100, collection_eff / 100
    atc = (1 - be * ce) * 100

    return {
        "billing_eff_pct": round(billing_eff, 1),
        "collection_eff_pct": round(collection_eff, 1),
        "collection_dues_pct": round(coll_dues, 1),
        "atc_loss_pct": round(atc, 1),
        "input_matched_mu": round(input_matched / 1e6, 1),
        "lt_billed_mu": round(lt_billed / 1e6, 1),
        "demand_cr": round(demand / 1e7, 1),
        "collected_cr": round(collected / 1e7, 1),
        "theft_suspects": int(m["theft_suspect"].sum()),
        "estimated_bills": int(m["estimated_bill"].sum()),
        "no_meter": int(m["no_meter"].sum()),
        "faulty_meters": int(m["faulty_meter"].sum()),
        "prepaid": int(m["prepaid"].sum()),
        "outstanding_cr": round(m["total_outstanding"].sum() / 1e7, 0),
        "lpsc_cr": round(m["lpsc"].sum() / 1e7, 0),
        "zero_meter_feeders": int((energy["input_kwh"].fillna(0) == 0).sum()),
        "matched_feeders": len(matched),
    }

def full_month_analysis(m, energy, feeder_map, div_map):
    m = m.copy()
    m["fname_norm"] = m["feeder_code"].map(
        lambda c: normalise_feeder_name(feeder_map[c]) if c in feeder_map else None)
    m["collected"] = np.minimum(m["pay_amt"].fillna(0),
                                m["current_assessment"].clip(lower=0).fillna(0))

    # ---- division table ----
    dg = m.groupby("div_code")
    div = pd.DataFrame({
        "consumers": dg.size(),
        "demand": dg["current_assessment"].apply(lambda s: s.clip(lower=0).sum()),
        "collected": dg["collected"].sum(),
        "lt_billed_kwh": dg.apply(lambda x: x.loc[x["LT"], "units"].sum(), include_groups=False),
        "theft_suspects": dg["theft_suspect"].sum(),
        "estimated_bills": dg["estimated_bill"].sum(),
        "no_meter": dg["no_meter"].sum(),
        "outstanding": dg["total_outstanding"].sum(),
    })
    div["coll_eff"] = (div["collected"] / div["demand"].clip(lower=1) * 100).clip(upper=100)
    div["div_name"] = div.index.map(div_map)

    div_input = energy[energy["input_kwh"] > 0].groupby("div_name_e")["input_kwh"].sum()
    div["energy_name"] = div["div_name"].map(lambda n: DIV_BRIDGE.get(n, clean_name(str(n))))
    div["input_kwh"] = div["energy_name"].map(div_input)
    div["billing_eff"] = (div["lt_billed_kwh"] / div["input_kwh"] * 100).clip(upper=100)
    div["atc_loss"] = (1 - (div["billing_eff"]/100) * (div["coll_eff"]/100)) * 100
    div["outstanding_cr"] = (div["outstanding"] / 1e7).round(1)

    # ---- feeder table ----
    einp = energy[energy["input_kwh"] > 0].groupby("fname_norm")["input_kwh"].sum()
    fg = m.groupby("fname_norm")
    feeder = pd.DataFrame({
        "consumers": fg.size(),
        "lt_billed_kwh": fg.apply(lambda x: x.loc[x["LT"], "units"].sum(), include_groups=False),
        "theft_suspects": fg["theft_suspect"].sum(),
        "demand": fg["current_assessment"].apply(lambda s: s.clip(lower=0).sum()),
        "collected": fg["collected"].sum(),
    })
    feeder["input_kwh"] = einp
    feeder = feeder[feeder["input_kwh"].notna() & (feeder["input_kwh"] > 0)].copy()
    feeder["billing_eff"] = (feeder["lt_billed_kwh"] / feeder["input_kwh"] * 100).clip(upper=100)
    feeder["coll_eff"] = (feeder["collected"] / feeder["demand"].clip(lower=1) * 100).clip(upper=100)
    feeder["atc_loss"] = (1 - (feeder["billing_eff"]/100) * (feeder["coll_eff"]/100)) * 100
    feeder["kwh_per_consumer"] = feeder["input_kwh"] / feeder["consumers"]
    feeder = feeder[(feeder["consumers"] >= 50) & (feeder["kwh_per_consumer"] < 50000)
                    & (feeder["input_kwh"] >= 1e5)]
    feeder["feeder"] = feeder.index.map(
        lambda x: next((feeder_map[c] for c in feeder_map
                        if normalise_feeder_name(feeder_map[c]) == x), x))

    # ---- causes ----
    reasons = (m["manul_bill_excep"].dropna().astype(str).str.strip()
               .replace({"": np.nan, "nan": np.nan, "None": np.nan}).dropna()
               .value_counts().head(10))
    pm = (m["payment_mode"].dropna().astype(str).str.upper().str.strip()
          .replace({"": np.nan, "NAN": np.nan}).dropna().value_counts().head(8))

    return {
        "divisions": div.sort_values("atc_loss", ascending=False),
        "feeders": feeder.sort_values("atc_loss", ascending=False),
        "reasons": reasons,
        "payment_modes": pm,
    }

DIV_BRIDGE = {
    "AALOO MANDI": "ALOOMANDI",
    "ZAREEB CHOUKI": "ZARIB CHAUKI",
    "WORLDBANK BARRA": "WORLD BANK BARA",
    "DAHELI SUJANPUR": "DEHLI SUJANPUR",
    "HARRIS GANJ": "HARISH GANJ",
}

def month_causes(m, div_map):
    n = len(m)
    overview = {
        "consumers": n,
        "in_service": int(m["in_service"].sum()),
        "theft_suspects": int(m["theft_suspect"].sum()),
        "estimated_bills": int(m["estimated_bill"].sum()),
        "no_meter": int(m["no_meter"].sum()),
        "faulty_meters": int(m["faulty_meter"].sum()),
        "prepaid": int(m["prepaid"].sum()),
        "cash_payers": int(m["payment_mode"].astype(str).str.upper().str.strip().eq("CASH").sum()),
        "consumers_with_arrears": int((m["total_outstanding"] > 0).sum()),
        "outstanding_cr": round(m["total_outstanding"].sum()/1e7, 0),
        "lpsc_cr": round(m["lpsc"].sum()/1e7, 0),
    }
    dg = m.groupby("div_code")
    by_div = pd.DataFrame({
        "theft_suspects": dg["theft_suspect"].sum(),
        "estimated_bills": dg["estimated_bill"].sum(),
        "no_meter": dg["no_meter"].sum(),
        "consumers": dg.size(),
    })
    by_div["div_name"] = by_div.index.map(div_map)
    by_div["theft_pct"] = (by_div["theft_suspects"] / by_div["consumers"] * 100).round(1)
    by_div = by_div.sort_values("theft_suspects", ascending=False)
    return overview, by_div