"""
Resilient supplier portfolio challenge: download the data and build the instances.

One script, two steps:

 1. Download from the IBGE SIDRA API (PAM, table 1612) the planted area (variable 109)
    and the production (variable 214) of beans (2702), cassava (2708) and maize (2711)
    for every microregion of Pernambuco and Paraiba, 1990-2024, and save them as
        pam_microregions_PE_PB_1990_2024.csv
    It also downloads the 2024 production value (variable 215) by state, to get the
    producer price of each crop (R$/kg = value / quantity).
 2. Build the three instances from that CSV:
        instance_small.xlsx    12 suppliers  (toy instance)
        instance_medium.xlsx   26 suppliers
        full_database.xlsx     all eligible suppliers (>= 500 ha planted, mean 2020-2024)
    Each instance has the sheets info, suppliers and relative_deviation.

Usage:   python build_instances.py             download, then build
         python build_instances.py --offline   build from the CSV already in this folder
If the download fails (no internet), the script says so and uses the CSV in this folder.

Needs:   numpy and openpyxl (pip install numpy openpyxl). The download uses only the
         Python standard library and the public SIDRA API (no key).
"""

import argparse, csv, json, os, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "pam_microregions_PE_PB_1990_2024.csv")
YEARS = np.arange(1990, 2025)
CROPS = ["beans", "maize", "cassava"]

# ----------------------------------------------------------------- assumptions
PHI = 0.05  # share of the expected production value offered to the programme
UNIT = 10.0  # 1 supply unit = R$ 10 thousand per year
AREA_MIN = 500.0  # ha planted (mean 2020-2024) for a supplier to be eligible

# producer price 2024 = production value / quantity (PAM 2024, SIDRA 1612, by state), R$/kg
PRICE_2024 = {  # fallback values, replaced by the downloaded ones when the API answers
    ("PE", "beans"): 277982 / 59045,
    ("PE", "cassava"): 599734 / 650629,
    ("PE", "maize"): 112524 / 96033,
    ("PB", "beans"): 88506 / 19119,
    ("PB", "cassava"): 160977 / 164972,
    ("PB", "maize"): 62250 / 47842,
}
PRICE = dict(PRICE_2024)

# ----------------------------------------------------------------- download (SIDRA API)
API = "https://apisidra.ibge.gov.br/values"
PRODUCTS = {"2702": "beans", "2708": "cassava", "2711": "maize"}
STATES = {"25": "PB", "26": "PE"}


def sidra(path):
    """GET one SIDRA query and return its rows as dicts keyed by the header labels."""
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"{API}/{path}", headers={"User-Agent": "python-urllib"}
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                rows = json.loads(r.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    head = rows[0]
    return [{head[k]: v for k, v in row.items()} for row in rows[1:]]


def code_col(row, prefix):
    return next(k for k in row if k.startswith(prefix) and k.endswith("(Código)"))


def download():
    """Download the raw series and the 2024 prices; write RAW and update PRICE."""
    table = {}
    for prod, crop in PRODUCTS.items():  # one query per crop keeps each answer small
        for row in sidra(f"t/1612/n9/in%20n3%2026,25/v/109,214/p/1990-2024/c81/{prod}"):
            micro = row[code_col(row, "Microrregião")]
            name, uf = row[code_col(row, "Microrregião")[: -len(" (Código)")]].rsplit(
                " - ", 1
            )
            year = int(row["Ano (Código)"])
            var = {"109": "area", "214": "prod"}[row["Variável (Código)"]]
            table.setdefault((micro, crop), {"name": name, "uf": uf}).setdefault(
                year, {}
            )[var] = row["Valor"]
    with open(RAW, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "microregion_code",
                "microregion",
                "state",
                "crop",
                "year",
                "planted_area_ha",
                "production_t",
            ]
        )
        kept = 0
        for micro, crop in sorted(table, key=lambda k: (k[0], k[1])):
            d = table[(micro, crop)]
            areas = [d.get(int(a), {}).get("area", "...") for a in YEARS]
            if not any(
                a not in ("-", "...", "..", "X", "") and float(a) > 0 for a in areas
            ):
                continue  # never planted: not a candidate supplier
            kept += 1
            for a in YEARS:
                v = d.get(int(a), {})
                w.writerow(
                    [
                        micro,
                        d["name"],
                        d["uf"],
                        crop,
                        int(a),
                        v.get("area", "..."),
                        v.get("prod", "..."),
                    ]
                )
    print(f"downloaded {kept} series -> {os.path.basename(RAW)}")
    for row in sidra("t/1612/n3/26,25/v/214,215/p/2024/c81/2702,2708,2711"):
        uf = STATES[row[code_col(row, "Unidade da Federação")]]
        crop = PRODUCTS[row[code_col(row, "Produto")]]
        PRICE.setdefault("_raw", {}).setdefault((uf, crop), {})[
            row["Variável (Código)"]
        ] = float(row["Valor"])
    for (uf, crop), v in PRICE.pop("_raw").items():
        PRICE[(uf, crop)] = v["215"] / v["214"]  # R$ thousand / t = R$/kg
    print(
        "producer prices 2024 (R$/kg):",
        {f"{u}-{c}": round(p, 2) for (u, c), p in sorted(PRICE.items())},
    )


MESO = {}
for c in range(26001, 26005):
    MESO[str(c)] = "Sertão (PE)"
for c in range(26005, 26007):
    MESO[str(c)] = "São Francisco (PE)"
for c in range(26007, 26013):
    MESO[str(c)] = "Agreste (PE)"
for c in range(26013, 26016):
    MESO[str(c)] = "Mata (PE)"
for c in range(26016, 26020):
    MESO[str(c)] = "Metropolitana (PE)"
for c in range(25001, 25008):
    MESO[str(c)] = "Sertão (PB)"
for c in range(25008, 25012):
    MESO[str(c)] = "Borborema (PB)"
for c in range(25012, 25020):
    MESO[str(c)] = "Agreste (PB)"
for c in range(25020, 25024):
    MESO[str(c)] = "Mata (PB)"

# instance definitions
SMALL_MICRO = [
    "26001",
    "26003",
    "26008",
    "26011",
]  # Araripina, Pajeú, Vale do Ipojuca, Garanhuns
QUOTAS = {"small": (1, 1, 2), "medium": (2, 2, 3), "full": (5, 5, 5)}


def parse(s):
    if s in ("...", "..", "X", ""):
        return np.nan  # not available
    if s == "-":
        return 0.0  # absolute zero
    return float(s)


def load_series():
    raw = {}
    with open(RAW, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        k = (r["microregion_code"], r["crop"])
        d = raw.setdefault(
            k, {"name": r["microregion"], "state": r["state"], "A": {}, "Q": {}}
        )
        d["A"][int(r["year"])] = parse(r["planted_area_ha"])
        d["Q"][int(r["year"])] = parse(r["production_t"])
    S = {}
    for k, d in raw.items():
        A = np.array([d["A"][a] for a in YEARS])
        Q = np.array([d["Q"][a] for a in YEARS])
        ok = (A > 0) & ~np.isnan(Q)  # year with planting and reported production
        if ok.sum() < 3:
            continue  # too few observations to fit a quadratic trend
        y = np.full(len(YEARS), np.nan)
        y[ok] = Q[ok] / A[ok]  # t per PLANTED ha (total loss -> 0)
        t = (YEARS - 2007) / 17.0
        trend = np.polyval(np.polyfit(t[ok], y[ok], 2), t)  # quadratic trend
        trend = np.maximum(trend, 0.25 * np.nanmean(y))
        dev = y / trend - 1  # relative deviation from trend
        recent = A[-5:][~np.isnan(A[-5:])]
        area = float(recent.mean()) if recent.size else 0.0  # no recent data -> not planted
        yld = float(np.mean(trend[-5:]))
        price = PRICE[(d["state"], k[1])]
        value = area * yld * price  # R$ thousand per year
        S[k] = dict(
            id=f"{k[0]}-{k[1]}",
            microregion=d["name"],
            ibge_code=k[0],
            state=d["state"],
            mesoregion=MESO[k[0]],
            crop=k[1],
            A=A,
            Q=Q,
            y=y,
            trend=trend,
            dev=dev,
            area=area,
            yld=yld,
            price=price,
            value=value,
            mu=int(round(PHI * value / UNIT)),
            valid=int(ok.sum()),
            eligible=area >= AREA_MIN,
        )
    return S


def r6(v):
    return None if np.isnan(v) else round(float(v), 6)


def supplier_record(s, history=True):
    loss = np.nan_to_num(np.minimum(s["dev"], 0.0), nan=0.0)
    rec = dict(
        id=s["id"],
        microregion=s["microregion"],
        ibge_code=s["ibge_code"],
        state=s["state"],
        mesoregion=s["mesoregion"],
        crop=s["crop"],
        expected_supply=s["mu"],
        planted_area_ha_2020_2024=round(s["area"]),
        trend_yield_t_per_ha=round(s["yld"], 3),
        producer_price_R_per_kg_2024=round(s["price"], 2),
        production_value_R_thousand=round(s["value"]),
        valid_years=s["valid"],
        years_with_loss_over_50pct=int((loss < -0.5).sum()),
        worst_year=int(YEARS[np.argmin(loss)]),
        worst_deviation=round(float(loss.min()), 3),
    )
    if history:
        rec["relative_deviation"] = [r6(v) for v in s["dev"]]
    return rec


def write_instance(S, keys, quotas, name, description):
    keys = sorted(keys, key=lambda k: (CROPS.index(k[1]), k[0]))
    out = dict(
        name=name,
        description=description,
        n_suppliers=len(keys),
        quota_per_crop=dict(zip(CROPS, quotas)),
        supply_unit="R$ 10 thousand per year (5% of the expected production value)",
        years=YEARS.tolist(),
        relative_deviation_definition="yield per planted ha / quadratic trend - 1; null = no planting or no data",
        suppliers=[supplier_record(S[k]) for k in keys],
    )
    path = os.path.join(HERE, f"{name}.xlsx")
    write_xlsx(out, path)
    return path, out


def write_xlsx(out, path):
    """Write one instance as a spreadsheet (needs openpyxl)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "info"
    rows = [
        ("name", out["name"]),
        ("description", out["description"]),
        ("n_suppliers", out["n_suppliers"]),
        ("supply_unit", out["supply_unit"]),
        ("relative_deviation", out["relative_deviation_definition"]),
        (),
        ("crop", "quota (suppliers to contract)"),
    ]
    rows += [(c, k) for c, k in out["quota_per_crop"].items()]
    for r in rows:
        ws.append(list(r))
    ws["A7"].font = ws["B7"].font = Font(bold=True)
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 90
    ws = wb.create_sheet("suppliers")
    cols = [k for k in out["suppliers"][0] if k != "relative_deviation"]
    ws.append(cols)
    for sup in out["suppliers"]:
        ws.append([sup[k] for k in cols])
    ws = wb.create_sheet("relative_deviation")
    ws.append(["id"] + out["years"])
    for sup in out["suppliers"]:
        ws.append([sup["id"]] + sup["relative_deviation"])
    for name in ("suppliers", "relative_deviation"):
        for cell in wb[name][1]:
            cell.font = Font(bold=True)
        wb[name].freeze_panes = "B2"
    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument(
        "--offline",
        action="store_true",
        help="skip the download and use the CSV in this folder",
    )
    args = ap.parse_args()
    if not args.offline:
        try:
            download()
        except Exception as e:
            if not os.path.exists(RAW):
                raise SystemExit(
                    f"download failed ({e}) and there is no {os.path.basename(RAW)} to fall back on"
                )
            print(
                f"download failed ({e.__class__.__name__}: {e}); using the existing {os.path.basename(RAW)}"
            )
    S = load_series()
    eligible = [k for k in S if S[k]["eligible"]]
    pe = [k for k in eligible if k[0].startswith("26")]
    small = [(m, c) for m in SMALL_MICRO for c in CROPS]
    medium = sorted(pe, key=lambda k: -S[k]["value"])[:26]
    for keys, name, desc in [
        (
            small,
            "instance_small",
            "Toy instance: 4 microregions of Pernambuco (2 Sertão, 2 Agreste) x 3 crops",
        ),
        (
            medium,
            "instance_medium",
            "The 26 largest eligible suppliers of Pernambuco by expected production value",
        ),
        (
            eligible,
            "full_database",
            "All eligible suppliers of Pernambuco and Paraíba (>= 500 ha planted, mean 2020-2024)",
        ),
    ]:
        q = QUOTAS[name.split("_")[-1]] if name != "full_database" else QUOTAS["full"]
        path, out = write_instance(S, keys, q, name, desc)
        n = {c: sum(1 for s in out["suppliers"] if s["crop"] == c) for c in CROPS}
        print(
            f"{os.path.basename(path)}: {out['n_suppliers']} suppliers {n}, quotas {out['quota_per_crop']}"
        )
    print(f"{len(S)} raw series, {len(eligible)} eligible")


if __name__ == "__main__":
    main()
