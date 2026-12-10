"""Rebuild labelled Queens training data and verify the course counts."""

from pathlib import Path
from statistics import median
from zipfile import ZipFile

import pandas as pd

from features import FEATURES, RAW_FIELDS, build_features, zip_code

KEY = ["borough", "block", "lot"]
EXPECTED = {
    "2024 eligible": 7651, "2025 joined": 7908, "2025 labelled": 7894,
    "Jan–Jun rows": 3750, "Jan–Jun positives": 2030,
    "Jul–Dec rows": 4144, "Jul–Dec positives": 2200,
}
RAW = Path("data/raw")
OUTPUT = Path("data/labelled.csv")


def read_sales(path, year):
    preview = pd.read_excel(path, header=None, nrows=15)
    header = preview.index[preview.iloc[:, 0].astype(str).str.strip().eq("BOROUGH")].item()
    sales = pd.read_excel(path, header=header).drop_duplicates()
    sales.columns = sales.columns.str.strip().str.lower()
    sales["sale price"] = pd.to_numeric(sales["sale price"], errors="coerce")
    sales["sale date"] = pd.to_datetime(sales["sale date"], errors="coerce").dt.normalize()
    eligible = (
        sales["building class category"].astype(str).str.strip().str[:2].isin(["01", "02", "03"])
        & sales["sale price"].ge(10000)
        & sales["sale date"].dt.year.eq(year)
        & sales["borough"].eq(4)
    )
    return sales.loc[eligible, KEY + ["sale date", "sale price"]]


def read_lots(path):
    with ZipFile(path) as archive, archive.open("pluto_24v2.csv") as csv:
        lots = pd.read_csv(csv, usecols=["borocode", "block", "lot", *RAW_FIELDS])
    lots = lots.loc[lots["borocode"].eq(4)].rename(columns={"borocode": "borough"}).copy()
    lots["comparison_zip"] = lots["zipcode"].map(zip_code)
    return lots


def join_sales(sales, lots):
    joined = sales.merge(lots, on=KEY, validate="many_to_one")
    return joined.dropna(subset=["comparison_zip"])


def sale_labels(history):
    records = []
    for _, group in history.groupby("comparison_zip"):
        group = group.sort_values("sale date")
        dates = pd.DatetimeIndex(group["sale date"])
        prices = group["sale price"].tolist()
        for sale in group.loc[group["sale date"].dt.year.eq(2025)].to_dict("records"):
            day = sale["sale date"]
            start = dates.searchsorted(day - pd.DateOffset(months=12), side="left")
            end = dates.searchsorted(day, side="left")
            if end - start < 20:
                continue
            iso_date = day.date().isoformat()
            record = {name: sale[name] for name in KEY}
            record.update({"sale_date": iso_date, "label": int(sale["sale price"] > median(prices[start:end])),
                           "comparison_count": end - start})
            record.update(build_features(sale, iso_date))
            record.update({f"pluto_{field}": sale[field] for field in RAW_FIELDS})
            records.append(record)
    return pd.DataFrame(records).sort_values(["sale_date", *KEY], kind="stable")


def main():
    lots = read_lots(RAW / "nyc_pluto_24v2_csv.zip")
    history = join_sales(read_sales(RAW / "2024_queens.xlsx", 2024), lots)
    targets = join_sales(read_sales(RAW / "2025_queens.xlsx", 2025), lots)
    labelled = sale_labels(pd.concat([history, targets], ignore_index=True))
    early = labelled["sale_date"].lt("2025-07-01")
    counts = {
        "2024 eligible": len(history), "2025 joined": len(targets), "2025 labelled": len(labelled),
        "Jan–Jun rows": int(early.sum()), "Jan–Jun positives": int(labelled.loc[early, "label"].sum()),
        "Jul–Dec rows": int((~early).sum()), "Jul–Dec positives": int(labelled.loc[~early, "label"].sum()),
    }
    for name, value in counts.items():
        print(f"{name}: {value:,} (expected {EXPECTED[name]:,})")
    if counts != EXPECTED:
        raise SystemExit("Reference counts differ. Investigate before training.")
    OUTPUT.parent.mkdir(exist_ok=True)
    labelled.to_csv(OUTPUT, index=False)
    print(f"All reference counts passed. Wrote {OUTPUT} with {len(FEATURES)} model features.")


if __name__ == "__main__":
    main()
