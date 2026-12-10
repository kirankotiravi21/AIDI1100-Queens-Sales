"""PLUTO feature transformation shared by training and serving."""

from datetime import date
from math import isfinite

FEATURES = ("zipcode", "building_class", "lot_area", "residential_units", "building_age")
RAW_FIELDS = ("zipcode", "bldgclass", "lotarea", "unitsres", "yearbuilt")


def positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) and number > 0 else None


def zip_code(value):
    number = positive_number(value)
    if number is not None and number.is_integer() and 10000 <= number <= 99999:
        return str(int(number))
    return None


def build_features(lot, sale_date):
    year = date.fromisoformat(sale_date).year
    built = positive_number(lot["yearbuilt"])
    building_class = lot["bldgclass"]
    return {
        "zipcode": zip_code(lot["zipcode"]),
        "building_class": str(building_class).strip() if isinstance(building_class, str) else None,
        "lot_area": positive_number(lot["lotarea"]),
        "residential_units": positive_number(lot["unitsres"]),
        "building_age": int(year - built) if built and built.is_integer() and built <= year else None,
    }
