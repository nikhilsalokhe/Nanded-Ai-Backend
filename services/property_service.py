"""Property lookups for the login steps (project → building → floor → unit → customer).

All values come from the customer collection. Names are the keys, because ProjectId, BuildingId
and FloorId are 0 in every record of the source data. Every selection is validated here, on the server.

Some projects (e.g. the RHYTHM row houses) record no floor: FloorName is "" and units are plain numbers.
A blank floor is represented by NO_FLOOR (""), so such units are selected by project, building and unit.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from database import mongodb
from services import mongo_adapter
from services.models import CustomerRecord

_LEVEL = re.compile(r"(\d+)")
_CHUNKS = re.compile(r"(\d+)")
NO_FLOOR = ""


def _floor_key(name: str) -> tuple[int, str]:
    m = _LEVEL.search(name)
    return (int(m.group(1)) if m else 10_000, name)


def _unit_key(name: str) -> list:
    """Natural order: A-101 < A-102 < A-1001, and 2 < 10 for plain unit numbers."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part.lower()) for part in _CHUNKS.split(name) if part]


def _properties() -> list[dict[str, str]]:
    projection = {"ProjectName": 1, "BuildingName": 1, "WingName": 1, "FloorName": 1, "UnitName": 1,
                  "CustomerDetails.Unit_Name": 1}
    return [mongo_adapter.property_of(doc) for doc in mongodb.customers().find({}, projection)]


def _building_label(p: dict[str, str]) -> str:
    return f"{p['building']} - {p['wing']}" if p["wing"] else p["building"]


def projects() -> list[str]:
    return sorted({p["project"] for p in _properties() if p["project"]})


def buildings(project: str) -> list[str]:
    return sorted({_building_label(p) for p in _properties() if p["project"] == project and p["building"]})


def _in_building(project: str, building: str) -> list[dict[str, str]]:
    return [p for p in _properties() if p["project"] == project and _building_label(p) == building and p["unit"]]


def floors(project: str, building: str) -> list[str]:
    names = {p["floor"] for p in _in_building(project, building) if p["floor"]}
    return sorted(names, key=_floor_key)


def has_units_without_floor(project: str, building: str) -> bool:
    return any(not p["floor"] for p in _in_building(project, building))


def floor_is_valid(project: str, building: str, floor: str) -> bool:
    if floor == NO_FLOOR:
        return has_units_without_floor(project, building)
    return floor in floors(project, building)


def units(project: str, building: str, floor: str = NO_FLOOR) -> list[str]:
    """Units on a floor; with floor "" the units that have no floor recorded."""
    names = {p["unit"] for p in _in_building(project, building) if p["floor"] == floor}
    return sorted(names, key=_unit_key)


def find_customers(project: str, building: str, floor: str, unit: str) -> list[dict[str, Any]]:
    """Customer documents for an exact property selection (password excluded).
    Matching is done on the cleaned values, so a blank, null or missing FloorName all mean "no floor"."""
    matches = []
    for doc in mongodb.customers().find({"ProjectName": project}, mongo_adapter.CUSTOMER_PROJECTION):
        p = mongo_adapter.property_of(doc)
        if _building_label(p) == building and p["floor"] == floor and p["unit"] == unit:
            matches.append(doc)
    return matches


def _unit_norm(name: str) -> str:
    """Typed unit numbers are matched loosely: case, spaces and dashes are ignored ("a 101" == "A-101")."""
    return re.sub(r"[\s\-_/]", "", name).upper()


def find_customers_by_unit(project: str, unit: str) -> list[dict[str, Any]]:
    """Customer documents in `project` whose unit matches a typed unit number (password excluded)."""
    wanted = _unit_norm(unit)
    if not wanted:
        return []
    matches = []
    for doc in mongodb.customers().find({"ProjectName": project}, mongo_adapter.CUSTOMER_PROJECTION):
        p = mongo_adapter.property_of(doc)
        if p["unit"] and _unit_norm(p["unit"]) == wanted:
            matches.append(doc)
    return matches


def load_customer(sale_id: int) -> Optional[CustomerRecord]:
    doc = mongodb.customers().find_one({"SaleId": sale_id}, mongo_adapter.CUSTOMER_PROJECTION)
    return mongo_adapter.to_record(doc) if doc else None


def load_customer_doc(sale_id: int) -> Optional[dict[str, Any]]:
    return mongodb.customers().find_one({"SaleId": sale_id}, mongo_adapter.CUSTOMER_PROJECTION)
