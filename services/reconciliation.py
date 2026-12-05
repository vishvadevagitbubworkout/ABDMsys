"""Deterministic reconciliation for synthetic hospital records."""
from datetime import datetime

from services.dataset_registry import CATEGORY_REGISTRY


def reconcile_patient_records(result: dict) -> dict:
    """Return a shallow copy with chronologically sorted records and conflicts.

    Original record values and identifiers are preserved. No clinical conflict
    is automatically resolved.
    """
    reconciled = dict(result)
    records_by_category = {}
    for category, records in result.get("records", {}).items():
        date_field = CATEGORY_REGISTRY[category]["date_field"]
        records_by_category[category] = sorted(
            [dict(record) for record in records],
            key=lambda record: _sort_date(record.get(date_field)),
        )
    reconciled["records"] = records_by_category

    medication_groups = {}
    for record in records_by_category.get("medications", []):
        name = str(record.get("medication_name", "")).strip().casefold()
        dosage = str(record.get("dosage", "")).strip()
        if name and dosage:
            medication_groups.setdefault(name, []).append({
                "medication": record.get("medication_name"),
                "dosage": dosage,
                "date": record.get("start_date"),
                "start_date": record.get("start_date"),
                "hospital": record.get("hospital"),
                "source_id": f"medications:{record.get('medication_id')}",
                "status": record.get("medication_status"),
            })

    conflicts = []
    for name, entries in medication_groups.items():
        if len({entry["dosage"] for entry in entries}) > 1:
            conflicts.append({
                "medication_key": name,
                "records": entries,
                "message": "Different dosages are recorded. Do not infer which is current; clinician review is required.",
            })
    reconciled["reconciliation"] = {
        "chronological": True,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
    }
    return reconciled


def _sort_date(value):
    if not isinstance(value, str):
        return datetime.min
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed
        return parsed.replace(tzinfo=None)
    except ValueError:
        return datetime.min
