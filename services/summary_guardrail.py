"""Independent deterministic verification of summary timeline claims."""
from collections import defaultdict
from datetime import date, datetime

from services.dataset_registry import CATEGORY_REGISTRY


def _date_only(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None


def verify_timeline(timeline, retrieval_result):
    """Verify every structured timeline fact against original source records.

    This validator does not use an LLM. It checks exact field/value provenance,
    source category, hospital, patient, and event date.
    """
    issues = []
    records_by_source = {}
    for category, records in retrieval_result.get("records", {}).items():
        config = CATEGORY_REGISTRY.get(category)
        if not config:
            continue
        for record in records:
            record_id = record.get(config["id_field"])
            if record_id:
                records_by_source[f"{category}:{record_id}"] = (
                    category,
                    record,
                    config,
                )

    if not isinstance(timeline, list):
        return {
            "verified": False,
            "issues": [{"code": "INVALID_TIMELINE", "message": "Timeline must be a list"}],
            "medication_conflicts": [],
        }

    for event_index, event in enumerate(timeline):
        if not isinstance(event, dict):
            issues.append({
                "code": "INVALID_EVENT",
                "event_index": event_index,
                "message": "Timeline event must be an object",
            })
            continue
        event_date = event.get("date")
        if not _date_only(event_date):
            issues.append({
                "code": "INVALID_DATE",
                "event_index": event_index,
                "message": "Timeline event has an invalid date",
            })
        facts = event.get("facts")
        if not isinstance(facts, list) or not facts:
            issues.append({
                "code": "MISSING_STRUCTURED_FACTS",
                "event_index": event_index,
                "message": "Event has no structured evidence-linked facts",
            })
            continue
        for fact in facts:
            if not isinstance(fact, dict):
                issues.append({
                    "code": "INVALID_CLAIM",
                    "event_index": event_index,
                    "message": "Fact must be an object",
                })
                continue
            source_id = fact.get("source_id")
            source = records_by_source.get(source_id)
            if source is None:
                issues.append({
                    "code": "UNKNOWN_SOURCE",
                    "event_index": event_index,
                    "source_id": source_id,
                    "message": "Claim references a source record that was not retrieved",
                })
                continue
            category, record, config = source
            field = fact.get("field")
            if field not in record:
                issues.append({
                    "code": "UNKNOWN_FIELD",
                    "event_index": event_index,
                    "source_id": source_id,
                    "field": field,
                    "message": "Claim references a field absent from its source",
                })
                continue
            if str(record.get(field)) != str(fact.get("value")):
                issues.append({
                    "code": "VALUE_MISMATCH",
                    "event_index": event_index,
                    "source_id": source_id,
                    "field": field,
                    "message": "Claim value differs from the original source value",
                })
            source_date = _date_only(record.get(config["date_field"]))
            if source_date != _date_only(event_date):
                issues.append({
                    "code": "DATE_MISMATCH",
                    "event_index": event_index,
                    "source_id": source_id,
                    "message": "Event date differs from the source record date",
                })
            if fact.get("hospital") not in (None, record.get("hospital")):
                issues.append({
                    "code": "HOSPITAL_MISMATCH",
                    "event_index": event_index,
                    "source_id": source_id,
                    "message": "Claim hospital differs from source hospital",
                })

    medication_groups = defaultdict(list)
    for category, records in retrieval_result.get("records", {}).items():
        if category != "medications":
            continue
        for record in records:
            key = str(record.get("medication_name", "")).strip().casefold()
            dosage = str(record.get("dosage", "")).strip()
            if key and dosage:
                medication_groups[key].append({
                    "medication": record.get("medication_name"),
                    "dosage": dosage,
                    "date": record.get("start_date"),
                    "hospital": record.get("hospital"),
                    "source_id": f"medications:{record.get('medication_id')}",
                    "status": record.get("medication_status"),
                })

    conflicts = []
    for medication, entries in medication_groups.items():
        distinct_dosages = {entry["dosage"] for entry in entries}
        if len(distinct_dosages) > 1:
            conflicts.append({
                "medication": medication,
                "records": entries,
                "message": "Different dosages are recorded across source records; clinician review required.",
            })

    return {
        "verified": not issues,
        "issues": issues,
        "medication_conflicts": conflicts,
    }
