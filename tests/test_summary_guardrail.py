from services.reconciliation import reconcile_patient_records
from services.summary_guardrail import verify_timeline


def _result():
    medication_a = {
        "medication_id": "MED-001",
        "patient_id": "SYN-0001",
        "hospital": "Hospital_A",
        "medication_name": "Medicine X",
        "dosage": "500 mg",
        "frequency": "Once daily",
        "start_date": "2026-01-01",
        "end_date": "",
        "medication_status": "active",
    }
    medication_b = {
        "medication_id": "MED-002",
        "patient_id": "SYN-0001",
        "hospital": "Hospital_B",
        "medication_name": "Medicine X",
        "dosage": "250 mg",
        "frequency": "Once daily",
        "start_date": "2026-01-05",
        "end_date": "",
        "medication_status": "active",
    }
    return {
        "patient_id": "SYN-0001",
        "records": {
            "medications": [medication_b, medication_a],
        },
    }


def test_reconciliation_sorts_records_and_preserves_medication_conflict():
    result = _result()
    reconciled = reconcile_patient_records(result)

    assert [r["medication_id"] for r in reconciled["records"]["medications"]] == [
        "MED-001", "MED-002"
    ]
    assert reconciled["reconciliation"]["conflict_count"] == 1
    assert result["records"]["medications"][0]["medication_id"] == "MED-002"


def test_summary_guardrail_accepts_exact_source_claim():
    result = _result()
    timeline = [{
        "date": "2026-01-01",
        "facts": [{
            "source_id": "medications:MED-001",
            "field": "dosage",
            "value": "500 mg",
            "hospital": "Hospital_A",
        }],
    }]

    verification = verify_timeline(timeline, result)

    assert verification["verified"] is True
    assert verification["issues"] == []
    assert len(verification["medication_conflicts"]) == 1


def test_summary_guardrail_rejects_unsupported_dosage():
    result = _result()
    timeline = [{
        "date": "2026-01-01",
        "facts": [{
            "source_id": "medications:MED-001",
            "field": "dosage",
            "value": "750 mg",
            "hospital": "Hospital_A",
        }],
    }]

    verification = verify_timeline(timeline, result)

    assert verification["verified"] is False
    assert any(issue["code"] == "VALUE_MISMATCH" for issue in verification["issues"])


def test_summary_guardrail_rejects_unknown_source():
    verification = verify_timeline(
        [{
            "date": "2026-01-01",
            "facts": [{
                "source_id": "medications:DOES-NOT-EXIST",
                "field": "dosage",
                "value": "500 mg",
            }],
        }],
        _result(),
    )

    assert verification["verified"] is False
    assert verification["issues"][0]["code"] == "UNKNOWN_SOURCE"
