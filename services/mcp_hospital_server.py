"""MCP server exposing the existing synthetic hospital retrieval service as tools.

Run with: python -m services.mcp_hospital_server
All returned records are synthetic prototype data.
"""
import json
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from agents.patient_retrieval_agent import retrieve_patient_records_for_agent
from services.patient_record_service import PatientRecordRetrievalError

mcp = FastMCP("bharat-health-hospitals")
PATIENT_ID_PATTERN = re.compile(r"SYN-\\d{4}\\Z")


@mcp.tool()
def search_patient(patient_id: str) -> dict:
    """Check whether a synthetic patient exists in the hospital network."""
    if not isinstance(patient_id, str) or not PATIENT_ID_PATTERN.fullmatch(patient_id):
        return {"found": False, "error": "Invalid patient ID format; expected SYN-0001"}
    patients_file = Path(__file__).resolve().parents[1] / "dataset" / "patients.json"
    try:
        with patients_file.open(encoding="utf-8") as handle:
            patients = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return {"found": False, "error": f"Patient index unavailable: {error}"}
    patient = next(
        (item for item in patients if isinstance(item, dict) and item.get("patient_id") == patient_id),
        None,
    )
    if patient is None:
        return {"found": False, "patient_id": patient_id}
    return {
        "found": True,
        "patient_id": patient_id,
        "synthetic": patient.get("synthetic") is True,
        "primary_hospital": patient.get("primary_hospital"),
    }


@mcp.tool()
def get_patient_records(patient_id: str) -> dict:
    """Retrieve and validate all categories of records for a synthetic patient."""
    try:
        return retrieve_patient_records_for_agent(patient_id)
    except PatientRecordRetrievalError as error:
        return {"error": str(error), "patient_id": patient_id}


if __name__ == "__main__":
    mcp.run(transport="stdio")
