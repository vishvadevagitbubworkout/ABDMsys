"""MCP server exposing the existing synthetic hospital retrieval service as tools.

Run with: python -m services.mcp_hospital_server
All returned records are synthetic prototype data.
"""
import re

from mcp.server.fastmcp import FastMCP

from agents.patient_retrieval_agent import retrieve_patient_records_for_agent
from services.patient_record_service import (
    PatientNotFoundError,
    PatientRecordRetrievalError,
)

mcp = FastMCP("bharat-health-hospitals")
PATIENT_ID_PATTERN = re.compile(r"SYN-\\d{4}\\Z")


@mcp.tool()
def search_patient(patient_id: str) -> dict:
    """Check whether a synthetic patient exists in the hospital network."""
    if not isinstance(patient_id, str) or not PATIENT_ID_PATTERN.fullmatch(patient_id):
        return {"found": False, "error": "Invalid patient ID format; expected SYN-0001"}
    try:
        # Reuse the existing retrieval/validation service; do not duplicate its logic.
        from services.patient_record_service import retrieve_patient_records

        retrieved = retrieve_patient_records(patient_id)
        return {
            "found": True,
            "patient_id": patient_id,
            "synthetic": bool(retrieved["patient"].get("synthetic")),
            "hospitals_available": list(retrieved["hospitals"]),
        }
    except PatientNotFoundError:
        return {"found": False, "patient_id": patient_id}
    except PatientRecordRetrievalError as error:
        return {"found": False, "patient_id": patient_id, "error": str(error)}


@mcp.tool()
def get_patient_records(patient_id: str) -> dict:
    """Retrieve and validate all categories of records for a synthetic patient."""
    try:
        return retrieve_patient_records_for_agent(patient_id)
    except PatientRecordRetrievalError as error:
        return {"error": str(error), "patient_id": patient_id}


if __name__ == "__main__":
    mcp.run(transport="stdio")
