# Bharat Health Agent

Clinician-facing prototype for retrieving synthetic patient records from three simulated hospitals and generating an evidence-linked chronological timeline.

> **Prototype limitation:** All patient and hospital data are synthetic. This repository does not connect to real hospitals or ABDM and is not for clinical decision-making.

## Requirements

- Python 3.11 or newer (Python 3.13 recommended)
- Dataset under `dataset/` using the structure described below
- Ollama running locally
- Model `rafw007/qwen35-claude-coder:4b` available in Ollama

Install the agent workflow dependencies:

```powershell
python -m pip install -r requirements.txt
ollama pull rafw007/qwen35-claude-coder:4b
```

The existing dataset and record-validation services are reused. The API still uses the existing lightweight Python HTTP server; it was intentionally not migrated to FastAPI for this hackathon increment.

## Dataset layout

Place the synthetic dataset outside Git control under `dataset/`:

```text
dataset/
  patients.json
  Hospital_A/
  Hospital_B/
  Hospital_C/
```

Each hospital must provide the record-category directories and files defined by `services/dataset_registry.py`.

## Architecture added

```text
Clinician request
   |
   v
LangGraph workflow
   |
   v
Retrieval Agent (local Ollama + LangChain)
   |
   | invokes MCP tools
   v
MCP hospital server
   |-- search_patient
   |-- get_patient_records
   |
   v
Existing dataset / retrieval / record validators
   |
   v
Deterministic reconciliation
   |
   v
Local Ollama clinical timeline selection
   |
   v
Independent deterministic evidence guardrail
   |-- source ID exists
   |-- field/value matches source
   |-- event date matches source
   |-- hospital attribution matches source
   |-- medication dosage differences are flagged
   |
   v
Verified timeline returned to existing UI/API
```

The MCP server is started by the retrieval agent over stdio for each workflow request. The retrieval agent uses MCP tools rather than directly importing the hospital retrieval service. The MCP server itself reuses the existing retrieval service, so the dataset and validation logic are not duplicated.

The Summary Agent currently consumes the retrieved and reconciled evidence. It does not need additional MCP calls for this prototype. The summary output remains a source-backed timeline rather than free-form clinical advice.

## Run

Start Ollama, then from the repository root:

```powershell
python backend\\app.py
```

Open <http://127.0.0.1:8000>.

To change the summary model:

```powershell
$env:PATIENT_SUMMARY_MODEL = "your-installed-model:tag"
```

To change the retrieval agent model:

```powershell
$env:PATIENT_RETRIEVAL_MODEL = "your-installed-tool-capable-model:tag"
```

The configured model must support tool calling for the MCP retrieval agent. If the selected local model does not reliably call tools, the retrieval stage will fail rather than fabricate a result.

## API

Create a request:

```http
POST /api/requests
Content-Type: application/json

{"patient_id": "SYN-0001"}
```

Fetch a request:

```http
GET /api/requests/{request_id}
```

Requests are stored in `backend/requests.sqlite3`.

## Testing

Run the deterministic unit tests:

```powershell
python -m pytest
```

The current unit tests cover reconciliation and source-grounding guardrails. End-to-end MCP and Ollama integration still needs to be run locally with the dataset and model available.

## Important limitations

- The prototype does not implement real clinician authentication or ABDM consent artefacts. The current patient-ID check is a synthetic demo gate, not authorization.
- Retrieval retries are bounded. They do not establish or bypass access permissions.
- Medication dose differences are flagged for review; they are not automatically interpreted as errors or medication changes.
- The final guardrail validates structured timeline facts against source records. It cannot prove that every free-text interpretation is clinically correct.
- The same local model family is used for retrieval tool selection and summary fact selection. The independent final guardrail is deterministic Python, not a second medical LLM.
- This prototype is not clinical advice and must not be used to make patient-care decisions.
