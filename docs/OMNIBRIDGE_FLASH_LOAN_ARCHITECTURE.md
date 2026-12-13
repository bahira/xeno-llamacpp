# Omni-Bridge Flash-Loan Architecture (1-Pass Execution & Thin-Sheet Protocol)

## 1. Flash-Loan 1-Pass Lifecycle
- **Atomic Dispatch + Callback:** Trigger independent `gh_api` or `workflow_dispatch` jobs in parallel (`Depends_On` empty, "silent": true), execute immediately, and return a dual payload:
  1. **Full Artifact -> Google Drive (`Bridge_Outputs`):** Complete logs, JSON telemetry, and build outputs stored as `<Job_ID>_output.log` / `<Job_ID>_gh_api.json`.
  2. **Thin Index -> Google Sheets (`Queue`):** Only `Job_ID`, `Status`, `HTTP_Code`, `Run_URL`, `Output_File_URL`, and a <=600-char summary in `Result_Log`.

## 2. Gemini Rate-Limit Maximization
- **Deterministic Bypass:** Pure GitHub REST actions (`get_file`, `put_file`, `API`), C/Python tests, and Hugging Face shard audits bypass Gemini API calls completely (0 tokens consumed).
- **Parallel Fan-Out & Key/Model Routing:** Batch independent jobs simultaneously; use Gemini Flash for fast triage/extraction and reserve heavy reasoning quotas for synthesis/code generation with exponential jitter backoff on HTTP 429.

## 3. Thin-Sheet Storage Rules
- Keep Spreadsheet cells under 600 chars (`Result_Log`) and offload large payloads (`>2 KB`) to Drive files (`drive_file_id` / `Output_File_URL`) or GitHub commits so Sheets API latency stays constant.
