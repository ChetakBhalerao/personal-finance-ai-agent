import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

load_dotenv()

SCOPES = ["https://www.googleapis.com" + "/auth/gmail.readonly"]
CREDENTIALS_PATH = Path("credentials.json")
TOKEN_PATH = Path("token.json")
STATEMENTS_DIR = Path("statements")
PROCESSED_LOG_PATH = Path("processed_emails.json")

# Add new banks here later without modifying the fetch logic
BANK_RULES: Dict[str, Dict[str, str]] = {
    "axis": {
        "query": '(from:axis.bank.in OR from:axisbank.com) has:attachment filename:pdf (subject:"statement" OR subject:"credit card" OR subject:"e-statement")',
        "password_env": "AXIS_PDF_PASSWORD",
    },
    # Future banks:
    # "hdfc": {
    #     "query": '(from:hdfcbank.net OR from:hdfc.bank.in) has:attachment filename:pdf subject:"statement"',
    #     "password_env": "HDFC_PDF_PASSWORD",
    # },
    # "icici": {
    #     "query": '(from:icicibank.com OR from:icici.bank.in) has:attachment filename:pdf subject:"statement"',
    #     "password_env": "ICICI_PDF_PASSWORD",
    # },
}



def get_gmail_service():
    """Authenticate via OAuth2 and return a Gmail API service instance."""
    if not CREDENTIALS_PATH.exists():
        raise FileNotFoundError(
            "credentials.json not found in project root. Download it from Google Cloud Console."
        )

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)


def _load_processed_ids() -> set[str]:
    if PROCESSED_LOG_PATH.exists():
        return set(json.loads(PROCESSED_LOG_PATH.read_text(encoding="utf-8")))
    return set()


def _save_processed_ids(ids: set[str]) -> None:
    PROCESSED_LOG_PATH.write_text(json.dumps(sorted(ids), indent=2), encoding="utf-8")


def _extract_pdf_parts(payload: dict) -> List[dict]:
    """Recursively collect all PDF attachment parts from nested Gmail payloads."""
    pdf_parts = []
    filename = payload.get("filename", "")
    body = payload.get("body", {})

    if filename.lower().endswith(".pdf") and "attachmentId" in body:
        pdf_parts.append({"filename": filename, "attachmentId": body["attachmentId"]})

    for sub_part in payload.get("parts", []):
        pdf_parts.extend(_extract_pdf_parts(sub_part))

    return pdf_parts


def fetch_bank_statements(
    banks: Optional[List[str]] = None,
    max_results: int = 5,
) -> List[Dict[str, str]]:
    """Fetch new PDF statements for configured banks and save them locally."""
    STATEMENTS_DIR.mkdir(exist_ok=True)
    service = get_gmail_service()
    processed_ids = _load_processed_ids()
    selected_banks = banks or list(BANK_RULES.keys())
    downloaded: List[Dict[str, str]] = []

    for bank_key in selected_banks:
        rule = BANK_RULES.get(bank_key)
        if not rule:
            continue

        response = (
            service.users()
            .messages()
            .list(userId="me", q=rule["query"], maxResults=max_results)
            .execute()
        )
        messages = response.get("messages", [])

        for msg in messages:
            msg_id = msg["id"]
            if msg_id in processed_ids:
                continue

            full_msg = service.users().messages().get(userId="me", id=msg_id).execute()
            headers = {
                h["name"].lower(): h["value"]
                for h in full_msg.get("payload", {}).get("headers", [])
            }
            subject = headers.get("subject", "Unknown Subject")
            date_str = headers.get("date", "")

            pdf_parts = _extract_pdf_parts(full_msg.get("payload", {}))
            for part in pdf_parts:
                att = (
                    service.users()
                    .messages()
                    .attachments()
                    .get(userId="me", messageId=msg_id, id=part["attachmentId"])
                    .execute()
                )
                file_bytes = base64.urlsafe_b64decode(att["data"])

                bank_dir = STATEMENTS_DIR / bank_key
                bank_dir.mkdir(exist_ok=True)
                clean_filename = Path(part["filename"]).name
                save_path = bank_dir / f"{msg_id[:8]}_{clean_filename}"
                save_path.write_bytes(file_bytes)

                downloaded.append(
                    {
                        "bank": bank_key,
                        "subject": subject,
                        "email_date": date_str,
                        "file_path": str(save_path),
                        "password": os.getenv(rule["password_env"], ""),
                        "message_id": msg_id,
                    }
                )

            processed_ids.add(msg_id)

    _save_processed_ids(processed_ids)
    return downloaded


if __name__ == "__main__":
    print("Connecting to Gmail and checking for Axis Bank statements...")
    files = fetch_bank_statements(banks=["axis"], max_results=5)
    if not files:
        print("No new Axis Bank PDF statements found.")
    else:
        for item in files:
            print(f"Downloaded: {item['file_path']} | Subject: {item['subject']}")
