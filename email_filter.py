"""
email_filter.py
===============
Production-ready email extraction and prioritization tool.

Input  : emails.csv  — columns: domain, email
         (the 'email' column may contain multiple comma-separated addresses)
Output : filtered_output.csv — original columns + selected_emails
         (max 2 emails per domain: best personal + best business)

Run    : python email_filter.py
         (place emails.csv in the same directory, or adjust INPUT_FILE below)
"""

import re
import pandas as pd
from collections import defaultdict

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

INPUT_FILE  = "emails.csv"
OUTPUT_FILE = "filtered_output.csv"

# ── Personal / free-mail provider domains ─────
PERSONAL_PROVIDERS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "icloud.com", "protonmail.com", "proton.me", "zoho.com",
    "mail.com", "gmx.com", "gmx.net", "yandex.com", "yandex.ru",
    "aol.com", "live.com", "msn.com", "me.com",
}

# ── Business-role priority (lower index = higher priority) ────
BUSINESS_ROLE_PRIORITY = [
    "ceo", "founder", "owner", "director",
    "hr", "career", "careers", "jobs", "recruitment", "recruiter",
    "sales", "marketing", "support", "contact", "info","ngo"
]

# ── Generic / non-person local-part keywords ─────
# NOTE: 'webmaster' removed — web/digital businesses are now TARGET clients
GENERIC_KEYWORDS = {
    "info", "contact", "support", "admin", "team", "office",
    "hello", "sales", "marketing", "service", "help",
    "noreply", "no-reply", "donotreply", "postmaster",
    "mailer-daemon", "test","app"
}

# ── Unwanted keywords anywhere in the full email address ─────

UNWANTED_KEYWORDS = {
    # Non-profit / unmonetisable sectors (blocked only as standalone local part)
    "seo",
    # Useless content types
    "pdf", "wiki", "domain", "news", "tv", "seo",
    "movie", "magazine", "press",
    # Financial / legal noise
    "donate", "trust", "abuse",
    # Privacy / fake identities
    "private", "privacy", "fake",
    "johndoe", "janedoe", "joe", "doe", "dupont",
    # System / no-reply addresses
    "noreply", "no-reply", "donotreply",
    "postmaster", "mailer-daemon", "test",
    # Adult content
    "sex", "fuck", "nude", "porn",
}

# ── Unwanted keywords checked ONLY in domain part ────────────────
# These are platforms/spam hosts bad regardless of local part.
# Kept tight — only genuinely useless hosting platforms.
DOMAIN_UNWANTED_KEYWORDS = {
    "google", "livejournal", "tripod", "tripadvisor",
}

# ── TLD extensions to exclude entirely ───────
EXCLUDED_TLDS = {
    ".org", ".edu", ".gov", ".pk", ".jp",
    ".bd", ".lk",".xyz",
}

# ── Regex: basic valid email ──────────────────
RE_VALID_EMAIL = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)

# ── Regex: person-name local part
#    Accepts: letters, dots, underscores, hyphens; min 2 letters; no digits
#    Rejects:  all-digit, or starts/ends with special chars
RE_PERSON_NAME = re.compile(
    r"^[a-z]([a-z._\-]*[a-z])?$"   # only letters + separators, no digits
)


# ──────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────

def split_emails(raw: str) -> list[str]:
    """
    Split a raw string that may contain one or more comma-separated email
    addresses.  Returns a list of stripped, lowercased strings.
    """
    if not isinstance(raw, str):
        return []
    return [e.strip().lower() for e in raw.split(",") if e.strip()]


def is_valid_email(email: str) -> bool:
    """Return True if the string matches the basic email regex."""
    return bool(RE_VALID_EMAIL.match(email))


def get_tld(email: str) -> str:
    """Extract the TLD portion including the dot, e.g. '.com', '.gov'."""
    domain_part = email.split("@")[-1]          # everything after @
    dot_idx = domain_part.rfind(".")
    return domain_part[dot_idx:] if dot_idx != -1 else ""


def has_excluded_tld(email: str) -> bool:
    
    domain_part = email.split("@")[-1]          # e.g. gwct.org.uk
    parts = domain_part.split(".")              # ['gwct', 'org', 'uk']
    # Rebuild each segment with its leading dot for set-membership check
    segments = {"." + p for p in parts if p}   # {'.gwct', '.org', '.uk'}
    return bool(segments & EXCLUDED_TLDS)       # any overlap → exclude


def has_unwanted_keyword(email: str) -> bool:

    if "@" not in email:
        return False
    local, domain = email.split("@", 1)

    # Check local part tokens (split on . _ -)
    local_tokens = set(re.split(r'[.\-_]', local))
    if local_tokens & UNWANTED_KEYWORDS:
        return True

    # Check domain tokens — only against a tighter set of truly bad domains
    domain_tokens = set(re.split(r'[.\-_]', domain))
    if domain_tokens & DOMAIN_UNWANTED_KEYWORDS:
        return True

    return False


def get_local(email: str) -> str:
    """Return the local part (before @) of an email address."""
    return email.split("@")[0]


def get_domain_from_email(email: str) -> str:
    """Return the domain part (after @) of an email address."""
    parts = email.split("@")
    return parts[1] if len(parts) == 2 else ""


def is_personal_provider(email: str) -> bool:
    """Return True if the email belongs to a known personal / free provider."""
    return get_domain_from_email(email) in PERSONAL_PROVIDERS


def is_person_name_email(email: str) -> bool:
    
    local = get_local(email)

    # Must match the person-name pattern
    if not RE_PERSON_NAME.match(local):
        return False

    # Must not be a known generic keyword
    if local in GENERIC_KEYWORDS:
        return False

    # Must be at least 2 characters
    if len(local) < 2:
        return False

    return True


def score_person_name(local: str) -> int:
    """
    Higher score = more likely to be a real person name.
    Scoring heuristics:
      +2  contains a separator (dot, underscore, hyphen) → likely first.last
      +1  length >= 5
      +0  base
    """
    score = 0
    if re.search(r"[._\-]", local):
        score += 2
    if len(local) >= 5:
        score += 1
    return score


def get_business_role_rank(email: str) -> int:
    """
    Return the priority rank of a business email's local part.
    Lower rank = higher priority.  Unknown roles get a high rank (999).
    """
    local = get_local(email)
    try:
        return BUSINESS_ROLE_PRIORITY.index(local)
    except ValueError:
        # Not in explicit list — rank below known roles but still valid
        return len(BUSINESS_ROLE_PRIORITY)


def filter_email(email: str) -> tuple[bool, str]:
    """
    Run all disqualification checks.  Returns (is_valid, reason).
    'reason' is empty string when valid.
    """
    if not is_valid_email(email):
        return False, "invalid_format"
    if has_excluded_tld(email):
        return False, "excluded_tld"
    if has_unwanted_keyword(email):
        return False, "unwanted_keyword"
    return True, ""


# ──────────────────────────────────────────────
# CORE SELECTION LOGIC
# ──────────────────────────────────────────────

def select_best_personal_email(emails: list[str]) -> str | None:
    """
    From a list of pre-filtered emails, pick the best personal email:
      1. Must be from a personal provider.
      2. Prefer person-name emails over generic ones.
      3. Among person-name emails, prefer ones with separators (first.last).
    Returns the chosen email or None.
    """
    personal = [e for e in emails if is_personal_provider(e)]
    if not personal:
        return None

    # Split into person-name vs generic
    person_name_emails = [e for e in personal if is_person_name_email(e)]
    generic_emails     = [e for e in personal if not is_person_name_email(e)]

    if person_name_emails:
        # Sort by name score descending, then alphabetically for determinism
        person_name_emails.sort(
            key=lambda e: (-score_person_name(get_local(e)), e)
        )
        return person_name_emails[0]

    # Fall back to first generic personal email
    return generic_emails[0] if generic_emails else None


def select_best_business_email(emails: list[str], row_domain: str) -> str | None:
    """
    From a list of pre-filtered emails, pick the best business email:
      1. Must NOT be from a personal provider.
      2. STRICT: email domain MUST exactly match the row's declared domain.
         If it doesn't match → rejected entirely, no fallback.
         e.g. row domain = eugenelim.com, email = mspence@janklow.com → REJECTED
      3. Prefer person-name emails (e.g. james@eugenelim.com) over generic roles.
      4. Among role emails, use BUSINESS_ROLE_PRIORITY ranking.
    Returns the chosen email or None.
    """
    clean_row_domain = row_domain.lower().strip()

    # Step 1: must be non-personal AND domain must strictly match row domain
    pool = [
        e for e in emails
        if not is_personal_provider(e)
        and get_domain_from_email(e) == clean_row_domain
    ]

    if not pool:
        # No email belongs to the declared company domain → return nothing
        return None

    # Step 2: prefer person-name emails (e.g. james@company.com)
    person_name_biz = [e for e in pool if is_person_name_email(e)]
    if person_name_biz:
        person_name_biz.sort(
            key=lambda e: (-score_person_name(get_local(e)), e)
        )
        return person_name_biz[0]

    # Step 3: fall back to role-ranked generic emails on the correct domain
    pool.sort(key=lambda e: (get_business_role_rank(e), e))
    return pool[0] if pool else None


def select_emails_for_row(raw_email_str: str, row_domain: str) -> str:
    """
    Main selection function for a single CSV row.

    Steps:
      1. Split and deduplicate the raw email string.
      2. Filter out invalid / excluded emails.
      3. Pick the best personal email (if any).
      4. If a personal email was selected → pick the best business email.
         If no personal email → pick the best business email only.
      5. Return up to 2 emails joined by ", ".

    Returns an empty string when nothing suitable is found.
    """
    raw_list   = split_emails(raw_email_str)
    unique     = list(dict.fromkeys(raw_list))          # preserve order, dedupe

    valid_emails = []
    for email in unique:
        ok, _ = filter_email(email)
        if ok:
            valid_emails.append(email)

    if not valid_emails:
        return ""

    selected = []

    # ── Step 3: try personal ──────────────────
    best_personal = select_best_personal_email(valid_emails)
    if best_personal:
        selected.append(best_personal)
        # Remove it from pool so business selection ignores it
        remaining = [e for e in valid_emails if e != best_personal]
    else:
        remaining = valid_emails

    # ── Step 4: business email ────────────────
    best_business = select_best_business_email(remaining, row_domain)
    if best_business:
        selected.append(best_business)

    return ", ".join(selected)


# ──────────────────────────────────────────────
# STATISTICS TRACKER
# ──────────────────────────────────────────────

class Stats:
    def __init__(self):
        self.total_rows       = 0
        self.valid_emails     = 0
        self.filtered_removed = 0
        self.output_rows      = 0          # rows that have at least 1 result
        self.empty_rows       = 0          # rows with no usable email

    def print_report(self):
        print("\n" + "═" * 50)
        print("  EMAIL FILTER — PROCESSING STATISTICS")
        print("═" * 50)
        print(f"  Total rows processed    : {self.total_rows:>8,}")
        print(f"  Valid emails found      : {self.valid_emails:>8,}")
        print(f"  Filtered emails removed : {self.filtered_removed:>8,}")
        print(f"  Output rows generated   : {self.output_rows:>8,}")
        print(f"  Rows with no result     : {self.empty_rows:>8,}")
        print("═" * 50 + "\n")


# ──────────────────────────────────────────────
# MAIN PROCESSING PIPELINE
# ──────────────────────────────────────────────

def process(input_file: str = INPUT_FILE, output_file: str = OUTPUT_FILE):
    """
    Full pipeline:
      read CSV → process each row → write filtered_output.csv
    """
    stats = Stats()

    # ── 1. Read input ─────────────────────────
    print(f"\n[INFO] Reading '{input_file}' …")
    try:
        df = pd.read_csv(input_file, dtype=str)
    except FileNotFoundError:
        print(f"[ERROR] File not found: '{input_file}'")
        return
    except Exception as exc:
        print(f"[ERROR] Could not read file: {exc}")
        return

    # Normalise column names (strip whitespace, lowercase)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"domain", "email"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"[ERROR] Missing required columns: {missing}")
        return

    stats.total_rows = len(df)
    print(f"[INFO] {stats.total_rows:,} rows loaded.\n")

    # ── 2. Count raw valid / filtered for stats ───
    for _, row in df.iterrows():
        raw_list = split_emails(str(row.get("email", "")))
        for email in raw_list:
            ok, reason = filter_email(email.strip().lower())
            if ok:
                stats.valid_emails += 1
            elif email.strip():          # non-empty but disqualified
                stats.filtered_removed += 1

    # ── 3. Apply selection row-by-row ─────────
    print("[INFO] Selecting best emails per row …")

    def _select(row):
        domain    = str(row.get("domain", "")).strip().lower()
        raw_email = str(row.get("email",  ""))
        return select_emails_for_row(raw_email, domain)

    df["selected_emails"] = df.apply(_select, axis=1)

    # ── 4. Update stats ───────────────────────
    stats.output_rows = int((df["selected_emails"] != "").sum())
    stats.empty_rows  = stats.total_rows - stats.output_rows

    # ── 5. Write output ───────────────────────
    output_cols = ["domain", "email", "selected_emails"]
    # Keep any extra columns that were in the original file
    extra_cols  = [c for c in df.columns if c not in output_cols]
    final_cols  = output_cols + extra_cols

    df[final_cols].to_csv(output_file, index=False)
    print(f"[INFO] Output written to '{output_file}'.")

    # ── 6. Print stats ─────────────────────────
    stats.print_report()

    # ── 7. Preview first 10 output rows ───────
    preview = df[df["selected_emails"] != ""][["domain", "selected_emails"]].head(10)
    if not preview.empty:
        print("  SAMPLE OUTPUT (first 10 rows with results):")
        print("  " + "─" * 46)
        for _, r in preview.iterrows():
            print(f"  {r['domain']:<30} → {r['selected_emails']}")
        print()


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    process()
