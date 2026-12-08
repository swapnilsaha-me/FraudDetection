"""
Shared constants for the whole backend.

Edit this file to change banks, transaction types, currencies, file locations,
or the fraud decision threshold.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"   # React production build (created by `npm run build`)

DATA_DIR = BACKEND_DIR / "data"
MODEL_DIR = BACKEND_DIR / "model"

PERSONS_CSV = DATA_DIR / "persons.csv"             # person profiles (generated)
TRANSACTIONS_CSV = DATA_DIR / "transactions.csv"   # labelled history used for training
APP_TRANSACTIONS_CSV = DATA_DIR / "app_transactions.csv"  # transactions entered in the web app

MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Server (localhost only). Port 5000 is used by AirPlay on macOS, so we use 5050.
# ---------------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5050

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
# If the predicted fraud probability is >= this value, the transaction is flagged.
FRAUD_THRESHOLD = 0.5
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Transaction schema
# ---------------------------------------------------------------------------
# The six required input fields (the JSON body of POST /api/predict).
INPUT_FIELDS = [
    "person_id",
    "timestamp",
    "transaction_type",
    "amount_usd",
    "original_currency",
    "receiving_currency",
]
# Every stored transaction has these seven fields: the system adds transaction_id.
TRANSACTION_FIELDS = ["transaction_id"] + INPUT_FIELDS

# Transaction IDs are assigned by the system (never by the client), one sequence
# shared by the generated dataset and the app: TXN-00000001, TXN-00000002, ...
TRANSACTION_ID_PREFIX = "TXN-"
TRANSACTION_ID_DIGITS = 8
TRANSACTION_ID_PATTERN = rf"^{TRANSACTION_ID_PREFIX}\d{{{TRANSACTION_ID_DIGITS}}}$"


def format_transaction_id(number):
    """42 -> 'TXN-00000042'"""
    return f"{TRANSACTION_ID_PREFIX}{number:0{TRANSACTION_ID_DIGITS}d}"


# ---------------------------------------------------------------------------
# Persons
# ---------------------------------------------------------------------------
# Person IDs look like "US-P-SYN-000864327":
#   <ISO 3166 country code>-P-SYN-<9-digit number>   (SYN = synthetic person)
PERSON_ID_DIGITS = 9
PERSON_ID_PATTERN = rf"^[A-Z]{{2}}-P-SYN-\d{{{PERSON_ID_DIGITS}}}$"


def format_person_id(country, number):
    """('US', 864327) -> 'US-P-SYN-000864327'"""
    return f"{country}-P-SYN-{number:0{PERSON_ID_DIGITS}d}"


# Person's country -> (that country's currency, share of simulated persons).
# Everyone banks in the US (amounts are in USD, Zelle works for all); persons
# from other countries regularly send/receive money in their home currency.
PERSON_COUNTRIES = {
    "US": ("USD", 35),
    "CA": ("CAD", 10),
    "MX": ("MXN", 9),
    "DE": ("EUR", 7),
    "CN": ("CNY", 7),
    "IN": ("INR", 7),
    "JP": ("JPY", 5),
    "CH": ("CHF", 4),
    "BR": ("BRL", 4),
    "AU": ("AUD", 4),
    "RU": ("RUB", 4),
    "SG": ("SGD", 4),
}

# ---------------------------------------------------------------------------
# Transaction types
# ---------------------------------------------------------------------------
# Card purchases carry the issuing bank in the type: "credit_card:chase",
# "debit_card:wells_fargo", ... The transfer types have no bank.
BANKS = {
    "chase": "Chase",
    "bank_of_america": "Bank of America",
    "wells_fargo": "Wells Fargo",
    "citibank": "Citibank",
    "capital_one": "Capital One",
    "us_bank": "U.S. Bank",
    "pnc": "PNC",
    "american_express": "American Express",
    "discover": "Discover",
}
CREDIT_ONLY_BANKS = {"american_express", "discover"}  # these issuers have no debit cards

# Transaction type groups (the part before the colon).
TYPE_GROUPS = {
    "credit_card": "Credit card purchase",
    "debit_card": "Debit card purchase",
    "bank_transfer": "Bank account transfer",
    "cross_currency_transfer": "Foreign currency transfer",
    "zelle": "Zelle transfer",
}

# These types must use the same original and receiving currency.
SAME_CURRENCY_GROUPS = {"bank_transfer", "zelle", "debit_card"}

CARD_TYPES = (
    [f"credit_card:{b}" for b in BANKS]
    + [f"debit_card:{b}" for b in BANKS if b not in CREDIT_ONLY_BANKS]
)
TRANSACTION_TYPES = CARD_TYPES + ["bank_transfer", "cross_currency_transfer", "zelle"]


def type_group(transaction_type):
    """'credit_card:chase' -> 'credit_card', 'zelle' -> 'zelle'."""
    return str(transaction_type).split(":", 1)[0]


def type_label(transaction_type):
    """'credit_card:chase' -> 'Credit card purchase (Chase)'."""
    group, _, bank = str(transaction_type).partition(":")
    label = TYPE_GROUPS.get(group, group)
    return f"{label} ({BANKS.get(bank, bank)})" if bank else label


# ---------------------------------------------------------------------------
# Currencies (ISO 4217)
# ---------------------------------------------------------------------------
CURRENCIES = sorted("""
AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL
BSD BTN BWP BYN BZD CAD CDF CHF CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP
ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR
IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL
LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR
NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD
SHP SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX
USD UYU UZS VES VND VUV WST XAF XCD XCG XOF XPF YER ZAR ZMW ZWG
""".split())

HOME_CURRENCY = "USD"  # every simulated person banks in the US

# Widely traded currencies. Money moving into a currency that is neither one of
# these nor one the person normally uses is a fraud signal for the model.
MAJOR_CURRENCIES = {
    "USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "CNY",
    "HKD", "SGD", "NZD", "SEK", "NOK", "KRW", "INR", "MXN",
}
