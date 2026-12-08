"""
Feature engineering.

The SAME function (`build_features`) is used both when training the model and
when the web app scores a new transaction. Keeping it in one place guarantees
the model always sees features computed the same way.

A transaction has seven raw fields:
  transaction_id, person_id, timestamp, transaction_type,
  amount_usd, original_currency, receiving_currency
The model never sees the raw strings. It sees numbers that describe how the
transaction compares with that person's normal behaviour.

To add a new feature:
  1. compute it inside `build_features`
  2. add its name to FEATURE_COLUMNS
  3. retrain:  python backend/train_model.py
"""
from datetime import datetime, timedelta

from config import BANKS, HOME_CURRENCY, MAJOR_CURRENCIES, TYPE_GROUPS, type_group

# When a person has little history for a transaction type, their typical amount
# for that type is estimated as avg_amount * this factor.
TYPE_AMOUNT_FACTOR = {
    "credit_card": 1.0,
    "debit_card": 0.8,
    "zelle": 1.5,
    "bank_transfer": 5.0,
    "cross_currency_transfer": 4.0,
}

FEATURE_COLUMNS = [
    "amount_usd",
    "amount_ratio",             # amount / person's average amount
    "type_amount_ratio",        # amount / person's typical amount for this transaction type
    "amount_zscore",            # (amount - avg) / std
    "hour",
    "is_night",                 # 00:00 - 04:59
    "outside_active_hours",     # outside this person's normal hours
    "txn_count_last_1h",
    "txn_count_last_24h",
    "amount_last_24h_ratio",    # total moved in the last 24 h (incl. this one) / avg amount
    "hours_since_last",         # gap since the person's previous transaction
    "is_known_instrument",      # card/bank/transfer type this person actually uses
    "is_cross_currency",        # original_currency != receiving_currency
    "original_is_home",         # original currency is USD
    "receiving_is_home",        # receiving currency is USD
    "original_is_familiar",     # USD or one of the person's usual foreign currencies
    "receiving_is_familiar",
    "unfamiliar_minor_currency",  # a currency that is neither familiar nor widely traded
] + ["type_" + g for g in TYPE_GROUPS]


def parse_time(value):
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def time_key(value):
    """Timestamps are stored as 'YYYY-MM-DDTHH:MM', which sorts correctly as text."""
    return parse_time(value).isoformat(timespec="minutes")


def split_list(value):
    """persons.csv stores lists as 'a|b|c' (empty string / NaN = empty list)."""
    if value is None or (isinstance(value, float) and value != value):
        return []
    return [v for v in str(value).split("|") if v]


def known_instruments(person):
    """Transaction types this person normally uses."""
    known = set(split_list(person["instruments"])) | {"bank_transfer"}
    if int(person["uses_zelle"]):
        known.add("zelle")
    if split_list(person["foreign_currencies"]):
        known.add("cross_currency_transfer")
    return known


def familiar_currencies(person):
    return {HOME_CURRENCY} | set(split_list(person["foreign_currencies"]))


def typical_amount(person, group, past):
    """Mean of the person's earlier amounts for this type group, or a profile-based estimate."""
    amounts = [float(h["amount_usd"]) for h in past if type_group(h["transaction_type"]) == group]
    if len(amounts) >= 3:
        return sum(amounts) / len(amounts)
    return float(person["avg_amount"]) * TYPE_AMOUNT_FACTOR[group]


def build_features(person, txn, history):
    """
    Build the feature dictionary for one transaction.

    person  : dict with the person's profile (a row of persons.csv)
    txn     : dict with the seven transaction fields
    history : list of the person's transactions, sorted oldest -> newest.
              Only entries strictly before txn's timestamp are used.
    """
    ts = parse_time(txn["timestamp"])
    key = time_key(ts)
    amount = float(txn["amount_usd"])
    group = type_group(txn["transaction_type"])
    orig, recv = txn["original_currency"], txn["receiving_currency"]

    avg = float(person["avg_amount"])
    std = max(float(person["std_amount"]), 1.0)

    past = [h for h in history if h["timestamp"] < key]

    # --- velocity: walk backwards through the last 24 hours ---
    one_hour_ago, one_day_ago = ts - timedelta(hours=1), ts - timedelta(hours=24)
    count_1h = count_24h = 0
    sum_24h = amount
    for h in reversed(past):
        t = parse_time(h["timestamp"])
        if t < one_day_ago:
            break
        count_24h += 1
        sum_24h += float(h["amount_usd"])
        if t >= one_hour_ago:
            count_1h += 1
    hours_since_last = (
        (ts - parse_time(past[-1]["timestamp"])).total_seconds() / 3600 if past else 720.0
    )

    hour = ts.hour
    start, end = int(person["active_start_hour"]), int(person["active_end_hour"])
    familiar = familiar_currencies(person)
    orig_fam, recv_fam = orig in familiar, recv in familiar

    features = {
        "amount_usd": amount,
        "amount_ratio": amount / max(avg, 1.0),
        "type_amount_ratio": amount / max(typical_amount(person, group, past), 1.0),
        "amount_zscore": (amount - avg) / std,
        "hour": hour,
        "is_night": int(hour < 5),
        "outside_active_hours": int(not (start <= hour <= end)),
        "txn_count_last_1h": count_1h,
        "txn_count_last_24h": count_24h,
        "amount_last_24h_ratio": sum_24h / max(avg, 1.0),
        "hours_since_last": min(hours_since_last, 720.0),
        "is_known_instrument": int(txn["transaction_type"] in known_instruments(person)),
        "is_cross_currency": int(orig != recv),
        "original_is_home": int(orig == HOME_CURRENCY),
        "receiving_is_home": int(recv == HOME_CURRENCY),
        "original_is_familiar": int(orig_fam),
        "receiving_is_familiar": int(recv_fam),
        "unfamiliar_minor_currency": int(
            (not orig_fam and orig not in MAJOR_CURRENCIES)
            or (not recv_fam and recv not in MAJOR_CURRENCIES)
        ),
    }
    for g in TYPE_GROUPS:
        features["type_" + g] = int(group == g)
    return features


def explain(person, txn, features):
    """
    Human-readable reasons shown in the UI.
    These are simple rules on top of the features (the model itself decides
    the verdict; this just tells the user what looks unusual).
    """
    reasons = []
    avg = float(person["avg_amount"])
    ttype = txn["transaction_type"]
    group, _, bank = ttype.partition(":")
    noun = TYPE_GROUPS[group] if group == "zelle" else TYPE_GROUPS[group].lower()

    if features["type_amount_ratio"] >= 3:
        reasons.append(
            f"Amount ${features['amount_usd']:,.2f} is {features['type_amount_ratio']:.1f}x this person's "
            f"typical {noun}."
        )
    elif features["amount_ratio"] >= 5:
        reasons.append(
            f"Amount ${features['amount_usd']:,.2f} is {features['amount_ratio']:.1f}x this person's "
            f"average transaction (${avg:,.2f})."
        )
    if not features["is_known_instrument"]:
        if bank:
            reasons.append(f"This person has no {group.replace('_', ' ')} from {BANKS.get(bank, bank)} on record.")
        else:
            reasons.append(f"This person does not normally use {noun}s.")
    if not features["original_is_familiar"]:
        reasons.append(f"Original currency {txn['original_currency']} is new for this person.")
    if not features["receiving_is_familiar"]:
        reasons.append(f"Receiving currency {txn['receiving_currency']} is new for this person.")
    if features["unfamiliar_minor_currency"]:
        reasons.append("Involves a less widely traded currency this person has never used.")
    if features["txn_count_last_1h"] >= 2:
        reasons.append(f"{features['txn_count_last_1h']} other transactions in the past hour (rapid burst).")
    if features["amount_last_24h_ratio"] >= 10:
        reasons.append(
            f"${features['amount_last_24h_ratio'] * avg:,.2f} moved in the last 24 hours "
            f"({features['amount_last_24h_ratio']:.0f}x the average transaction)."
        )
    if features["is_night"]:
        reasons.append(f"Made in the middle of the night ({features['hour']:02d}:00).")
    elif features["outside_active_hours"]:
        reasons.append(
            f"Outside this person's normal hours "
            f"({int(person['active_start_hour']):02d}:00-{int(person['active_end_hour']):02d}:59)."
        )
    if not reasons:
        reasons.append("Transaction matches this person's normal behaviour.")
    return reasons
