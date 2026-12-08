"""
Generate a synthetic dataset of persons and their transaction history.

Run:  python backend/generate_data.py            (defaults: 40 persons, 90 days)
      python backend/generate_data.py --persons 100 --days 120

Outputs:
  backend/data/persons.csv       one row per person (their "normal behaviour" profile)
  backend/data/transactions.csv  labelled transactions (is_fraud = 0 / 1) with columns
      transaction_id, person_id, timestamp, transaction_type, amount_usd,
      original_currency, receiving_currency, is_fraud

Every person has an ID such as US-P-SYN-000864327 (country - P - SYN - number)
and a personal pattern: which bank cards they hold, whether they
use Zelle, which foreign currencies they deal with (e.g. sending money to
family abroad), their typical amounts and active hours. Legitimate transactions
follow that pattern; fraudulent ones break it in one or more ways (large
amount, a card from a bank the person doesn't use, a transfer into an unfamiliar
currency, odd hours, rapid bursts...). The data ends at the current time so
transactions you enter in the web app "now" continue the history naturally.
"""
import argparse
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import (
    BANKS,
    CARD_TYPES,
    CREDIT_ONLY_BANKS,
    CURRENCIES,
    DATA_DIR,
    HOME_CURRENCY,
    MAJOR_CURRENCIES,
    PERSON_COUNTRIES,
    PERSONS_CSV,
    RANDOM_SEED,
    TRANSACTION_FIELDS,
    TRANSACTIONS_CSV,
    format_person_id,
    format_transaction_id,
)

FIRST_NAMES = [
    "Ava", "Liam", "Sofia", "Noah", "Mia", "Ethan", "Isabella", "Mateo", "Emma", "Lucas",
    "Aisha", "Omar", "Priya", "Arjun", "Mei", "Chen", "Fatima", "Diego", "Grace", "Samuel",
    "Hannah", "Daniel", "Zara", "Ryan", "Lily", "Carlos", "Nora", "Elijah", "Maya", "Jacob",
    "Chloe", "Ali", "Rina", "Kevin", "Elena", "Tariq", "Julia", "Marcus", "Leah", "Victor",
]
LAST_NAMES = [
    "Garcia", "Smith", "Nguyen", "Patel", "Johnson", "Lopez", "Kim", "Brown", "Martinez", "Khan",
    "Davis", "Hernandez", "Wilson", "Rahman", "Lee", "Gonzalez", "Taylor", "Chowdhury", "Moore", "Rivera",
]

# Currencies people commonly send to / receive from family, school or work abroad.
TIES_POOL = ["MXN", "INR", "EUR", "GBP", "CAD", "PHP", "CNY", "BDT", "NGN",
             "VND", "PKR", "BRL", "COP", "JPY", "KRW"]
MAJOR_LIST = sorted(MAJOR_CURRENCIES - {HOME_CURRENCY})


def make_identities(n, seed):
    """Country + unique person ID for each person, e.g. ('MX', 'MX-P-SYN-000847366').

    Uses its own random generator so the rest of each profile does not depend on it.
    """
    rng = random.Random(seed + 1)
    countries = list(PERSON_COUNTRIES)
    weights = [PERSON_COUNTRIES[c][1] for c in countries]
    numbers = rng.sample(range(1, 1_000_000), n)  # unique, like 000864327
    return [(c, format_person_id(c, num))
            for c, num in zip(rng.choices(countries, weights=weights, k=n), numbers)]


def make_persons(n, rng, seed):
    persons = []
    identities = make_identities(n, seed)
    for i in range(n):
        country, person_id = identities[i]
        avg = round(float(np.exp(rng.uniform(np.log(20), np.log(180)))), 2)

        # 1-3 cards from different banks: always one credit card, maybe a debit card.
        banks = rng.sample(list(BANKS), 3)
        cards = [f"credit_card:{banks[0]}"]
        debit_banks = [b for b in banks[1:] if b not in CREDIT_ONLY_BANKS]
        if debit_banks and rng.random() < 0.75:
            cards.append(f"debit_card:{debit_banks[0]}")
        if rng.random() < 0.3:
            cards.append(f"credit_card:{banks[2]}")
        cards = list(dict.fromkeys(cards))

        ties = rng.sample(TIES_POOL, rng.choice([1, 1, 2])) if rng.random() < 0.4 else []
        home_currency = PERSON_COUNTRIES[country][0]
        if home_currency != HOME_CURRENCY:
            # persons from abroad always deal in their country's currency
            ties = [home_currency] + [t for t in ties if t != home_currency][:1]

        persons.append({
            "person_id": person_id,
            "country": country,
            "name": f"{FIRST_NAMES[i % len(FIRST_NAMES)]} {rng.choice(LAST_NAMES)}",
            "age": rng.randint(19, 75),
            "avg_amount": avg,
            "std_amount": round(avg * rng.uniform(0.3, 0.6), 2),
            "instruments": "|".join(cards),
            "uses_zelle": int(rng.random() < 0.7),
            "foreign_currencies": "|".join(ties),
            "active_start_hour": rng.randint(6, 10),
            "active_end_hour": rng.randint(20, 23),
        })
    return persons


def txn(ttype, amount, orig, recv, ts, is_fraud):
    return {"timestamp": ts, "transaction_type": ttype, "amount_usd": round(max(1.0, amount), 2),
            "original_currency": orig, "receiving_currency": recv, "is_fraud": is_fraud}


def legit_txn(p, ts, rng):
    cards = p["instruments"].split("|")
    ties = [c for c in p["foreign_currencies"].split("|") if c]
    avg, std = p["avg_amount"], p["std_amount"]

    options = [("card", 0.78), ("bank_transfer", 0.06)]
    if p["uses_zelle"]:
        options.append(("zelle", 0.09))
    if ties:
        options.append(("cross_currency_transfer", 0.07))
    kind = rng.choices([o[0] for o in options], weights=[o[1] for o in options])[0]

    if kind == "card":
        # mostly the first (main) card; very occasionally a brand-new card
        ttype = rng.choice(CARD_TYPES) if rng.random() < 0.01 else rng.choices(
            cards, weights=[3] + [1] * (len(cards) - 1))[0]
        amount = rng.gauss(avg, std) * (0.8 if ttype.startswith("debit") else 1.0)
        if rng.random() < 0.03:  # occasional legitimately large purchase
            amount = avg * rng.uniform(2.5, 6)
        r = rng.random()
        if r < 0.93:
            recv = HOME_CURRENCY
        elif r < 0.97 and ties:
            recv = rng.choice(ties)          # shopping in a country they have ties to
        else:
            recv = rng.choice(MAJOR_LIST)    # travel / online shop abroad
        if ttype.startswith("debit_card"):
            recv = HOME_CURRENCY  # debit card purchases use the same currency on both sides
        return txn(ttype, amount, HOME_CURRENCY, recv, ts, 0)

    if kind == "zelle":
        return txn("zelle", avg * rng.uniform(0.3, 3), HOME_CURRENCY, HOME_CURRENCY, ts, 0)

    if kind == "bank_transfer":
        return txn("bank_transfer", avg * rng.uniform(2, 8), HOME_CURRENCY, HOME_CURRENCY, ts, 0)

    # cross-currency: mostly sending money abroad, sometimes receiving it
    foreign = rng.choice(ties)
    amount = avg * rng.uniform(1.5, 7)
    if rng.random() < 0.7:
        return txn("cross_currency_transfer", amount, HOME_CURRENCY, foreign, ts, 0)
    return txn("cross_currency_transfer", amount, foreign, HOME_CURRENCY, ts, 0)


def unfamiliar_currency(p, rng):
    familiar = {HOME_CURRENCY} | set(c for c in p["foreign_currencies"].split("|") if c)
    pool = MAJOR_LIST if rng.random() < 0.3 else CURRENCIES
    return rng.choice([c for c in pool if c not in familiar])


def fraud_txn(p, ts, scenario, rng):
    """A fraudulent transaction breaks the person's pattern in several (random) ways."""
    avg, std = p["avg_amount"], p["std_amount"]
    cards = p["instruments"].split("|")
    low_and_slow = rng.random() < 0.2  # amount looks normal - hard to catch
    big = lambda lo, hi: rng.gauss(avg, std) if low_and_slow else avg * rng.uniform(lo, hi)

    if scenario == "card":  # stolen or cloned card
        stolen = rng.choice(cards) if rng.random() < 0.5 else rng.choice(
            [c for c in CARD_TYPES if c not in cards])
        foreign_ok = stolen.startswith("credit_card")  # debit cards keep one currency
        recv = unfamiliar_currency(p, rng) if foreign_ok and rng.random() < 0.5 else HOME_CURRENCY
        return txn(stolen, big(3, 20), HOME_CURRENCY, recv, ts, 1)
    if scenario == "zelle":  # scam / account takeover paying out via Zelle
        return txn("zelle", big(4, 25), HOME_CURRENCY, HOME_CURRENCY, ts, 1)
    if scenario == "bank_transfer":  # account takeover draining the account
        return txn("bank_transfer", big(6, 40), HOME_CURRENCY, HOME_CURRENCY, ts, 1)
    # money sent abroad to a currency the person never uses
    return txn("cross_currency_transfer", big(4, 30), HOME_CURRENCY, unfamiliar_currency(p, rng), ts, 1)


def make_transactions(p, start, end, rng):
    txns = []
    day = start
    while day < end:
        # ~2.5 normal transactions per day, mostly inside active hours
        for _ in range(np.random.poisson(2.5)):
            if rng.random() < 0.03:
                hour = rng.randint(0, 23)   # the odd late-night legit purchase
            else:
                hour = rng.randint(p["active_start_hour"], p["active_end_hour"])
            ts = day.replace(hour=hour, minute=rng.randint(0, 59), second=0)
            if ts < end:
                txns.append(legit_txn(p, ts, rng))

        # ~3% of days contain a fraud event; some are bursts of several transactions
        if rng.random() < 0.03:
            scenario = rng.choices(["card", "zelle", "bank_transfer", "cross_currency"],
                                   weights=[40, 20, 15, 25])[0]
            ts = day.replace(hour=rng.randint(0, 23), minute=rng.randint(0, 59), second=0)
            if rng.random() < 0.55:
                ts = ts.replace(hour=rng.randint(0, 4))
            for k in range(rng.choice([1, 1, 1, 2, 3, 4])):
                t = fraud_txn(p, ts + timedelta(minutes=k * rng.randint(2, 15)), scenario, rng)
                if t["timestamp"] < end:
                    txns.append(t)
        day += timedelta(days=1)

    txns.sort(key=lambda t: t["timestamp"])
    for t in txns:
        t["person_id"] = p["person_id"]
    return txns


def generate(num_persons=40, days=90, seed=RANDOM_SEED):
    rng = random.Random(seed)
    np.random.seed(seed)

    end = datetime.now().replace(minute=0, second=0, microsecond=0)
    start = (end - timedelta(days=days)).replace(hour=0)

    persons = make_persons(num_persons, rng, seed)
    all_txns = []
    for p in persons:
        all_txns.extend(make_transactions(p, start, end, rng))

    persons_df = pd.DataFrame(persons)
    # Number the transactions in time order, in the same format the app uses for new ones.
    all_txns.sort(key=lambda t: (t["timestamp"], t["person_id"]))
    txns_df = pd.DataFrame(all_txns)
    txns_df.insert(0, "transaction_id", [format_transaction_id(i + 1) for i in range(len(txns_df))])
    txns_df["timestamp"] = txns_df["timestamp"].apply(lambda t: t.isoformat(timespec="minutes"))
    txns_df = txns_df[TRANSACTION_FIELDS + ["is_fraud"]]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    persons_df.to_csv(PERSONS_CSV, index=False)
    txns_df.to_csv(TRANSACTIONS_CSV, index=False)

    print(f"Generated {len(persons_df)} persons and {len(txns_df)} transactions "
          f"({txns_df['is_fraud'].sum()} fraud, {txns_df['is_fraud'].mean():.2%}).")
    print(f"  -> {PERSONS_CSV}\n  -> {TRANSACTIONS_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--persons", type=int, default=40)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    generate(args.persons, args.days, args.seed)
