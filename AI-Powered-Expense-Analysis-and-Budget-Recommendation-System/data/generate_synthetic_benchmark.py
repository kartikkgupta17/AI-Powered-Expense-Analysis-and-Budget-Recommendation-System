"""Generate a clearly labeled synthetic transaction benchmark dataset.

This script preserves data/sample_data.csv untouched and writes an expanded
synthetic dataset (data/synthetic_transactions_benchmark.csv) featuring:
- Diverse merchant brands and generic spending narratives
- UPI/POS/NEFT/Autopay formatting noise, reference IDs, and abbreviations
- Merchant group identifiers (merchant_group) to support StratifiedGroupKFold
  without description template leakage between training and test partitions.

NOTE: All rows are synthetically generated for reproducible benchmarking and
do not represent real-world bank distributions.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42

# Each entry: (merchant_group, category, amount_range, narrative_templates)
# Multiple distinct merchant groups per category allow group-aware train/test splits
# where test groups evaluate unseen brands/templates.
MERCHANT_CATALOG: List[Tuple[str, str, Tuple[float, float], List[str]]] = [
    # Food
    ("food_swiggy", "Food", (140, 1200), [
        "Swiggy food order", "UPI/SWIGGY/DINNER ORDER", "POS SWIGGY INSTAMART GROCERIES",
        "Swiggy meal delivery", "Swiggy lunch order",
    ]),
    ("food_zomato", "Food", (150, 1500), [
        "Zomato food delivery", "UPI-ZOMATO-RESTAURANT-BILL", "Zomato pizza order",
        "Zomato cafe dining", "Zomato lunch order",
    ]),
    ("food_bigbazaar", "Food", (350, 3800), [
        "Big Bazaar groceries", "Big Bazaar supermarket grocery", "POS BIG BAZAAR FRESH VEGETABLES",
        "Big Bazaar monthly groceries", "Grocery store food staples",
    ]),
    ("food_cafe", "Food", (90, 750), [
        "Cafe Coffee Day espresso", "Starbucks coffee beverage", "Bakery snacks & tea",
        "Local cafe breakfast", "Third Wave coffee dining",
    ]),
    ("food_dominos", "Food", (220, 1300), [
        "Dominos pizza order", "Pizza Hut dinner meal", "McDonalds burger meal",
        "KFC food takeaway", "Restaurant dinner dining",
    ]),
    ("food_quickcommerce", "Food", (180, 2600), [
        "Blinkit grocery delivery", "Zepto fresh groceries", "BigBasket daily vegetables",
        "DMart Ready grocery basket", "Supermarket dairy and fruits",
    ]),
    ("food_mess_dining", "Food", (120, 1800), [
        "Haldirams restaurant lunch", "Saravana Bhavan tiffin meal", "Office canteen lunch",
        "South Indian breakfast dining", "Biryani house food order",
    ]),

    # Travel
    ("travel_ola", "Travel", (85, 950), [
        "Ola cab ride", "UPI/OLA/AUTO RIDE", "Ola airport cab trip",
        "Ola mini cab commute", "Ola outstation cab",
    ]),
    ("travel_uber", "Travel", (90, 1100), [
        "Uber ride trip", "POS UBER INDIA CAB", "Uber auto commute",
        "Uber airport taxi ride", "Uber moto trip",
    ]),
    ("travel_air", "Travel", (2200, 9500), [
        "IndiGo flight ticket", "Vistara airline flight booking", "Air India flight ticket",
        "Akasa Air travel ticket", "Airport domestic flight fare",
    ]),
    ("travel_rail", "Travel", (180, 3200), [
        "IRCTC train ticket", "IRCTC railway reservation", "Indian Railways express ticket",
        "Tatkal train ticket booking", "RedBus intercity bus ticket",
    ]),
    ("travel_metro", "Travel", (50, 1200), [
        "Metro card recharge", "Namma Metro smartcard topup", "DMRC metro commute pass",
        "FASTag highway toll recharge", "City bus transit pass",
    ]),
    ("travel_fuel", "Travel", (300, 4200), [
        "IndianOil petrol pump fuel", "HPCL fuel station diesel", "BPCL petrol refill",
        "Shell fuel pump petrol", "Rapido bike taxi ride",
    ]),

    # Shopping
    ("shop_amazon", "Shopping", (250, 6500), [
        "Amazon India purchase", "Amazon electronics accessory", "POS AMAZON SHOPPING ORDER",
        "Amazon home appliances", "Amazon apparel order",
    ]),
    ("shop_flipkart", "Shopping", (299, 5800), [
        "Flipkart order shopping", "Flipkart fashion footwear", "UPI-FLIPKART-RETAIL-ORDER",
        "Flipkart household item", "Flipkart gadget purchase",
    ]),
    ("shop_fashion", "Shopping", (450, 4900), [
        "Myntra clothes shopping", "Ajio fashion apparel", "Zudio clothing store",
        "Westside garments purchase", "Pantaloons apparel shopping",
    ]),
    ("shop_electronics", "Shopping", (600, 9500), [
        "Reliance Digital electronics", "Croma retail appliance store", "Vijay Sales electronics",
        "Apple accessories retail", "Decathlon sports gear shopping",
    ]),
    ("shop_retail_mart", "Shopping", (300, 4200), [
        "D-Mart household shopping", "Nykaa cosmetics shopping", "Ikea home decor purchase",
        "Lenskart eyewear retail", "Shoppers Stop department store",
    ]),

    # Entertainment
    ("ent_streaming", "Entertainment", (149, 999), [
        "Netflix subscription", "AUTOPAY NETFLIX STREAMING", "Spotify premium music",
        "YouTube Premium subscription", "Disney Hotstar annual plan",
    ]),
    ("ent_cinema", "Entertainment", (220, 1600), [
        "BookMyShow movie ticket", "PVR Cinemas movie show", "INOX multiplex movie",
        "Cinepolis weekend film ticket", "Live concert event ticket",
    ]),
    ("ent_gaming", "Entertainment", (250, 3500), [
        "Steam game purchase", "PlayStation Store game", "Xbox Game Pass subscription",
        "Nintendo eShop digital game", "Google Play game topup",
    ]),
    ("ent_ott_books", "Entertainment", (199, 1800), [
        "Amazon Prime Video membership", "SonyLIV streaming subscription", "Kindle ebook purchase",
        "Audible audiobook subscription", "Bowling arcade leisure outing",
    ]),

    # Utilities
    ("util_electricity", "Utilities", (450, 5200), [
        "Electricity bill payment", "BESCOM power utility bill", "Tata Power electricity bill",
        "MSEDCL monthly power bill", "TANGEDCO electricity board bill",
    ]),
    ("util_telecom", "Utilities", (199, 1499), [
        "Airtel mobile recharge", "Jio prepaid mobile plan", "Vi postpaid telecom bill",
        "BSNL landline utility bill", "Airtel postpaid phone bill",
    ]),
    ("util_water_gas", "Utilities", (300, 1900), [
        "Water bill municipal utility", "LPG gas cylinder refill", "Indane cooking gas booking",
        "Mahanagar piped gas bill", "BWSSB water supply bill",
    ]),
    ("util_broadband", "Utilities", (499, 2100), [
        "Broadband internet bill", "ACT Fibernet monthly bill", "JioFiber broadband plan",
        "Hathway wifi internet bill", "Society maintenance utility fee",
    ]),

    # Health
    ("health_apollo", "Health", (120, 3200), [
        "Apollo pharmacy medicines", "Apollo Clinic doctor visit", "UPI/APOLLO/PHARMACY BILL",
        "Apollo Diagnostics blood test", "Apollo medical prescription",
    ]),
    ("health_medplus", "Health", (100, 2400), [
        "MedPlus medicines store", "Tata 1mg pharmacy order", "Pharmeasy medical supplies",
        "Netmeds prescription medicine", "Local chemist pharmacy bill",
    ]),
    ("health_gym", "Health", (800, 4500), [
        "Gym membership renewal", "CultFit fitness membership", "Yoga studio monthly pass",
        "Gold Gym fitness subscription", "Swimming club health pass",
    ]),
    ("health_clinic", "Health", (350, 4800), [
        "Doctor consultation clinic", "Dental checkup clinic fee", "Dr Lal PathLabs diagnostic test",
        "Eye hospital consultation", "Physiotherapy health session",
    ]),
]


def _inject_realistic_noise(template: str, rng: np.random.Generator) -> str:
    """Wrap clean template phrases in realistic bank/UPI/POS narrative patterns."""
    ref_num = int(rng.integers(100000000, 999999999))
    card_last4 = int(rng.integers(1000, 9999))
    day_tag = f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}"
    style = rng.choice(
        ["plain", "upi", "pos", "autopay", "ref", "abbreviated"],
        p=[0.30, 0.25, 0.15, 0.10, 0.12, 0.08],
    )
    if style == "plain":
        return template
    if style == "upi":
        handle = rng.choice(["okicici", "okhdfcbank", "ybl", "oksbi"])
        return f"UPI/{ref_num}/{template.upper()}@{handle}"
    if style == "pos":
        return f"POS XXXX{card_last4} {template.upper()} {day_tag}"
    if style == "autopay":
        return f"AUTOPAY ACH {template} REF#{card_last4}"
    if style == "ref":
        return f"{template} - TxnID {ref_num}"
    # Mild abbreviations / case variation
    abbrev = (
        template.lower()
        .replace("subscription", "subs")
        .replace("electricity", "electr")
        .replace("medicines", "meds")
        .replace("recharge", "rechrg")
        .replace("consultation", "consult")
        .replace("groceries", "groc")
    )
    return abbrev


def generate_benchmark_dataset(
    n_rows: int = 1800,
    seed: int = RANDOM_SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a deterministic, balanced, noise-injected synthetic transaction dataset."""
    rng = np.random.default_rng(seed)
    start_date = datetime(2024, 1, 1)

    # Group catalog by category for balanced sampling
    by_category: Dict[str, List[Tuple[str, str, Tuple[float, float], List[str]]]] = {}
    for item in MERCHANT_CATALOG:
        by_category.setdefault(item[1], []).append(item)

    categories = sorted(by_category.keys())
    per_cat = n_rows // len(categories)
    remainder = n_rows % len(categories)

    rows = []
    for idx, cat in enumerate(categories):
        count = per_cat + (1 if idx < remainder else 0)
        groups = by_category[cat]
        for j in range(count):
            grp_name, _, (lo, hi), templates = groups[j % len(groups)]
            raw_phrase = templates[int(rng.integers(0, len(templates)))]
            description = _inject_realistic_noise(raw_phrase, rng)
            # Log-normal-ish realistic skew within category bounds
            raw_amt = float(rng.uniform(lo, hi))
            amount = round(raw_amt, 2)
            # Span 14 months (Jan 2024 - Feb 2025) so multi-year/month trends work well
            day_offset = int(rng.integers(0, 425))
            tx_date = (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "date": tx_date,
                    "description": description,
                    "amount": amount,
                    "category": cat,
                    "merchant_group": grp_name,
                    "is_synthetic": True,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "synthetic_transactions_benchmark.csv"
    df_out = generate_benchmark_dataset(n_rows=1800, seed=RANDOM_SEED, output_path=out)
    print(f"Generated {len(df_out)} synthetic benchmark rows at {out}")
    print(df_out["category"].value_counts().to_dict())
