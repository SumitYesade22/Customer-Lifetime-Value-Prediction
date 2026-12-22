"""Create a realistic 5-year dataset for a made-up Indian online store.

How it works:
1. Give every customer hidden habits (how often they buy, love of sales, festivals...).
2. For every day, turn those habits into a chance of ordering, then roll the dice.
3. Fill each order with products, discounts, payments, cancellations and returns.
4. Add the kind of mistakes found in real company data.

Real inputs: wholesale order sizes and order hours come from UCI Online Retail II,
and price growth comes from India's CPI. Everything else is an assumption.

Run:  python scripts/generate_synthetic.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 30_000
START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31")
CHANGE_DATE = pd.Timestamp("2024-07-01")  # a competitor launches: planned drift

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
TRUTH = OUT / "_ground_truth"
REFERENCE = ROOT / "data" / "raw" / "reference"

rng = np.random.default_rng(SEED)
DAYS = pd.date_range(START, END)
N_DAYS = len(DAYS)

# ---------------------------------------------------------------- settings

# Hidden habits. yearly_rate = normal orders per year; festival and sale = how much
# more likely an order is on those days; life = average years before leaving.
PERSONAS = pd.DataFrame(
    [
        ("loyal",           0.13, 8.0,   1.0, 1.0, 6.0),
        ("regular",         0.33, 3.0,   1.5, 1.5, 3.0),
        ("discount_seeker", 0.19, 0.9,   1.5, 16., 3.0),
        ("festival_only",   0.12, 0.2, 150.0, 3.0, 5.0),
        ("one_time",        0.20, 0.25,  1.0, 1.0, 0.8),
        ("business",        0.03, 5.0,   0.5, 0.3, 5.0),
    ],
    columns=["persona", "share", "yearly_rate", "festival", "sale", "life"],
)

# city, state, tier, share of customers, other spellings seen in the raw data
CITIES = [
    ("Mumbai", "Maharashtra", 1, 13, ["Bombay", "MUMBAI", "mumbai "]),
    ("Delhi", "Delhi", 1, 13, ["New Delhi", "DELHI", "delhi"]),
    ("Bengaluru", "Karnataka", 1, 12, ["Bangalore", "bengaluru", "BANGALORE"]),
    ("Hyderabad", "Telangana", 1, 8, ["Hydrabad", "hyderabad"]),
    ("Chennai", "Tamil Nadu", 1, 7, ["Madras", "chennai "]),
    ("Pune", "Maharashtra", 1, 7, ["Poona", "PUNE"]),
    ("Kolkata", "West Bengal", 1, 6, ["Calcutta", "kolkata"]),
    ("Ahmedabad", "Gujarat", 1, 5, ["Ahemdabad", "ahmedabad"]),
    ("Jaipur", "Rajasthan", 2, 4, ["JAIPUR", "jaipur"]),
    ("Lucknow", "Uttar Pradesh", 2, 4, ["lucknow ", "LUCKNOW"]),
    ("Kochi", "Kerala", 2, 3, ["Cochin", "kochi"]),
    ("Indore", "Madhya Pradesh", 2, 3, ["indore"]),
    ("Nagpur", "Maharashtra", 2, 3, ["nagpur"]),
    ("Coimbatore", "Tamil Nadu", 2, 2, ["Kovai", "coimbatore"]),
    ("Patna", "Bihar", 2, 2, ["patna"]),
    ("Vadodara", "Gujarat", 2, 2, ["Baroda", "vadodara"]),
    ("Nashik", "Maharashtra", 3, 2, ["Nasik"]),
    ("Kota", "Rajasthan", 3, 1, ["kota"]),
    ("Thrissur", "Kerala", 3, 1, ["Trichur"]),
    ("Gaya", "Bihar", 3, 1, ["gaya"]),
    ("Hubballi", "Karnataka", 3, 1, ["Hubli"]),
]

# category: (typical price in INR, price spread, sale discount, return chance, products, items)
CATEGORIES = {
    "Fashion":        (900, 0.55, 0.38, 0.17, 260, ["Kurta", "T-Shirt", "Jeans", "Saree", "Shirt", "Dress", "Jacket"]),
    "Footwear":       (1300, 0.50, 0.32, 0.14, 110, ["Sneakers", "Sandals", "Running Shoes", "Flats"]),
    "Electronics":    (2600, 0.90, 0.20, 0.06, 130, ["Headphones", "Power Bank", "Smartwatch", "Speaker", "Charger", "Tablet"]),
    "Home & Kitchen": (750, 0.70, 0.25, 0.05, 220, ["Cookware Set", "Bottle", "Lamp", "Storage Box", "Mixer", "Knife Set"]),
    "Beauty":         (420, 0.50, 0.22, 0.03, 160, ["Face Wash", "Lipstick", "Shampoo", "Perfume", "Sunscreen"]),
    "Home Decor":     (600, 0.65, 0.28, 0.06, 150, ["Diya Set", "Wall Clock", "Cushion Cover", "Candle", "Photo Frame", "Vase"]),
    "Toys & Gifts":   (650, 0.60, 0.25, 0.05, 110, ["Board Game", "Soft Toy", "Gift Box", "Puzzle"]),
    "Stationery":     (220, 0.55, 0.12, 0.02, 100, ["Notebook", "Pen Set", "Planner", "Desk Organiser"]),
}
BRANDS = ["Aravya", "Nirvi", "Kestro", "UrbanTula", "Zenvika", "Miraaki", "Dhruvon", "Lumeya", "Tarini", "Boldwick"]

# real festival dates; weight = effect on shopping; state = only celebrated widely there
FESTIVALS = [
    ("Makar Sankranti / Pongal", 0.10, "Tamil Nadu", ["2021-01-14", "2022-01-14", "2023-01-15", "2024-01-15", "2025-01-14"]),
    ("Holi", 0.12, None, ["2021-03-29", "2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14"]),
    ("Eid al-Fitr", 0.12, None, ["2021-05-14", "2022-05-03", "2023-04-22", "2024-04-11", "2025-03-31"]),
    ("Raksha Bandhan", 0.20, None, ["2021-08-22", "2022-08-11", "2023-08-30", "2024-08-19", "2025-08-09"]),
    ("Onam", 0.60, "Kerala", ["2021-08-21", "2022-09-08", "2023-08-29", "2024-09-15", "2025-09-05"]),
    ("Dussehra", 0.30, None, ["2021-10-15", "2022-10-05", "2023-10-24", "2024-10-12", "2025-10-02"]),
    ("Diwali", 1.00, None, ["2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20"]),
    ("Christmas", 0.15, None, [f"{y}-12-25" for y in range(2021, 2026)]),
]


def build_calendar():
    """Festivals are real. Store sales are invented, with the day they were announced."""
    rows = []
    for name, weight, state, dates in FESTIVALS:
        for date in pd.to_datetime(dates):
            rows.append((name, "festival", date, date, pd.NaT, np.nan, state or "All India"))
    diwali = dict(zip(range(2021, 2026), pd.to_datetime(FESTIVALS[6][3])))
    for year in range(2021, 2026):
        sales = [
            ("Republic Day Sale", f"{year}-01-20", 7, 0.8),
            ("Summer Sale", f"{year}-05-03", 6, 0.7),
            ("Freedom Sale", f"{year}-08-06", 6, 0.8),
            ("Big Festive Sale", diwali[year] - pd.Timedelta(days=22), 9, 1.2),
            ("Year End Sale", f"{year}-12-22", 9, 0.9),
        ]
        for name, start, length, strength in sales:
            start = pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(-1, 2)))
            announced = start - pd.Timedelta(days=int(rng.integers(7, 21)))
            rows.append((name, "store_sale", start, start + pd.Timedelta(days=length - 1),
                         announced, strength, "All India"))
    columns = ["event_name", "event_type", "start_date", "end_date", "announced_date", "_strength", "region"]
    return pd.DataFrame(rows, columns=columns).sort_values("start_date").reset_index(drop=True)


def daily_signals(calendar):
    """Return sale strength per day and festival strength per state and day."""
    sale = np.zeros(N_DAYS)
    for row in calendar[calendar.event_type == "store_sale"].itertuples():
        sale[(DAYS >= row.start_date) & (DAYS <= row.end_date)] = row[6]
    states = sorted({c[1] for c in CITIES})
    festival = np.zeros((len(states), N_DAYS))
    for _, weight, only_state, dates in FESTIVALS:
        for date in pd.to_datetime(dates):
            days_before = (date - DAYS).days.to_numpy()
            ramp = np.where((days_before >= 0) & (days_before <= 16), 1 - np.abs(days_before - 5) / 12, 0)
            for i, state in enumerate(states):
                if only_state in (None, state):
                    festival[i] += weight * np.clip(ramp, 0, None)
    return sale, festival, states


def price_index():
    """Yearly price level from real CPI. Months after the last CPI value grow 2% a year."""
    cpi = pd.read_csv(REFERENCE / "fred_india_cpi.csv", parse_dates=["observation_date"])
    cpi = cpi.set_index("observation_date").iloc[:, 0]
    months = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
    out = cpi.reindex(months)
    estimated = out.isna()
    for month in months[estimated]:
        out[month] = out[month - pd.DateOffset(months=1)] * 1.02 ** (1 / 12)
    pd.DataFrame({"month": months, "cpi_index": out.round(2).values, "is_estimated": estimated.values}).to_csv(
        OUT / "cpi_monthly.csv", index=False)
    return (out / out.iloc[0]).to_numpy()


def build_customers():
    n = N_CUSTOMERS
    persona = rng.choice(len(PERSONAS), n, p=PERSONAS.share / PERSONAS.share.sum())
    p = PERSONAS.iloc[persona].reset_index(drop=True)

    # 28% of customers joined before our records begin, the rest join over five years
    old = rng.random(n) < 0.28
    signup_day = np.where(old, -rng.integers(1, 1000, n), (N_DAYS * rng.beta(1.1, 1.2, n)).astype(int))
    # Festive season brings in extra festival-only shoppers
    festive = (~old) & (p.persona == "festival_only").to_numpy()
    diwali_days = np.array([(d - START).days for d in pd.to_datetime(FESTIVALS[6][3])])
    signup_day[festive] = rng.choice(diwali_days, festive.sum()) - rng.integers(1, 18, festive.sum())

    life_days = rng.exponential(p.life.to_numpy() * 365)
    life_days = np.where(old, life_days - signup_day, life_days)  # old customers are still active in 2021

    city = rng.choice(len(CITIES), n, p=np.array([c[3] for c in CITIES]) / sum(c[3] for c in CITIES))
    is_business = (p.persona == "business").to_numpy()
    channels = np.array(["Organic", "Google Ads", "Instagram", "Referral", "Affiliate", "Offline Event"])
    channel = channels[rng.choice(6, n, p=[.34, .22, .20, .12, .08, .04])]
    deal_lover = (p.persona == "discount_seeker").to_numpy() & (rng.random(n) < 0.35)
    channel[deal_lover] = "Affiliate"

    customers = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in rng.permutation(np.arange(100_000, 100_000 + n))],
        "signup_date": START + pd.to_timedelta(signup_day, unit="D"),
        "birth_year": np.clip(rng.normal(1992, 9, n), 1950, 2004).astype(int),
        "gender": rng.choice(["Female", "Male", "Other"], n, p=[.52, .47, .01]),
        "city": [CITIES[c][0] for c in city],
        "state": [CITIES[c][1] for c in city],
        "city_tier": [CITIES[c][2] for c in city],
        "acquisition_channel": channel,
        "marketing_opt_in": np.where(rng.random(n) < 0.63, "Y", "N"),
        # not every business registers its tax number, and a few ordinary buyers do
        "has_gst_number": np.where(rng.random(n) < np.where(is_business, 0.72, 0.004), "Y", "N"),
    })
    noise = lambda sd: rng.lognormal(-sd ** 2 / 2, sd, n)
    hidden = pd.DataFrame({
        "customer_id": customers.customer_id,
        "persona": p.persona,
        "yearly_rate": p.yearly_rate * noise(0.80),
        "festival": p.festival * noise(0.5),
        "sale": p.sale * noise(0.5),
        "spend_level": rng.lognormal(0, 0.50, n) * customers.city_tier.map({1: 1.12, 2: .95, 3: .82}),
        "return_habit": rng.gamma(1.6, 1 / 1.6, n),
        "signup_day": signup_day,
        "last_active_day": signup_day + life_days.astype(int),
    })
    return customers, hidden


def simulate_order_days(customers, hidden, sale, festival, states):
    """For each customer and day, roll the dice: does an order happen?"""
    weekday = np.array([.95, .93, .95, .97, 1.02, 1.10, 1.08])[DAYS.day_of_week]
    covid = np.where((DAYS >= "2021-04-10") & (DAYS <= "2021-06-15"), 0.62, 1.0)
    after_change = DAYS >= CHANGE_DATE
    day_number = np.arange(N_DAYS)
    state_index = customers.state.map({s: i for i, s in enumerate(states)}).to_numpy()
    year_index = DAYS.year.to_numpy() - 2021

    owners, order_days = [], []
    for start in range(0, len(customers), 2000):
        h = hidden.iloc[start:start + 2000]
        m = len(h)
        # habits drift a little every year, so the past never predicts the future perfectly
        yearly_mood = np.exp(np.cumsum(rng.normal(-0.03, 0.22, (m, 5)), axis=1))[:, year_index]
        sale_love = h.sale.to_numpy()[:, None] * np.where(after_change, 0.45, 1.0)
        chance = (h.yearly_rate.to_numpy()[:, None] / 365) * (
            1 + h.festival.to_numpy()[:, None] * festival[state_index[start:start + m]] * 0.55 + sale_love * sale)
        chance *= yearly_mood * weekday * covid * np.where(after_change, 0.88, 1.0)
        active = (day_number >= h.signup_day.to_numpy()[:, None]) & (day_number <= h.last_active_day.to_numpy()[:, None])
        count = rng.poisson(np.clip(chance, 0, 0.8) * active)
        # most new customers place their first order on the day they sign up
        new = np.flatnonzero((h.signup_day.to_numpy() >= 0) & (rng.random(m) < 0.93))
        count[new, h.signup_day.to_numpy()[new]] += 1
        c, d = np.nonzero(count)
        repeat = count[c, d]
        owners.append(np.repeat(c + start, repeat))
        order_days.append(np.repeat(d, repeat))
    return np.concatenate(owners), np.concatenate(order_days)


def build_products():
    rows = []
    for category, (price, spread, _, _, how_many, items) in CATEGORIES.items():
        for _ in range(how_many):
            item, brand = rng.choice(items), rng.choice(BRANDS)
            launch = START - pd.Timedelta(days=30) if rng.random() < 0.6 else START + pd.Timedelta(days=int(rng.integers(0, 1700)))
            rows.append((f"{brand} {item} {rng.choice(list('ABCDEFGHJK'))}{rng.integers(10, 99)}", category, item, brand,
                         price * rng.lognormal(0, spread), launch))
    products = pd.DataFrame(rows, columns=["product_name", "category", "sub_category", "brand", "launch_mrp", "launch_date"])
    products.insert(0, "product_id", [f"P{i:05d}" for i in rng.permutation(np.arange(10_000, 10_000 + len(products)))])
    products["launch_mrp"] = (products.launch_mrp / 10).round().clip(lower=5) * 10 - 1  # prices like 499
    return products


def read_uci_patterns():
    """Real wholesale basket sizes, quantities and order hours."""
    uci = pd.read_csv(ROOT / "data/raw/uci/online_retail_II.csv", dtype={"Invoice": str},
                      usecols=["Invoice", "Quantity", "InvoiceDate", "Customer ID"])
    uci = uci[uci["Customer ID"].notna() & (uci.Quantity > 0)]
    orders = uci.groupby("Invoice").agg(lines=("Quantity", "size"), when=("InvoiceDate", "first"))
    return {
        # UCI sells very cheap items in bulk. Our products cost more, so we scale both down.
        "lines": np.ceil(orders.lines.clip(upper=60) / 3).astype(int).to_numpy(),
        "quantity": np.ceil(uci.Quantity.clip(upper=200) / 6).astype(int).to_numpy(),
        "hour": pd.to_datetime(orders.when).dt.hour.to_numpy(),
    }


def build_orders(customers, hidden, owner, day, sale, festival, states, uci):
    n = len(owner)
    persona = hidden.persona.to_numpy()[owner]
    business = persona == "business"
    hours = np.array([1, .5, .3, .2, .2, .4, 1, 2, 3, 4, 5, 5.5, 5.5, 5, 4.5, 4.5, 5, 5.5, 6.5, 8, 9, 9, 6.5, 3])
    hour = np.where(business, rng.choice(uci["hour"], n), rng.choice(24, n, p=hours / hours.sum()))
    when = DAYS.to_numpy()[day] + pd.to_timedelta(hour * 3600 + rng.integers(0, 3600, n), unit="s").to_numpy()
    progress = day / N_DAYS

    # Cash on delivery slowly loses to UPI, and web slowly loses to the app
    tier = customers.city_tier.to_numpy()[owner]
    cod = np.clip(0.22 + 0.10 * (tier - 1) - 0.16 * progress, 0.04, None)
    upi = 0.33 + 0.25 * progress
    draw = rng.random(n)
    payment = np.select([draw < cod, draw < cod + upi, draw < cod + upi + 0.22, draw < cod + upi + 0.28],
                        ["Cash on Delivery", "UPI", "Credit Card", "Net Banking"], "Debit Card")
    channel = np.where(rng.random(n) < 0.45 + 0.30 * progress, "App", "Website")

    deal = np.select([persona == "discount_seeker", persona == "loyal", business], [0.42, 0.14, 0.03], 0.17)
    coupon = np.where(rng.random(n) < deal, rng.choice(["SAVE10", "FLAT150", "APP5", "WELCOME15"], n, p=[.4, .25, .25, .1]), "")
    first = ~pd.Series(owner).duplicated().to_numpy()  # rows are not sorted yet, fixed below
    order = np.lexsort((when, owner))
    first[:] = False
    first[order[np.r_[True, owner[order][1:] != owner[order][:-1]]]] = True
    coupon[(coupon == "WELCOME15") & ~first] = "SAVE10"

    status = np.where(rng.random(n) < 0.035, "Cancelled", "Delivered").astype(object)
    refused = (payment == "Cash on Delivery") & (rng.random(n) < 0.09)
    status[refused & (status == "Delivered")] = "Refused at Door"

    orders = pd.DataFrame({"owner": owner, "day": day, "order_ts": when, "sales_channel": channel,
                           "payment_method": payment, "coupon_code": coupon, "order_status": status,
                           "business": business, "sale": sale[day]})
    orders = orders.sort_values("order_ts", kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", [f"ORD{i:07d}" for i in 1_000_000 + np.cumsum(rng.integers(1, 4, n))])
    return orders


def build_items(orders, hidden, products, prices, uci):
    n = len(orders)
    business = orders.business.to_numpy()
    lines = np.where(business, rng.choice(uci["lines"], n), 1 + rng.poisson(0.75 + 0.5 * (orders.sale > 0)))
    row = np.repeat(np.arange(n), lines)
    total = len(row)
    owner, day, is_business = orders.owner.to_numpy()[row], orders.day.to_numpy()[row], business[row]

    # Each customer has favourite categories; popular products sell far more than others
    popularity = np.array([.25, .10, .10, .19, .16, .10, .05, .05])
    taste = rng.dirichlet(popularity * 6, len(hidden))
    is_b2b = (hidden.persona == "business").to_numpy()
    taste[is_b2b] = rng.dirichlet(np.array([.04, .02, .06, .28, .05, .25, .12, .18]) * 8, is_b2b.sum())
    category = (rng.random(total)[:, None] > np.cumsum(taste, axis=1)[owner]).sum(axis=1).clip(max=7)
    launch_day = (products.launch_date - START).dt.days.to_numpy()
    chosen = np.empty(total, dtype=int)
    for i, name in enumerate(CATEGORIES):
        pool = np.flatnonzero(products.category == name)
        pool = pool[np.argsort(launch_day[pool] + rng.normal(0, 400, len(pool)))]
        weight = 1 / np.arange(3, len(pool) + 3) ** 0.75
        mine = np.flatnonzero(category == i)
        chosen[mine] = rng.choice(pool, len(mine), p=weight / weight.sum())
        for _ in range(30):  # a product cannot be sold before its launch
            early = mine[launch_day[chosen[mine]] > day[mine]]
            if len(early) == 0:
                break
            chosen[early] = rng.choice(pool, len(early), p=weight / weight.sum())

    keep = ~pd.DataFrame({"r": row, "p": chosen}).duplicated().to_numpy() & (launch_day[chosen] <= day)
    row, owner, day, is_business, chosen, category = (a[keep] for a in (row, owner, day, is_business, chosen, category))
    total = len(row)

    # Shoppers with a higher spend level pay more by picking pricier sizes and versions
    month = (DAYS.year.to_numpy()[day] - 2021) * 12 + DAYS.month.to_numpy()[day] - 1
    half_year = (month // 6) * 6  # shops change price tags twice a year, not monthly
    level = hidden.spend_level.to_numpy()[owner]
    version = np.select([level > 1.45, level < 0.75], [1.25, 0.90], 1.0)
    mrp = np.maximum(np.round(products.launch_mrp.to_numpy()[chosen] * prices[half_year] * version / 10), 5) * 10 - 1

    depth = np.array([c[2] for c in CATEGORIES.values()])[category]
    everyday = np.where(rng.random(total) < 0.35, rng.choice([.05, .10, .15, .20], total), 0)
    on_sale = np.clip(depth * orders.sale.to_numpy()[row] * rng.normal(1, .3, total), 0, .7)
    discount = np.where((orders.sale.to_numpy()[row] > 0) & (rng.random(total) < 0.85), on_sale, everyday)
    discount = np.where(is_business, np.maximum(rng.choice([.15, .2, .25, .3], total), everyday), discount)
    quantity = np.where(is_business, rng.choice(uci["quantity"], total), 1 + (rng.random(total) < .14) + (rng.random(total) < .03))

    return pd.DataFrame({"order_id": orders.order_id.to_numpy()[row], "product_id": products.product_id.to_numpy()[chosen],
                         "quantity": quantity, "mrp": mrp, "selling_price": np.round(mrp * (1 - discount), 0),
                         "_row": row, "_owner": owner, "_category": category})


def add_order_totals(orders, items):
    """Coupon and shipping are charged on the whole order, not on one product."""
    subtotal = (items.quantity * items.selling_price).groupby(items._row).sum().reindex(orders.index).fillna(0)
    rate = orders.coupon_code.map({"SAVE10": .10, "APP5": .05, "WELCOME15": .15}).fillna(0)
    cap = orders.coupon_code.map({"SAVE10": 500, "APP5": 250, "WELCOME15": 400}).fillna(0)
    coupon = np.minimum(subtotal * rate, cap)
    coupon = coupon.where(orders.coupon_code != "FLAT150", np.where(subtotal >= 799, 150, 0))
    orders["coupon_discount"] = coupon.round(0)
    orders["shipping_fee"] = np.where(subtotal >= 499, 0, 49)
    return orders


def build_returns(orders, items, hidden):
    base = np.array([c[3] for c in CATEGORIES.values()])[items._category]
    chance = np.clip(base * hidden.return_habit.to_numpy()[items._owner], 0, .75)
    chance = np.where(orders.business.to_numpy()[items._row], 0.035, chance)
    delivered = orders.order_status.to_numpy()[items._row] == "Delivered"
    r = items[delivered & (rng.random(len(items)) < chance)].copy()
    lag = np.clip(rng.lognormal(2.35, 0.55, len(r)), 2, 75)
    ts = orders.order_ts.to_numpy()[r._row] + pd.to_timedelta((lag * 86400).astype(int), unit="s").to_numpy()
    r["return_ts"] = ts
    r["quantity"] = np.where(rng.random(len(r)) < .8, r.quantity, np.ceil(r.quantity * rng.random(len(r)))).astype(int).clip(1)
    # the refund is what was really paid, so the coupon share is taken off
    subtotal = (items.quantity * items.selling_price).groupby(items._row).sum()
    paid_share = 1 - orders.coupon_discount.to_numpy()[r._row] / subtotal.loc[r._row].to_numpy()
    r["refund_amount"] = (r.quantity * r.selling_price * paid_share).round(0)
    r["reason"] = rng.choice(["Size or fit issue", "Damaged", "Not as described", "Changed mind", "Late delivery"], len(r),
                             p=[.30, .18, .22, .22, .08])
    not_worn = ~r._category.isin([0, 1]) & (r.reason == "Size or fit issue")
    r.loc[not_worn, "reason"] = "Changed mind"
    r = r[r.return_ts <= END + pd.Timedelta(days=1)].sort_values("return_ts").reset_index(drop=True)
    r.insert(0, "return_id", [f"RET{i:06d}" for i in range(100_001, 100_001 + len(r))])
    return r[["return_id", "order_id", "product_id", "return_ts", "quantity", "refund_amount", "reason"]]


def build_tickets(orders, returns):
    returned = orders.order_id.isin(returns.order_id).to_numpy()
    chance = np.where(returned, .22, .035) + np.where(orders.order_status != "Delivered", .10, 0)
    t = orders[rng.random(len(orders)) < chance]
    k = len(t)
    issue = np.where(t.order_id.isin(returns.order_id), "Return or refund",
                     rng.choice(["Late delivery", "Payment issue", "Product question", "Wrong item"], k, p=[.45, .2, .22, .13]))
    opened = t.order_ts.to_numpy() + pd.to_timedelta(rng.integers(3600, 12 * 86400, k), unit="s").to_numpy()
    tickets = pd.DataFrame({"ticket_id": [f"T{i:06d}" for i in range(1, k + 1)], "order_id": t.order_id.to_numpy(),
                            "customer_id": t.customer_id.to_numpy(), "opened_ts": opened, "issue_type": issue,
                            "resolution_hours": np.round(rng.lognormal(3.1, .8, k), 1)})
    tickets["satisfaction_score"] = np.where(rng.random(k) < .42, np.clip(np.round(rng.normal(
        4.1 - tickets.resolution_hours / 60, 1)), 1, 5), np.nan)
    return tickets[tickets.opened_ts <= END + pd.Timedelta(days=1)]


def add_mistakes(customers, orders, items, returns):
    """Damage a small part of the data on purpose and keep a list of what was done."""
    log = []
    pick = lambda table, share: table.index[rng.random(len(table)) < share]

    def note(table, issue, count):
        log.append((table, issue, int(count)))

    # customers
    i = pick(customers, .11)
    spelling = {c[0]: c[4] for c in CITIES}
    customers.loc[i, "city"] = [rng.choice(spelling[c]) for c in customers.loc[i, "city"]]
    note("customers", "city written in another way", len(i))
    i = pick(customers, .12)
    customers.loc[i, "gender"] = customers.loc[i, "gender"].map({"Female": "F", "Male": "M", "Other": "other"})
    note("customers", "gender written in another way", len(i))
    i = pick(customers, .07)
    customers.loc[i, "gender"] = np.nan
    note("customers", "gender missing", len(i))
    customers["birth_year"] = customers.birth_year.astype("Int64")
    older = customers.birth_year < 1980  # older customers skip this field more often
    i = customers.index[rng.random(len(customers)) < np.where(older, .30, .15)]
    customers.loc[i, "birth_year"] = pd.NA
    note("customers", "birth_year missing, more often for older customers", len(i))
    i = customers.index[customers.birth_year.notna()].to_series().sample(140, random_state=SEED)
    customers.loc[i, "birth_year"] = rng.choice([1900, 2024, 1970, 2025], len(i), p=[.5, .2, .1, .2])
    note("customers", "birth_year impossible or a default value", len(i))
    i = pick(customers, .03)
    customers.loc[i, "acquisition_channel"] = np.nan
    note("customers", "acquisition_channel missing", len(i))
    copies = customers.sample(260, random_state=SEED)
    customers = pd.concat([customers, copies]).sample(frac=1, random_state=SEED)
    note("customers", "duplicate rows", len(copies))

    # orders
    guest = rng.random(len(orders)) < np.where(orders.business, .005, .06)
    orders.loc[guest, "customer_id"] = np.nan
    note("orders", "customer_id missing because of guest checkout", guest.sum())
    i = pick(orders, .05)
    orders.loc[i, "payment_method"] = orders.loc[i, "payment_method"].map({
        "UPI": "upi", "Cash on Delivery": "COD", "Credit Card": "credit card", "Debit Card": "DebitCard", "Net Banking": "NetBanking"})
    note("orders", "payment_method written in another way", len(i))
    text = orders.order_ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    i = pick(orders, .03)
    text.loc[i] = orders.loc[i, "order_ts"].dt.strftime("%d/%m/%Y %H:%M")
    orders["order_ts"] = text
    note("orders", "order_ts in day/month/year format", len(i))

    # order items
    items["selling_price"] = items.selling_price.astype(object)
    i = pick(items, .012)
    items.loc[i, "selling_price"] = [f"Rs. {v:,.0f}" for v in items.loc[i, "selling_price"]]
    note("order_items", "selling_price saved as text", len(i))
    rest = items.index.difference(i)
    i = rng.choice(rest, 45, replace=False)
    items.loc[i, "selling_price"] = [v * 100 for v in items.loc[i, "selling_price"]]
    note("order_items", "selling_price 100 times too high", len(i))
    i = rng.choice(rest, 700, replace=False)
    items.loc[i, "selling_price"] = 0.0
    note("order_items", "selling_price is zero: free gift", len(i))
    i = pick(items, .009)
    items.loc[i, "mrp"] = np.nan
    note("order_items", "mrp missing", len(i))
    i = rng.choice(items.index, 160, replace=False)
    items.loc[i, "product_id"] = [f"P9{v:04d}" for v in rng.integers(0, 40, len(i))]
    note("order_items", "product_id not in products", len(i))
    copies = items.sample(frac=.007, random_state=SEED)
    items = pd.concat([items, copies]).sort_index(kind="stable")
    note("order_items", "duplicate rows", len(copies))

    # returns
    i = rng.choice(returns.index, 90, replace=False)
    returns.loc[i, "return_ts"] = returns.loc[i, "return_ts"] - pd.Timedelta(days=365)
    note("returns", "return dated one year too early", len(i))
    i = pick(returns, .10)
    returns.loc[i, "reason"] = np.nan
    note("returns", "reason missing", len(i))

    # test orders made by the store's own team
    tests = orders.sample(60, random_state=SEED).copy()
    tests["order_id"] = [f"TEST{i:04d}" for i in range(60)]
    tests["customer_id"] = "TEST_USER"
    test_items = pd.DataFrame({"order_id": tests.order_id, "product_id": rng.choice(items.product_id, 60),
                               "quantity": 1, "mrp": 1.0, "selling_price": 1.0})
    orders = pd.concat([orders, tests])
    items = pd.concat([items, test_items])
    note("orders", "test orders", len(tests))
    return customers, orders, items, returns, pd.DataFrame(log, columns=["table", "issue", "rows"])


def main():
    TRUTH.mkdir(parents=True, exist_ok=True)
    calendar = build_calendar()
    sale, festival, states = daily_signals(calendar)
    prices = price_index()
    uci = read_uci_patterns()

    customers, hidden = build_customers()
    owner, day = simulate_order_days(customers, hidden, sale, festival, states)
    products = build_products()
    orders = build_orders(customers, hidden, owner, day, sale, festival, states, uci)
    items = build_items(orders, hidden, products, prices, uci)
    orders = orders[orders.index.isin(items._row)]
    full = orders.reindex(range(len(owner)))  # keeps row numbers lined up with items._row
    orders = add_order_totals(orders.copy(), items)
    full[["coupon_discount", "shipping_fee"]] = orders[["coupon_discount", "shipping_fee"]].reindex(full.index)
    returns = build_returns(full, items, hidden)
    orders["customer_id"] = customers.customer_id.to_numpy()[orders.owner]
    tickets = build_tickets(orders, returns)

    order_columns = ["order_id", "customer_id", "order_ts", "sales_channel", "payment_method", "coupon_code",
                     "coupon_discount", "shipping_fee", "order_status"]
    owners_truth = orders[["order_id", "customer_id"]].copy()
    raw_orders = orders[order_columns + ["business"]].copy()
    raw_items = items[["order_id", "product_id", "quantity", "mrp", "selling_price"]].copy()
    customers, raw_orders, raw_items, returns, issues = add_mistakes(customers, raw_orders, raw_items, returns)
    raw_orders["coupon_code"] = raw_orders.coupon_code.replace("", np.nan)

    customers.to_csv(OUT / "customers.csv", index=False)
    products.to_csv(OUT / "products.csv", index=False)
    raw_orders[order_columns].to_csv(OUT / "orders.csv", index=False)
    raw_items.to_csv(OUT / "order_items.csv", index=False)
    returns.to_csv(OUT / "returns.csv", index=False)
    tickets.to_csv(OUT / "support_tickets.csv", index=False)
    calendar.drop(columns="_strength").to_csv(OUT / "calendar_events.csv", index=False)

    # answers: never use these as features
    hidden.to_csv(TRUTH / "hidden_customer_habits.csv", index=False)
    owners_truth.to_csv(TRUTH / "true_order_owner.csv", index=False)
    issues.to_csv(TRUTH / "added_mistakes.csv", index=False)
    for name, table in [("customers", customers), ("orders", raw_orders), ("order_items", raw_items),
                        ("returns", returns), ("tickets", tickets), ("products", products)]:
        print(f"{name:12s}{len(table):>10,} rows")


if __name__ == "__main__":
    main()
