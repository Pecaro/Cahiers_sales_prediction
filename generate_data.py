"""Generate a fully simulated set of cash register transactions.

Products, prices and volumes are invented. Daily demand per product combines
popularity, an upward trend, weekly and yearly seasonality, and random noise.
"""
import numpy as np
import pandas as pd

SEED = 42
START, END = '2022-01-01', '2024-12-31'
LINES_PER_DAY = 120
TREND = 0.25                                                  # growth over the whole period
WEEKDAY = np.array([1.05, 1.10, 1.10, 1.05, 1.20, 0.80, 0.55])  # Monday to Sunday
N_PRODUCTS = {'Beverage': 18, 'Food': 22, 'Retail': 10}
PRICE_RANGE = {'Beverage': (1.5, 5.0), 'Food': (2.0, 9.0), 'Retail': (3.0, 25.0)}

rng = np.random.RandomState(SEED)

# product catalog
rows = []
for category, n in N_PRODUCTS.items():
    for k in range(1, n + 1):
        rows.append((category, '%s %02d' % (category, k), round(rng.uniform(*PRICE_RANGE[category]), 1)))
products = pd.DataFrame(rows, columns=['PRODUCT_CATEGORY', 'PRODUCT_NAME', 'PRICE'])
products['PRODUCT_ID'] = np.arange(101, 101 + len(products))
popularity = rng.lognormal(0, 1.1, len(products))
popularity /= popularity.sum()
season_size = rng.uniform(0.05, 0.35, len(products))          # strength of yearly seasonality
season_peak = rng.uniform(0, 365, len(products))              # day of the yearly peak

# transactions
dates = pd.date_range(START, END)
parts, ticket_start = [], 1
for i, date in enumerate(dates):
    yearly = 1 + season_size * np.cos(2 * np.pi * (date.dayofyear - season_peak) / 365.25)
    demand = LINES_PER_DAY * popularity * yearly * WEEKDAY[date.dayofweek] * (1 + TREND * i / len(dates))
    lines = rng.poisson(demand * rng.gamma(20, 1 / 20., len(products)))
    idx = rng.permutation(np.repeat(np.arange(len(products)), lines))
    n_tickets = max(1, int(len(idx) / 1.6))
    seconds = np.sort(rng.randint(7 * 3600, 19 * 3600, n_tickets))
    ticket = rng.randint(0, n_tickets, len(idx))
    qty = 1 + rng.binomial(2, 0.12, len(idx))
    times = pd.to_datetime(seconds[ticket], unit='s').strftime('%H:%M:%S')
    parts.append(pd.DataFrame({
        'TICKET_NBR': ['T%07d' % t for t in ticket_start + ticket],
        'SALE_DATE': date.strftime('%Y-%m-%d'), 'SALE_TIME': times,
        'TRANSACTION_TYPE': 'SALE',
        'PRODUCT_CATEGORY': products.PRODUCT_CATEGORY.values[idx],
        'PRODUCT_ID': products.PRODUCT_ID.values[idx],
        'PRODUCT_NAME': products.PRODUCT_NAME.values[idx],
        'SALE_QTY': qty, 'SALE_AMT': np.round(qty * products.PRICE.values[idx], 2)}))
    ticket_start += n_tickets

data = pd.concat(parts).sort_values(['SALE_DATE', 'SALE_TIME', 'TICKET_NBR'])
data.to_csv('data/transactions.csv', sep='|', index=False)
print(len(data), 'ticket lines,', data.TICKET_NBR.nunique(), 'tickets,', len(products), 'products')
