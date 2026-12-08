# Macro data sources

| File | Series | Source |
|---|---|---|
| `history_quarterly.csv` | `unemployment_rate`: civilian unemployment rate, quarterly average (%) | FRED series UNRATE (BLS) for 1991-2008; Federal Reserve 2026 Stress Test Scenarios, Table 2.A, for 2009-2025 |
| `history_quarterly.csv` | `consumer_chargeoff_rate`: charge-off rate on consumer loans, all commercial banks, annualised, seasonally adjusted (%) | FRED series CORCACBS (Federal Reserve Board) |
| `fed_2026_scenarios.csv` | Unemployment-rate paths, supervisory baseline (Table 3.A) and severely adverse (Table 4.A), 2026Q1-2029Q1 | Federal Reserve Board, *2026 Stress Test Scenarios* (Feb 2026): https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm |

Values were transcribed quarterly from the sources above. Re-download from FRED to refresh:
https://fred.stlouisfed.org/series/CORCACBS and https://fred.stlouisfed.org/series/UNRATE
