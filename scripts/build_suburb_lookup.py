"""
Build models/suburbs.json: each suburb's region and distance to the CBD.

The app asks the user for a suburb, then fills in Regionname and Distance
from this lookup, because nobody knows their exact distance to the CBD.

Run from the repo folder:  python scripts/build_suburb_lookup.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "raw" / "melb_data.csv")

lookup = (
    df.groupby("Suburb")
    .agg(
        region=("Regionname", lambda s: s.mode().iloc[0]),
        distance=("Distance", "median"),
        sales=("Price", "size"),
    )
    .reset_index()
)

out = ROOT / "models" / "suburbs.json"
out.parent.mkdir(exist_ok=True)
data = {
    row.Suburb: {"region": row.region, "distance": round(float(row.distance), 1), "sales": int(row.sales)}
    for row in lookup.itertuples()
}
out.write_text(json.dumps(data, indent=1))
print(f"Saved {len(data)} suburbs to {out.relative_to(ROOT)}")
