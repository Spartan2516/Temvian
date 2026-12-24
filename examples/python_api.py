"""Audit in-memory tables and print the evidence. Run with: python examples/python_api.py"""

from datetime import datetime

import pyarrow as pa

import temvian

orders = pa.table(
    {
        "order_id": [1, 2],
        "customer_id": ["ana", "ben"],
        "scored_at": [datetime(2024, 3, 10, 12), datetime(2024, 3, 10, 12)],
    }
)
payments = pa.table(
    {
        "customer_id": ["ana", "ana", "ben"],
        "amount": [40.0, 25.0, 90.0],
        "paid_at": [datetime(2024, 3, 9), datetime(2024, 3, 10, 9), datetime(2024, 3, 12)],
        # Ana's second payment was made before scoring but loaded a day later.
        "loaded_at": [datetime(2024, 3, 9, 1), datetime(2024, 3, 11), datetime(2024, 3, 12, 1)],
    }
)
config = temvian.parse_config(
    {
        "predictions": {"id": "order_id", "time": "scored_at"},
        "sources": {
            "payments": {
                "entity": ["customer_id"],
                "event_time": "paid_at",
                "available_time": "loaded_at",
            }
        },
        "features": [
            {
                "name": "paid_30d",
                "source": "payments",
                "agg": "sum",
                "column": "amount",
                "window": "30d",
                "default": 0,
            }
        ],
    }
)

result = temvian.audit(config, {"predictions": orders, "payments": payments})
for finding in result.findings.to_pylist():
    print(
        f"order {finding['prediction_id']}: used {finding['used_value']}, "
        f"should be {finding['corrected_value']} ({finding['violations']})"
    )
for item in result.evidence.to_pylist():
    print(f"  payments row {item['source_row']} was loaded at {item['available_time']}")
