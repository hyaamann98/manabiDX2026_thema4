#!/usr/bin/env python3
"""PoC debug: Test with just first few inquiries."""

import csv
import sys
from pathlib import Path

# Test data loading
csv_path = "data/poc_test_inquiries.csv"
csv_file = Path(csv_path)

if not csv_file.exists():
    print(f"❌ Test data not found: {csv_path}")
    sys.exit(1)

print(f"📊 Loading test data from {csv_file}")

with open(csv_file, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"✓ Loaded {len(rows)} test cases")
print(f"\nFirst 3 inquiries:")
print("=" * 80)

for i, row in enumerate(rows[:3], 1):
    print(f"\n{i}. {row['message_id']}")
    print(f"   From: {row['sender_name']} ({row['sender_dept']})")
    print(f"   Subject: {row['subject']}")
    print(f"   Expected: {row['正解ラベル']}")
    body_preview = row['body'][:100] if row['body'] else "(no body)"
    print(f"   Body: {body_preview}...")

print("\n" + "=" * 80)
print("\n✓ Data structure validated. Ready for full PoC run.")
