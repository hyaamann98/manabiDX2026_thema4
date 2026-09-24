#!/usr/bin/env python3
"""Minimal PoC test: first 5 inquiries."""

import csv
import sys
from pathlib import Path

# Load test data
with open("data/poc_test_inquiries.csv", encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))[:5]

print(f"Testing with {len(rows)} inquiries\n")

# Try importing the app
try:
    from src.inquiry_bot.graph import build_app
    from src.inquiry_bot.config import Settings
    print("✓ Imported inquiry app\n")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

try:
    settings = Settings.from_env()
    app = build_app(settings)
    print("✓ Built app (graph: no sufficiency loop)\n")
except Exception as e:
    print(f"❌ Build error: {e}")
    sys.exit(1)

# Test inquiries
print("Running test...")
for i, row in enumerate(rows, 1):
    message_id = row['message_id']
    inquirer = row['sender_name']
    subject = row['subject']
    body = row['body']
    expected = row['正解ラベル']

    inquiry_text = f"{subject}\n{body}".strip()

    print(f"\n{i}. {message_id} | Expected: {expected}")

    try:
        output = app.run(
            text=inquiry_text,
            inquirer=inquirer,
            inquiry_id=message_id,
        )

        category = output.get('category', 'unknown')
        status = output.get('status', 'in_progress')
        print(f"   → Category: {category}, Status: {status}")

    except Exception as e:
        print(f"   → Error: {e}")

print("\n✓ Test complete")
