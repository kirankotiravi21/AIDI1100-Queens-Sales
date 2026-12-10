# Project status

- Current stage: A4 implementation and evaluation.
- Goal: score a Queens one- to three-family home for an above-median sale given its address and proposed date.
- Inputs: NYC DOF Queens 2024–2025 sales and NYC DCP PLUTO 24v2.
- Design and evidence: A3.md. Student to confirm model and feature choices before A4.
- Next stage: verify address lookup and prediction parity in A5.
- A3 evidence: 324,694 Queens PLUTO lots with unique BBL keys. The verified example address uniquely resolves to block 949, lot 34, ZIP 11370.
- Labels: 7,908 eligible 2025 transactions, 14 below the comparison-count threshold, 7,894 labeled, and 4,230 positives. Two retained transactions have exactly 20 comparisons.
- Walk test: the fresh agent reached the A3 stage and surfaced missing source links and recording details. Both are now in the A3 stage.
- Student direction: keep the implementation practical. The A3 draft now compares logistic regression and a shallow tree using five PLUTO-based features and a small grid. A5 uses a local address lookup.

## A4 evidence

- Verified 7,651 eligible history transactions and every published 2025 reference count.
- The depth-4 tree won development CV at 0.213989 Brier. Final July–December Brier was 0.211648.
- The saved example reproduces the training features and the reloaded model's prediction. The raw input columns and date are sufficient to build all five features.
