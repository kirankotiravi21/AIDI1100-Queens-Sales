# Glossary

- Lot key: borough, block and lot (BBL). Queens borough code is 4.
- Eligible sale: category 01–03, price at least $10,000, and a PLUTO lot match with a valid ZIP.
- Comparison window: eligible sales in the same PLUTO ZIP dated from the target date minus 12 calendar months, inclusive, up to the target date, exclusive. All sales on the target date are excluded.
- Above-median label: 1 for a price strictly greater than the comparison median, 0 otherwise. Skip if there are fewer than 20 comparisons.
- Repeat sale: a separate transaction on an existing lot. Keep distinct transactions and remove only confirmed duplicate source rows.
- Prediction feature: a value available before the sale from the proposed date or the resolved PLUTO lot.
