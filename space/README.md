---
title: SHADOW
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# SHADOW: laundering detection that says when not to trust it

Interactive results and a case planner. Everything shown is precomputed; the planner runs live on CPU.

**Data.** The transaction sample comes from IBM's *Transactions for Anti Money Laundering* (synthetic, HI-Small) and is
shared under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Scores, probabilities and explanations were added.
Results on the Elliptic Bitcoin dataset appear only as aggregate metrics, because its licence (CC BY-NC-ND 4.0) does not
allow sharing adapted data.
