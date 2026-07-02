# data_centric_audit

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Companion code for the paper:**

> **Silent Label Leakage and Detection-Maturation Bias in Large-Scale Android Malware Benchmarks: A Data-Centric Audit of LAMDA**  
> Agung Trisetyarso  
> *IEEE Transactions on Big Data*

This repository releases the Python implementation of the systematic, big-data-scale audit methodology developed for the LAMDA Android malware benchmark (the largest publicly released longitudinal Android malware corpus to date).

The code reproduces all key figures and theoretical results from the paper and provides reusable components for auditing label leakage, support gaps, family diversity trends, and detection-maturation bias in other AV-consensus-labeled security datasets.

## Key Features

- **Automated single-feature leakage screening** across every column of every split
- **Support gap analysis** and formal proof of threshold non-identifiability (Lemma 2 + Theorem 1)
- **Malware-only family diversity metrics** (Herfindahl-Hirschman Index, Shannon entropy) with Mann-Kendall trend testing and robustness checks
- **Generative model of detection-maturation bias** (Theorem 2) explaining level shifts in recent cohorts
- Self-contained simulations that reproduce Figures 2–5 without requiring the full multi-GB LAMDA dataset

## Repository Structure
