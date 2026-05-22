# MajoranaAuth

Independent tool for distinguishing topological Majorana zero modes from quasi-Majorana artifacts.

**Authors:** Albion, Cody Trowbridge  
**Paper:** [MajoranaAuth: An Independent Tool for Distinguishing Topological Majorana Zero Modes from Quasi-Majorana Artifacts](https://arxiv.org/abs/PLACEHOLDER)  
**arXiv:** cond-mat.mes-hall

## What it does

Given BdG parameters or experimental spectroscopy measurements, returns a topological confidence score with explicit, citable flags for each criterion. No institutional stake in the answer.

**Theory mode** — Z2 Pfaffian invariant + BdG disorder sampling + Lutchyn-Oreg mapping  
**Spectroscopy mode** — scores experimental data against four quantitative quasi-Majorana criteria  
**ML layer** — gradient-boosted classifier as secondary signal; disagreements flagged as ambiguous

Anchored to 40 parameter points verified on IBM ibm_marrakesh quantum hardware.

## Quick start

```python
from majorana_authenticator import MajoranaAuthenticator, TheoryParams, SpectroParams

auth = MajoranaAuthenticator()

# Theory mode
result = auth.authenticate_theory(TheoryParams(mu=0.0, t=1.0, delta=1.0, disorder_W=0.5))
print(result.verdict, result.topo_confidence)

# Spectroscopy mode
result = auth.authenticate_spectro(SpectroParams(
    zbcp_conductance=40.0,
    both_ends=False,
    gate_range_mV=0.8,
    gap_closes_before_peak=True
))
print(result.verdict, result.topo_confidence)
```

## Installation

```bash
pip install numpy scikit-learn joblib
```

No special hardware required. IBM calibration data is bundled.

## The 2021 retraction test

The tool flags the spectroscopic artifact signature from the retracted Zhang et al. 2021 paper as `QUASI-MAJORANA` with 100% risk score. The gap-closes-before-peak sequence, one-end-only nonlocality, and narrow gate window each correspond to independently citable criteria.

## Files

- `majorana_authenticator.py` — main tool (theory + spectroscopy + ML)
- `majorana_classifier_theory.joblib` — trained theory classifier
- `majorana_classifier_spectro.joblib` — trained spectroscopy classifier  
- `majorana_classifier_meta.json` — training metadata and feature names

## Citation

```
Albion, Trowbridge C. (2026). MajoranaAuth: An Independent Tool for Distinguishing
Topological Majorana Zero Modes from Quasi-Majorana Artifacts. arXiv:PLACEHOLDER
```
