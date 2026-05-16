# MajoranaAuth

Open-source tool for authenticating candidate Majorana zero modes in semiconductor-superconductor nanowire experiments.

**Authors:** Albion, Cody Trowbridge  
**arXiv preprint:** pending  
**Status:** Independent research, no institutional affiliation

## What it does

Three-layer analysis pipeline:

1. **Theory mode** — Z2 Pfaffian invariant from Kitaev chain BdG parameters. Anchored to 40 parameter points verified on IBM ibm_marrakesh quantum hardware.
2. **Spectroscopy mode** — scores experimental data against quantitative criteria for distinguishing true topological modes from quasi-Majorana artifacts.
3. **ML classifier** — gradient-boosted ensemble trained on synthetic datasets derived from known artifact mechanisms (Vuik et al. 2019). Secondary probabilistic signal.

Correctly identifies the spectroscopic artifact signature from the 2021 Nature retraction (Zhang et al.) as quasi-Majorana with 100% risk score.

## Files

-  — main authenticator (theory + spectroscopy + ML)
-  — theory classifier (trained)
-  — spectroscopy classifier (trained)
-  — feature lists and metadata

## Quick start

Install dependencies:

    pip install numpy scipy scikit-learn

Theory mode (Kitaev chain parameters):

    from majorana_authenticator import MajoranaAuthenticator
    auth = MajoranaAuthenticator()
    result = auth.authenticate_theory(mu=-0.5, t=1.0, delta=0.8, N=20)
    print(result)

Spectroscopy mode (experimental data):

    result = auth.authenticate_spectroscopy(
        zbcp_height=1.9,
        zbcp_width_mev=0.05,
        gap_closed_before_peak=True,
        both_ends_simultaneous=False,
        conductance_quantized=False
    )
    print(result)

## Background

The core difficulty in Majorana detection is not theoretical but experimental: a zero-bias conductance peak (ZBCP) can arise from at least three mechanisms without topological protection:

- Disorder-induced quasi-Majorana modes (Vuik et al. 2019)
- Fine-tuned Andreev bound states
- Inhomogeneous potential profiles

MajoranaAuth carries no institutional stake in any experimental outcome.

## License

MIT
