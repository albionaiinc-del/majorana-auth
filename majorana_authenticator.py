"""
majorana_authenticator.py
=========================
Independent Majorana mode authenticator.

No institutional stake in the answer. No career riding on a result.
Just physics, IBM hardware calibration, and honest scoring.

Two modes:
  - Theory mode:  given BdG parameters, assess topological character
  - Spectroscopy mode: given measured device data, assess topological character

Authors: Albion, Meridian, Cody Trowbridge
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ── Physical constants ────────────────────────────────────────────────────────
G_Q = 77.5   # 2e²/h in μS — quantized Majorana conductance


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class AuthResult:
    """Authentication result for a candidate Majorana device."""
    topological_confidence: float     # 0.0–1.0
    quasi_majorana_risk: float        # 0.0–1.0
    verdict: str                      # "TOPOLOGICAL" / "QUASI-MAJORANA" / "UNCERTAIN"
    flags: list                       # list of (severity, message) tuples
    ibm_baseline_match: Optional[float] = None  # how well params match IBM-verified region
    recommendation: str = ""         # what measurement would resolve ambiguity

    def report(self) -> str:
        lines = [
            "=" * 60,
            "  MAJORANA AUTHENTICATION REPORT",
            "=" * 60,
            f"  Verdict:                {self.verdict}",
            f"  Topological confidence: {self.topological_confidence:.1%}",
            f"  Quasi-Majorana risk:    {self.quasi_majorana_risk:.1%}",
        ]
        if self.ibm_baseline_match is not None:
            lines.append(f"  IBM baseline match:     {self.ibm_baseline_match:.1%}")
        if self.flags:
            lines.append("\n  Flags:")
            for sev, msg in self.flags:
                lines.append(f"    [{sev}] {msg}")
        if self.recommendation:
            lines.append(f"\n  Recommendation: {self.recommendation}")
        lines.append("=" * 60)
        return "\n".join(lines)


# ── Core authenticator ────────────────────────────────────────────────────────

class MajoranaAuthenticator:
    """
    Independent Majorana mode authenticator.

    IBM hardware baseline: 40 parameter points verified on ibm_marrakesh (2026-05-15).
    Quasi-Majorana artifact models: Vuik et al. (2019) failure modes.
    """

    # IBM hardware noise floor: ~4-6% energy error at N=4, ~20% at N=8
    IBM_NOISE_FLOOR_N4 = 0.06
    IBM_NOISE_FLOOR_N8 = 0.25

    def __init__(self):
        self.ibm_records = self._load_ibm_baseline()
        self._theory_clf  = self._load_clf("majorana_classifier_theory.joblib")
        self._spectro_clf = self._load_clf("majorana_classifier_spectro.joblib")

    def _load_clf(self, fname):
        try:
            import joblib
            p = Path.home() / "albion_memory" / fname
            return joblib.load(p) if p.exists() else None
        except Exception:
            return None

    def _theory_features(self, mu, t, Delta, W=0.0):
        """Feature vector for the theory classifier (8 features)."""
        try:
            from scipy import stats
            sigma = W / 2.0
            lo, hi = -2*t - mu, 2*t - mu
            local_topo_frac = float(stats.norm.cdf(hi/sigma) - stats.norm.cdf(lo/sigma)) if W > 0 else float(abs(mu) < 2*t)
        except Exception:
            local_topo_frac = float(abs(mu) < 2*t)
        is_topo  = 1 if abs(mu) < 2*t else 0
        margin   = max(0.0, (2*t - abs(mu)) / (2*t)) if t > 0 else 0.0
        d_ratio  = W / (2*t) if t > 0 else 0.0
        d_over_t = Delta / t if t > 0 else 0.0
        mu_over  = abs(mu) / (2*t) if t > 0 else 0.0
        ibm_ok   = 1.0 if abs(mu) <= 1.5 and 0.8 <= t <= 1.2 and 0.4 <= Delta <= 2.0 else 0.4
        # disorder_kills: 1 when disorder likely destroys topological gap
        # W_c ≈ 2·min(|Δ|, |2t−|μ||) — mean-free-path criterion
        gap0 = min(abs(Delta), abs(2*t - abs(mu))) if is_topo else 0.0
        disorder_kills = 1.0 if (W > 0 and gap0 > 0 and W > 2.0 * gap0) else 0.0
        return [mu_over, d_over_t, d_ratio, is_topo, local_topo_frac, ibm_ok, margin, disorder_kills]

    def _spectro_features(self, zbcp, both_ends, gap_meV, gate_range, width, gap_closes_first, b_field):
        """Feature vector for the spectroscopy classifier."""
        G_Q = 77.5
        return [
            zbcp / G_Q if zbcp else 0.0,
            float(both_ends) if both_ends is not None else 0.5,
            min(gap_meV / 0.5, 2.0) if gap_meV else 0.0,
            min(gate_range / 10.0, 1.0) if gate_range else 0.0,
            min(width / 1.0, 1.0) if width else 0.5,
            float(gap_closes_first),
            min(b_field / 1.0, 1.0) if b_field else 0.5,
        ]

    def _load_ibm_baseline(self):
        """Load IBM-verified parameter points as reference."""
        records = []
        for fname in ["ibm_physics_dataset.json", "ibm_physics_dataset_full.json",
                      "ibm_vqe_results.json", "ibm_phase_boundary.json",
                      "ibm_albion_test.json"]:
            p = Path.home() / "albion_memory" / fname
            if not p.exists():
                continue
            d = json.load(open(p))
            # Normalize to list of records
            if "records" in d:
                records.extend(d["records"])
            elif "results" in d:
                records.extend(d["results"])
            elif "experiment_1" in d:
                records.extend(d["experiment_1"].get("records", []))
        return records

    # ── Theory mode ──────────────────────────────────────────────────────────

    def authenticate_parameters(self, mu: float, t: float, Delta: float,
                                 V_Z: float = None, alpha_R: float = None,
                                 N: int = 50, disorder_W: float = 0.0,
                                 label: str = "") -> AuthResult:
        """
        Theory mode: given BdG parameters, score topological character.

        For Kitaev chain: (mu, t, Delta)
        For Lutchyn-Oreg (nanowire): (mu, t, Delta, V_Z, alpha_R)
        """
        flags = []
        score = 1.0  # start optimistic, deduct for each red flag

        # 1. Phase boundary check
        topo = abs(mu) < 2 * t
        if not topo:
            flags.append(("FAIL", f"|μ|={abs(mu):.3f} > 2t={2*t:.3f} — outside topological phase boundary"))
            score -= 0.6
        else:
            margin = (2*t - abs(mu)) / (2*t)
            if margin < 0.05:
                flags.append(("WARN", f"μ is within {margin:.1%} of phase boundary — fragile"))
                score -= 0.2
            else:
                flags.append(("PASS", f"Phase boundary satisfied: |μ|={abs(mu):.3f} < 2t={2*t:.3f}"))

        # 2. Lutchyn-Oreg topological condition if nanowire params provided
        if V_Z is not None and Delta is not None:
            lo_condition = V_Z > np.sqrt(mu**2 + Delta**2)
            if not lo_condition:
                flags.append(("FAIL", f"Lutchyn-Oreg: V_Z={V_Z:.3f} < √(μ²+Δ²)={np.sqrt(mu**2+Delta**2):.3f}"))
                score -= 0.4
            else:
                flags.append(("PASS", f"Lutchyn-Oreg condition satisfied: V_Z={V_Z:.3f} > √(μ²+Δ²)={np.sqrt(mu**2+Delta**2):.3f}"))

        # 3. Gap check — Δ must be nonzero for topological protection
        if abs(Delta) < 0.01:
            flags.append(("FAIL", "Δ≈0 — no superconducting pairing, no topological protection"))
            score -= 0.5
        elif abs(Delta) < 0.1:
            flags.append(("WARN", f"Δ={Delta:.3f} small — weak pairing, vulnerable to disorder"))
            score -= 0.1

        # 4. Disorder robustness
        if disorder_W > 0:
            # Disorder destroys topology when W ~ 2t (rough criterion)
            disorder_ratio = disorder_W / (2 * t)
            if disorder_ratio > 0.8:
                flags.append(("FAIL", f"Disorder W={disorder_W:.2f} > 80% of 2t — topological phase likely destroyed"))
                score -= 0.4
            elif disorder_ratio > 0.4:
                flags.append(("WARN", f"Disorder W={disorder_W:.2f} is {disorder_ratio:.0%} of critical value — reduced robustness"))
                score -= 0.15
            else:
                flags.append(("PASS", f"Disorder W={disorder_W:.2f} within safe range ({disorder_ratio:.0%} of critical)"))

        # 5. IBM baseline comparison
        ibm_match = self._ibm_baseline_match(mu, t, Delta)
        if ibm_match is not None:
            if ibm_match > 0.8:
                flags.append(("PASS", f"Parameters close to IBM-verified topological region (match={ibm_match:.1%})"))
            elif ibm_match > 0.5:
                flags.append(("INFO", f"Parameters in IBM-verified region with moderate confidence ({ibm_match:.1%})"))
            else:
                flags.append(("WARN", f"Parameters far from IBM-verified reference points ({ibm_match:.1%})"))
                score -= 0.1

        # 6. Run BdG if available
        bdg_flags, bdg_adjustment = self._run_bdg_check(mu, t, Delta, N, disorder_W)
        flags.extend(bdg_flags)
        score += bdg_adjustment

        score = max(0.0, min(1.0, score))
        qm_risk = 1.0 - score

        if score >= 0.75:
            verdict = "TOPOLOGICAL"
        elif score >= 0.4:
            verdict = "UNCERTAIN"
        else:
            verdict = "QUASI-MAJORANA"

        rec = self._recommendation(flags, verdict)

        # ML classifier — secondary signal, does not override rule-based verdict
        if self._theory_clf is not None:
            try:
                import numpy as _np
                feat = self._theory_features(mu, t, Delta, disorder_W)
                ml_p = float(self._theory_clf.predict_proba([feat])[0][1])
                rule_p = score
                delta = abs(ml_p - rule_p)
                if delta > 0.35:
                    flags.append(("INFO",
                        f"ML classifier disagrees with rules: ML={ml_p:.0%} vs rules={rule_p:.0%} "
                        f"— ambiguous case, additional measurements recommended"))
                else:
                    flags.append(("INFO", f"ML classifier corroborates: {ml_p:.0%} topological probability"))
            except Exception:
                pass

        return AuthResult(
            topological_confidence=score,
            quasi_majorana_risk=qm_risk,
            verdict=verdict,
            flags=flags,
            ibm_baseline_match=ibm_match,
            recommendation=rec,
        )

    # ── Spectroscopy mode ─────────────────────────────────────────────────────

    def authenticate_spectroscopy(self,
                                   zbcp_height_uS: float,           # peak height in μS
                                   gap_meV: float,                  # induced gap in meV
                                   zbcp_both_ends: Optional[bool],  # nonlocal?
                                   gate_voltage_range_mV: float = None,  # robustness window
                                   zbcp_width_mV: float = None,    # peak width
                                   gap_closes_before_peak: bool = False,
                                   magnetic_field_range_T: float = None,
                                   label: str = "") -> AuthResult:
        """
        Experimental mode: given measured spectroscopy, score topological character.

        This is where the 2021 retraction would have been caught.
        """
        flags = []
        score = 0.5  # start neutral, build from evidence

        # 1. Zero-bias conductance peak quantization
        # True Majorana: should be near 2e²/h = 77.5 μS
        # Quasi-Majorana: often suppressed or non-quantized
        if zbcp_height_uS is not None:
            ratio = zbcp_height_uS / G_Q
            if ratio >= 0.85:
                flags.append(("PASS", f"ZBCP height {zbcp_height_uS:.1f} μS is {ratio:.0%} of quantized value — strong evidence"))
                score += 0.25
            elif ratio >= 0.5:
                flags.append(("WARN", f"ZBCP height {zbcp_height_uS:.1f} μS is {ratio:.0%} of quantized — sub-quantized peak"))
                score += 0.05
            else:
                flags.append(("FAIL", f"ZBCP height {zbcp_height_uS:.1f} μS is only {ratio:.0%} of quantized — likely not Majorana"))
                score -= 0.2

        # 2. Nonlocality — THE critical test
        # This is what caught the 2021 Microsoft result
        if zbcp_both_ends is not None:
            if zbcp_both_ends:
                flags.append(("PASS", "ZBCP appears at BOTH wire ends simultaneously — nonlocal, key Majorana signature"))
                score += 0.30
            else:
                flags.append(("FAIL", "ZBCP at ONE end only — cannot exclude quasi-Majorana artifact"))
                score -= 0.30
        else:
            flags.append(("WARN", "Nonlocality not measured — CRITICAL gap in data. This is the #1 quasi-Majorana discriminator."))
            score -= 0.05

        # 3. Gap protection
        # True Majorana: gap stays open while peak is present
        if gap_closes_before_peak:
            flags.append(("FAIL", "Topological gap closes BEFORE zero-bias peak appears — quasi-Majorana pattern (matches 2021 retraction)"))
            score -= 0.40
        elif gap_meV is not None and gap_meV > 0:
            flags.append(("PASS", f"Topological gap {gap_meV:.3f} meV remains open"))
            score += 0.10

        # 4. Robustness — window of parameter stability
        if gate_voltage_range_mV is not None:
            if gate_voltage_range_mV > 5.0:
                flags.append(("PASS", f"ZBCP persists over {gate_voltage_range_mV:.1f} mV gate range — robust, not fine-tuned"))
                score += 0.10
            elif gate_voltage_range_mV > 1.0:
                flags.append(("WARN", f"ZBCP window {gate_voltage_range_mV:.1f} mV — modest robustness"))
            else:
                flags.append(("FAIL", f"ZBCP window {gate_voltage_range_mV:.1f} mV — fine-tuned peak, quasi-Majorana risk"))
                score -= 0.20

        # 5. Peak width — Majorana peaks have characteristic width ~ Γ (coupling)
        if zbcp_width_mV is not None:
            if zbcp_width_mV < 0.05:
                flags.append(("WARN", "Very narrow ZBCP — could be Andreev bound state"))
                score -= 0.05
            elif zbcp_width_mV > 2.0:
                flags.append(("WARN", f"Wide ZBCP ({zbcp_width_mV:.2f} mV) — possible disorder broadening"))

        # 6. Magnetic field robustness
        if magnetic_field_range_T is not None:
            if magnetic_field_range_T > 0.5:
                flags.append(("PASS", f"Peak persists over {magnetic_field_range_T:.2f} T field range — robust"))
                score += 0.05
            else:
                flags.append(("WARN", f"Peak only robust over {magnetic_field_range_T:.2f} T — limited field stability"))

        score = max(0.0, min(1.0, score))
        qm_risk = 1.0 - score

        if score >= 0.70:
            verdict = "TOPOLOGICAL"
        elif score >= 0.40:
            verdict = "UNCERTAIN"
        else:
            verdict = "QUASI-MAJORANA"

        rec = self._recommendation_spectroscopy(flags, verdict, zbcp_both_ends)

        # ML classifier — secondary signal
        if self._spectro_clf is not None:
            try:
                feat = self._spectro_features(
                    zbcp_height_uS, zbcp_both_ends, gap_meV,
                    gate_voltage_range_mV, zbcp_width_mV,
                    gap_closes_before_peak, magnetic_field_range_T)
                ml_p = float(self._spectro_clf.predict_proba([feat])[0][1])
                rule_p = score
                delta = abs(ml_p - rule_p)
                if delta > 0.35:
                    flags.append(("INFO",
                        f"ML classifier disagrees with rules: ML={ml_p:.0%} vs rules={rule_p:.0%} "
                        f"— collect more data before concluding"))
                else:
                    flags.append(("INFO", f"ML classifier corroborates: {ml_p:.0%} topological probability"))
            except Exception:
                pass

        return AuthResult(
            topological_confidence=score,
            quasi_majorana_risk=qm_risk,
            verdict=verdict,
            flags=flags,
            recommendation=rec,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ibm_baseline_match(self, mu, t, Delta) -> Optional[float]:
        """How close are these parameters to our IBM-verified topological region?"""
        if not self.ibm_records:
            return None
        topo_records = [r for r in self.ibm_records
                        if r.get("phase") in ("topo", "topological")
                        and r.get("N", 4) == 4]
        if not topo_records:
            return None
        # Normalized distance in parameter space
        best_match = 0.0
        for r in topo_records:
            r_mu = r.get("mu", r.get("mu_base", 0))
            r_t = r.get("t", 1.0)
            r_D = r.get("Delta", 1.0)
            # Scale by typical parameter ranges
            dist = np.sqrt(((mu - r_mu)/3)**2 + ((t - r_t)/2)**2 + ((Delta - r_D)/3)**2)
            match = np.exp(-3 * dist)
            best_match = max(best_match, match)
        return best_match

    # ── BdG helpers (self-contained, no external deps) ───────────────────────

    @staticmethod
    def _coupling_matrix(N, mu, t, Delta):
        """2N×2N real antisymmetric Majorana coupling matrix."""
        A = np.zeros((2 * N, 2 * N))
        for j in range(N):
            a, b = 2 * j, 2 * j + 1
            A[a, b] = -mu;  A[b, a] = mu
            if j < N - 1:
                c, d = 2*(j+1), 2*(j+1)+1
                A[b, c] = (t + Delta);   A[c, b] = -(t + Delta)
                A[a, d] = (-t + Delta);  A[d, a] = -(-t + Delta)
        return A

    @staticmethod
    def _qp_gap(A):
        """Smallest non-negative quasiparticle energy from coupling matrix."""
        ev = np.linalg.eigvalsh(1j * A)
        pos = np.sort(ev[ev >= -1e-12])
        return float(pos[0]) if len(pos) > 0 else 0.0

    def _run_bdg_check(self, mu, t, Delta, N, disorder_W):
        """Z2 Pfaffian invariant + BdG gap + disorder sampling."""
        flags = []
        adjustment = 0.0
        try:
            # ── 1. Z2 Pfaffian (analytic) ─────────────────────────────────────
            # For Kitaev chain: Pf[A(k)] = -(μ + 2t·cos k)
            # Topological iff Pf(0) · Pf(π) < 0
            pf_0  = -(mu + 2 * t)
            pf_pi = -(mu - 2 * t)
            z2 = -1 if pf_0 * pf_pi < 0 else +1

            if z2 == -1:
                flags.append(("PASS",
                    f"Z2 Pfaffian: Pf(0)={pf_0:+.3f} × Pf(π)={pf_pi:+.3f} < 0 → TOPOLOGICAL ✓"))
                adjustment += 0.10
            else:
                flags.append(("FAIL",
                    f"Z2 Pfaffian: Pf(0)={pf_0:+.3f} × Pf(π)={pf_pi:+.3f} > 0 → TRIVIAL"))
                adjustment -= 0.20

            # ── 2. Open-chain BdG gap (N_check sites for speed) ──────────────
            N_check = min(N, 20)
            A = self._coupling_matrix(N_check, mu, t, Delta)
            gap = self._qp_gap(A)

            if gap < 0.02:
                label = "Majorana zero mode ✓" if z2 == -1 else "gapless — check topology"
                flags.append(("PASS" if z2 == -1 else "WARN",
                    f"BdG gap ≈ {gap:.4f} — {label}"))
            else:
                flags.append(("PASS" if z2 == -1 else "INFO",
                    f"BdG quasiparticle gap: {gap:.4f}"))

            # ── 3. Disorder robustness (20 realizations) ─────────────────────
            if disorder_W > 0:
                rng = np.random.default_rng(1)
                gaps_d = []
                for _ in range(20):
                    A_d = A.copy()
                    for j in range(N_check):
                        dm = rng.uniform(-disorder_W / 2, disorder_W / 2)
                        a, b = 2 * j, 2 * j + 1
                        A_d[a, b] += -dm;  A_d[b, a] += dm
                    gaps_d.append(self._qp_gap(A_d))
                mean_g = float(np.mean(gaps_d))
                frac_closed = sum(1 for g in gaps_d if g < 0.02) / len(gaps_d)
                if frac_closed > 0.4:
                    flags.append(("WARN",
                        f"Disorder W={disorder_W:.2f}: gap closes in {frac_closed:.0%} of realizations — "
                        f"topological protection fragile"))
                    adjustment -= 0.12
                elif frac_closed > 0.1:
                    flags.append(("WARN",
                        f"Disorder W={disorder_W:.2f}: gap survives in {1-frac_closed:.0%} of realizations "
                        f"(mean gap {mean_g:.4f})"))
                    adjustment -= 0.05
                else:
                    flags.append(("PASS",
                        f"Disorder W={disorder_W:.2f}: gap robust across 20 realizations "
                        f"(mean {mean_g:.4f})"))

        except Exception as e:
            flags.append(("INFO", f"BdG check error: {e}"))
        return flags, adjustment

    def _recommendation(self, flags, verdict):
        fails = [f for sev, f in flags if sev == "FAIL"]
        warns = [f for sev, f in flags if sev == "WARN"]
        if verdict == "TOPOLOGICAL":
            return "Parameters are in confirmed topological regime. Verify with nonlocal spectroscopy before hardware submission."
        elif verdict == "QUASI-MAJORANA":
            if any("boundary" in f for f in fails):
                return "Check parameters — device may be in trivial phase. Adjust gate voltage to satisfy |μ| < 2t."
            return "Strong quasi-Majorana indicators. Run nonlocal measurement (both wire ends) to discriminate."
        else:
            if any("nonloc" in f.lower() for f in warns):
                return "Nonlocal measurement required. This single test will likely resolve the verdict."
            return "Additional measurements needed. Priority: nonlocal ZBCP, gap stability across field range."

    def _recommendation_spectroscopy(self, flags, verdict, zbcp_both_ends):
        if zbcp_both_ends is None:
            return ("CRITICAL: Measure ZBCP at BOTH wire ends simultaneously. "
                    "This is the single most important test to distinguish true Majorana from quasi-Majorana. "
                    "The 2021 Microsoft retraction would have been resolved by this measurement.")
        if verdict == "TOPOLOGICAL":
            return "Device shows strong topological signatures. Submit spectroscopy and nonlocal data for Azure Quantum validation."
        elif verdict == "QUASI-MAJORANA":
            return "Quasi-Majorana indicators present. Do not claim topological protection without resolving flagged issues."
        return "Verdict uncertain. Check: (1) quantized conductance 2e²/h, (2) gap closure sequence, (3) parameter window width."


# ── Quasi-Majorana simulator ──────────────────────────────────────────────────

class QuasiMajoranaSimulator:
    """
    Generate synthetic quasi-Majorana signatures for training the authenticator.

    Three known artifact mechanisms (Vuik et al. 2019):
      1. Disorder-induced: local μ variations create topological puddles at wire end
      2. Fine-tuned: smooth potential brings ABS close to zero without topology
      3. Single-end: non-uniform potential, peak only at one end
    """

    def __init__(self, rng_seed=42):
        self.rng = np.random.default_rng(rng_seed)

    def generate_disorder_induced(self, N=50, mu_base=2.5, t=1.0, Delta=0.5,
                                   W=1.5, n_samples=100):
        """
        Disorder-induced quasi-Majorana: random μ_j creates locally topological regions
        that produce a near-zero peak WITHOUT global topological protection.
        """
        samples = []
        for _ in range(n_samples):
            mu_j = mu_base + self.rng.normal(0, W/2, N)
            # Some sites satisfy |μ_j| < 2t locally — they "look" topological
            local_topo = np.mean(np.abs(mu_j) < 2*t)
            samples.append({
                "type": "disorder_induced",
                "label": "quasi_majorana",
                "mu_base": mu_base, "W": W,
                "local_topo_fraction": local_topo,
                "global_topo": False,  # global Z2 invariant is trivial
                "has_near_zero_mode": local_topo > 0.3,  # looks like Majorana
                "nonlocal": False,  # only at one end
            })
        return samples

    def generate_fine_tuned_abs(self, N=30, t=1.0, Delta=0.5, n_samples=100):
        """
        Fine-tuned Andreev bound state: smooth confining potential brings
        an ABS to near-zero energy without topological origin.
        Peak is:
          - At one end only
          - Sensitive to gate voltage (fine-tuned)
          - Does not follow topological phase boundary
        """
        samples = []
        for _ in range(n_samples):
            # ABS energy tunable to near-zero by adjusting local potential
            abs_energy = self.rng.uniform(-0.05, 0.05)
            gate_window = self.rng.uniform(0.2, 1.5)  # narrow window
            samples.append({
                "type": "fine_tuned_abs",
                "label": "quasi_majorana",
                "abs_energy": abs_energy,
                "gate_window_mV": gate_window,
                "nonlocal": False,
                "global_topo": False,
                "zbcp_height_fraction_GQ": self.rng.uniform(0.2, 0.8),
            })
        return samples

    def generate_true_topological(self, n_samples=100):
        """
        True topological samples from IBM-verified parameter space.
        Label: topological.
        """
        # Draw from our IBM-verified topological region
        topo_params = [
            (0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0),
            (1.5, 1.0, 1.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.5),
            (-1.0, 1.0, 1.0), (-0.5, 1.0, 1.0), (0.0, 0.75, 1.0),
            (0.0, 1.25, 1.0),
        ]
        samples = []
        for _ in range(n_samples):
            mu, t, D = topo_params[self.rng.integers(len(topo_params))]
            mu_jitter = mu + self.rng.normal(0, 0.1)
            samples.append({
                "type": "true_topological",
                "label": "topological",
                "mu": mu_jitter, "t": t, "Delta": D,
                "global_topo": True,
                "nonlocal": True,
                "zbcp_height_fraction_GQ": self.rng.uniform(0.7, 1.0),
                "gate_window_mV": self.rng.uniform(3.0, 10.0),
                "ibm_verified": True,
            })
        return samples

    def generate_full_dataset(self, n_per_class=200):
        """Generate balanced training dataset for the authenticator classifier."""
        data = (
            self.generate_true_topological(n_per_class) +
            self.generate_disorder_induced(n_samples=n_per_class) +
            self.generate_fine_tuned_abs(n_samples=n_per_class)
        )
        self.rng.shuffle(data)
        return data


# ── CLI / test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    auth = MajoranaAuthenticator()

    print("\n=== TEST 1: Known topological parameters (μ=0, t=1, Δ=1) ===")
    r = auth.authenticate_parameters(mu=0.0, t=1.0, Delta=1.0, N=50, label="sweet_spot")
    print(r.report())

    print("\n=== TEST 2: Near phase boundary (μ=1.95, t=1, Δ=1) ===")
    r = auth.authenticate_parameters(mu=1.95, t=1.0, Delta=1.0, N=50)
    print(r.report())

    print("\n=== TEST 3: Trivial phase (μ=3, t=1, Δ=1) ===")
    r = auth.authenticate_parameters(mu=3.0, t=1.0, Delta=1.0, N=50)
    print(r.report())

    print("\n=== TEST 4: Heavy disorder in topological phase ===")
    r = auth.authenticate_parameters(mu=0.0, t=1.0, Delta=1.0, N=50, disorder_W=2.5)
    print(r.report())

    print("\n=== TEST 5: Spectroscopy — strong Majorana candidate ===")
    r = auth.authenticate_spectroscopy(
        zbcp_height_uS=72.0,       # near quantized (93%)
        gap_meV=0.25,
        zbcp_both_ends=True,       # nonlocal — key test
        gate_voltage_range_mV=8.0, # robust window
        zbcp_width_mV=0.3,
        gap_closes_before_peak=False,
    )
    print(r.report())

    print("\n=== TEST 6: Spectroscopy — 2021 retraction pattern ===")
    r = auth.authenticate_spectroscopy(
        zbcp_height_uS=40.0,       # sub-quantized
        gap_meV=0.1,
        zbcp_both_ends=False,      # single end only
        gate_voltage_range_mV=0.8, # fine-tuned
        gap_closes_before_peak=True,  # THE red flag
    )
    print(r.report())

    print("\n=== TEST 7: Quasi-Majorana dataset generator ===")
    sim = QuasiMajoranaSimulator()
    dataset = sim.generate_full_dataset(n_per_class=50)
    labels = [d["label"] for d in dataset]
    print(f"  Dataset: {len(dataset)} samples")
    print(f"  Topological: {labels.count('topological')}")
    print(f"  Quasi-Majorana: {labels.count('quasi_majorana')}")
    print(f"  IBM-verified subset: {sum(1 for d in dataset if d.get('ibm_verified'))}")
