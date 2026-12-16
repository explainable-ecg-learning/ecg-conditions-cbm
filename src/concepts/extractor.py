"""500 Hz NeuroKit2 multi-lead heartbeat concept extractor producing the canonical 64-feature signal vector."""
from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import neurokit2 as nk
import numpy as np

from src.concepts.schema import CANONICAL_SIGNAL_CONCEPTS, wrap_deg

_NAME_TO_IDX: Dict[str, int] = {s.name: i for i, s in enumerate(CANONICAL_SIGNAL_CONCEPTS)}

# Canonical 12-lead indices
_I, _II, _III, _AVR, _AVL, _AVF, _V1, _V2, _V3, _V4, _V5, _V6 = range(12)

_INFERIOR_LEADS = (_II, _III, _AVF)
_ANTERIOR_LEADS = (_V1, _V2, _V3, _V4)
_LATERAL_LEADS = (_I, _AVL, _V5, _V6)
_LIMB_LEADS = (_I, _II, _III, _AVR, _AVL, _AVF)
_NON_AVR_LEADS = (_I, _II, _III, _AVL, _AVF, _V1, _V2, _V3, _V4, _V5, _V6)


def _safe_nan_array(arr: object, n_beats: int) -> np.ndarray:
    if arr is None:
        return np.full(n_beats, np.nan, dtype=np.float64)
    out = np.asarray(arr, dtype=np.float64).ravel()
    if len(out) < n_beats:
        pad = np.full(n_beats - len(out), np.nan, dtype=np.float64)
        out = np.concatenate([out, pad])
    return out[:n_beats]


def _detect_rpeaks_consensus(signal: np.ndarray, fs: int) -> np.ndarray:
    """Detect R-peaks using Lead II with fallback to V5, V2, and multi-lead RMS."""
    candidates = [signal[_II], signal[_V5], signal[_V2], np.sqrt(np.mean(signal ** 2, axis=0))]
    best_peaks = np.array([], dtype=np.int64)
    for ch in candidates:
        if not np.isfinite(ch).all() or np.std(ch) < 1e-5:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info = nk.ecg_peaks(ch, sampling_rate=fs, method="neurokit")
            peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
            peaks = peaks[(peaks >= 0) & (peaks < signal.shape[1])]
            if len(peaks) >= 3:
                rr_s = np.diff(peaks) / float(fs)
                valid_rr = (rr_s >= 0.25) & (rr_s <= 2.5)
                if valid_rr.mean() >= 0.6:
                    return peaks
            if len(peaks) > len(best_peaks):
                best_peaks = peaks
        except Exception:
            continue
    return best_peaks


def _delineate_lead(lead_sig: np.ndarray, rpeaks: np.ndarray, fs: int) -> Dict[str, np.ndarray]:
    """Run NeuroKit2 DWT delineation safely on a single lead."""
    n_beats = len(rpeaks)
    keys = (
        "ECG_P_Onsets", "ECG_P_Peaks", "ECG_P_Offsets",
        "ECG_Q_Peaks", "ECG_R_Onsets", "ECG_R_Offsets", "ECG_S_Peaks",
        "ECG_T_Onsets", "ECG_T_Peaks", "ECG_T_Offsets",
    )
    empty = {k: np.full(n_beats, np.nan, dtype=np.float64) for k in keys}
    if n_beats < 2 or not np.isfinite(lead_sig).all() or np.std(lead_sig) < 1e-5:
        return empty
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(
                lead_sig, rpeaks, sampling_rate=fs, method="dwt", show=False
            )
        return {k: _safe_nan_array(waves.get(k), n_beats) for k in keys}
    except Exception:
        return empty


def _valid_idx(val: float, t_len: int) -> Optional[int]:
    if not np.isfinite(val):
        return None
    iv = int(round(val))
    if 0 <= iv < t_len:
        return iv
    return None


def _beat_tp_baseline(
    lead_sig: np.ndarray,
    r_idx: int,
    t_off: Optional[int],
    next_p_on: Optional[int],
    qrs_on: Optional[int],
    fs: int,
) -> float:
    """Compute per-beat TP-segment isoelectric baseline (fallback pre-QRS PR/baseline)."""
    t_len = lead_sig.shape[0]
    if t_off is not None and next_p_on is not None:
        a = t_off + int(0.02 * fs)
        b = next_p_on - int(0.02 * fs)
        if b - a >= max(5, int(0.02 * fs)) and 0 <= a and b <= t_len:
            return float(np.median(lead_sig[a:b]))
    if qrs_on is not None:
        a = max(0, qrs_on - int(0.04 * fs))
        b = max(a + 1, qrs_on - int(0.008 * fs))
        if b <= t_len and b > a:
            return float(np.median(lead_sig[a:b]))
    a = max(0, r_idx - int(0.12 * fs))
    b = max(a + 1, r_idx - int(0.06 * fs))
    return float(np.median(lead_sig[a:b]))


def _measure_territorial_q(
    sig: np.ndarray,
    leads: Tuple[int, ...],
    qrs_on: int,
    qrs_off: int,
    baselines: Dict[int, float],
    fs: int,
) -> Tuple[float, float]:
    """Measure deepest Q-wave amplitude (<=0 mV) and max Q/R ratio across a lead territory."""
    q_vals: List[float] = []
    qr_ratios: List[float] = []
    qs_win = max(2, int(0.045 * fs))
    for ch in leads:
        seg = sig[ch, qrs_on : qrs_off + 1] - baselines[ch]
        if seg.size < 2:
            continue
        r_lead = max(0.0, float(np.max(seg)))
        if r_lead > 0.05:
            above = np.where(seg >= 0.5 * r_lead)[0]
            q_end = int(above[0]) if above.size > 0 else min(len(seg), qs_win)
            q_end = max(1, min(q_end, qs_win))
        else:
            q_end = min(len(seg), qs_win)
        q_val = min(0.0, float(np.min(seg[:q_end])))
        q_vals.append(q_val)
        qr_ratios.append(abs(q_val) / max(r_lead, 0.05))
    if not q_vals:
        return 0.0, 0.0
    return float(min(q_vals)), float(max(qr_ratios))


def _signed_t_amp(
    lead_sig: np.ndarray,
    bl: float,
    t_pk: int,
    t_on: Optional[int],
    t_off: Optional[int],
    fs: int,
) -> float:
    """Measure signed T-wave peak amplitude relative to TP baseline."""
    t_len = lead_sig.shape[0]
    if t_on is not None and t_off is not None and t_off > t_on + 4:
        a, b = max(0, t_on), min(t_len, t_off + 1)
    else:
        half = int(0.04 * fs)
        a, b = max(0, t_pk - half), min(t_len, t_pk + half + 1)
    seg = lead_sig[a:b] - bl
    if seg.size == 0:
        return float(lead_sig[t_pk] - bl)
    return float(seg[int(np.argmax(np.abs(seg)))])


def extract_concepts_500hz(signal_500hz: np.ndarray, fs: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Extract canonical 64 ECG heartbeat signal concepts and binary masks from a (12, T) calibrated-mV ECG.

    Returns:
        values: float32 array of shape ``(64,)`` in physical units (``0.0`` where unobserved).
        mask: float32 array of shape ``(64,)`` in ``{0.0, 1.0}``.
    """
    n_sig = len(CANONICAL_SIGNAL_CONCEPTS)
    values = np.zeros(n_sig, dtype=np.float32)
    mask = np.zeros(n_sig, dtype=np.float32)

    if signal_500hz.ndim != 2 or signal_500hz.shape[0] != 12 or signal_500hz.shape[1] < fs:
        return values, mask

    sig = np.asarray(signal_500hz, dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    t_len = sig.shape[1]

    def _set(name: str, val: float) -> None:
        if not np.isfinite(val):
            return
        idx = _NAME_TO_IDX[name]
        spec = CANONICAL_SIGNAL_CONCEPTS[idx]
        if spec.kind == "angle_deg":
            values[idx] = float(wrap_deg(val))
        else:
            values[idx] = float(np.clip(val, spec.clamp_lo, spec.clamp_hi))
        mask[idx] = 1.0

    rpeaks = _detect_rpeaks_consensus(sig, fs)
    n_beats = len(rpeaks)
    if n_beats < 2:
        return values, mask

    # Rhythm & HRV
    rr_s = np.diff(rpeaks) / float(fs)
    rr_valid = rr_s[(rr_s >= 0.30) & (rr_s <= 2.0)]
    if rr_valid.size >= 1:
        med_rr_s = float(np.median(rr_valid))
        hr_bpm = 60.0 / med_rr_s
        _set("HR_bpm", hr_bpm)
        if rr_valid.size >= 2:
            rr_ms = rr_valid * 1000.0
            rr_std = float(np.std(rr_ms))
            rr_mean = float(np.mean(rr_ms))
            rr_diffs = np.diff(rr_ms)
            _set("RR_std_ms", rr_std)
            _set("RMSSD_ms", float(np.sqrt(np.mean(rr_diffs ** 2))))
            _set("RR_cv", rr_std / max(rr_mean, 1.0))
            _set("pNN50", float(np.mean(np.abs(rr_diffs) > 50.0)))
    else:
        med_rr_s = float(np.median(rr_s)) if rr_s.size > 0 else 0.85

    # DWT delineation on Lead II + consensus fallback on V5 and V2
    w_ii = _delineate_lead(sig[_II], rpeaks, fs)
    w_v2 = _delineate_lead(sig[_V2], rpeaks, fs)
    w_v5 = _delineate_lead(sig[_V5], rpeaks, fs)

    def _pick(key: str, b: int) -> Optional[int]:
        for w in (w_ii, w_v5, w_v2):
            v = _valid_idx(w[key][b], t_len)
            if v is not None:
                return v
        return None

    ms_per_sample = 1000.0 / float(fs)

    # Beat-level accumulators
    p_cnt = q_cnt = r_cnt = s_cnt = t_cnt = u_cnt = 0
    pr_cnt = qrs_cnt = st_cnt = qt_cnt = 0

    p_durs: List[float] = []
    q_durs: List[float] = []
    r_durs: List[float] = []
    s_durs: List[float] = []
    t_durs: List[float] = []
    u_durs: List[float] = []
    pr_durs: List[float] = []
    qrs_durs: List[float] = []
    st_durs: List[float] = []
    qt_durs: List[float] = []

    p_amps_ii: List[float] = []
    q_amps_ii: List[float] = []
    r_amps_ii: List[float] = []
    s_amps_ii: List[float] = []
    t_amps_ii: List[float] = []
    u_amps_v2v3: List[float] = []

    r_amps_v5: List[float] = []
    r_amps_v6: List[float] = []
    r_amps_v1: List[float] = []
    r_amps_avl: List[float] = []
    s_amps_v1: List[float] = []
    s_amps_v3: List[float] = []
    s_amps_v6: List[float] = []
    t_amps_v2: List[float] = []
    t_amps_v5: List[float] = []
    p_term_v1_list: List[float] = []

    qrs_area_i: List[float] = []
    qrs_area_avf: List[float] = []
    t_area_i: List[float] = []
    t_area_avf: List[float] = []
    st_dev_ant_list: List[float] = []
    st_dev_inf_list: List[float] = []
    st_dev_lat_list: List[float] = []
    t_sym_list: List[float] = []
    t_amps_inf_list: List[float] = []
    t_amps_lat_list: List[float] = []
    t_amps_by_lead: Dict[int, List[float]] = {ch: [] for ch in _NON_AVR_LEADS}

    q_amp_inf_list: List[float] = []
    q_amp_ant_list: List[float] = []
    q_amp_lat_list: List[float] = []
    qr_inf_list: List[float] = []
    qr_ant_list: List[float] = []
    qr_lat_list: List[float] = []
    qrs_rms_limb_list: List[float] = []

    for b in range(n_beats):
        r_pk = int(rpeaks[b])
        p_on = _pick("ECG_P_Onsets", b)
        p_pk = _pick("ECG_P_Peaks", b)
        p_off = _pick("ECG_P_Offsets", b)
        q_pk = _pick("ECG_Q_Peaks", b)
        qrs_on = _pick("ECG_R_Onsets", b)
        qrs_off = _pick("ECG_R_Offsets", b)
        s_pk = _pick("ECG_S_Peaks", b)
        t_on = _pick("ECG_T_Onsets", b)
        t_pk = _pick("ECG_T_Peaks", b)
        t_off = _pick("ECG_T_Offsets", b)
        next_p_on = _pick("ECG_P_Onsets", b + 1) if b + 1 < n_beats else None

        beat_bls: Dict[int, float] = {}

        def _bl(ch: int) -> float:
            if ch not in beat_bls:
                beat_bls[ch] = _beat_tp_baseline(sig[ch], r_pk, t_off, next_p_on, qrs_on, fs)
            return beat_bls[ch]

        bl_ii = _bl(_II)

        # R-wave anchored at consensus R-peak
        r_cnt += 1
        r_win_a = max(0, r_pk - int(0.03 * fs))
        r_win_b = min(t_len, r_pk + int(0.03 * fs) + 1)
        r_amps_ii.append(float(np.max(sig[_II, r_win_a:r_win_b]) - bl_ii))

        # P-wave
        if p_pk is not None:
            p_cnt += 1
            p_amps_ii.append(float(sig[_II, p_pk] - bl_ii))
        if p_on is not None and p_off is not None and 20 <= (p_off - p_on) * ms_per_sample <= 240:
            p_durs.append((p_off - p_on) * ms_per_sample)
            if p_off - p_on >= 4:
                mid_p = (p_on + p_off) // 2
                p_term_v1_list.append(float(np.min(sig[_V1, mid_p : p_off + 1]) - _bl(_V1)))

        # Q-wave & S-wave on Lead II
        if q_pk is not None and (sig[_II, q_pk] - bl_ii) < -0.01:
            q_cnt += 1
            q_amps_ii.append(float(sig[_II, q_pk] - bl_ii))
            if qrs_on is not None and q_pk >= qrs_on:
                qd = max(10.0, 2.0 * (q_pk - qrs_on) * ms_per_sample)
                if qd <= 120.0:
                    q_durs.append(qd)

        if s_pk is not None and (sig[_II, s_pk] - bl_ii) < -0.01:
            s_cnt += 1
            s_amps_ii.append(float(sig[_II, s_pk] - bl_ii))
            if qrs_off is not None and qrs_off >= s_pk:
                sd = max(15.0, 2.0 * (qrs_off - s_pk) * ms_per_sample)
                if sd <= 150.0:
                    s_durs.append(sd)

        if q_pk is not None and s_pk is not None and s_pk > q_pk:
            rd = (s_pk - q_pk) * ms_per_sample * 0.65
            if 15.0 <= rd <= 150.0:
                r_durs.append(rd)
        elif qrs_on is not None and qrs_off is not None and qrs_off > qrs_on:
            rd = (qrs_off - qrs_on) * ms_per_sample * 0.55
            if 15.0 <= rd <= 150.0:
                r_durs.append(rd)

        # Intervals
        if p_on is not None and qrs_on is not None:
            pr = (qrs_on - p_on) * ms_per_sample
            if 60.0 <= pr <= 400.0:
                pr_cnt += 1
                pr_durs.append(pr)

        if qrs_on is not None and qrs_off is not None:
            qrs = (qrs_off - qrs_on) * ms_per_sample
            if 40.0 <= qrs <= 240.0:
                qrs_cnt += 1
                qrs_durs.append(qrs)

                for ch in range(12):
                    _bl(ch)

                r_amps_v5.append(float(max(0.0, np.max(sig[_V5, qrs_on : qrs_off + 1]) - beat_bls[_V5])))
                r_amps_v6.append(float(max(0.0, np.max(sig[_V6, qrs_on : qrs_off + 1]) - beat_bls[_V6])))
                r_amps_v1.append(float(max(0.0, np.max(sig[_V1, qrs_on : qrs_off + 1]) - beat_bls[_V1])))
                r_amps_avl.append(float(max(0.0, np.max(sig[_AVL, qrs_on : qrs_off + 1]) - beat_bls[_AVL])))
                s_amps_v1.append(float(min(0.0, np.min(sig[_V1, qrs_on : qrs_off + 1]) - beat_bls[_V1])))
                s_amps_v3.append(float(min(0.0, np.min(sig[_V3, qrs_on : qrs_off + 1]) - beat_bls[_V3])))
                s_amps_v6.append(float(min(0.0, np.min(sig[_V6, qrs_on : qrs_off + 1]) - beat_bls[_V6])))

                qrs_area_i.append(float(np.sum(sig[_I, qrs_on : qrs_off + 1] - beat_bls[_I])))
                qrs_area_avf.append(float(np.sum(sig[_AVF, qrs_on : qrs_off + 1] - beat_bls[_AVF])))

                # Territorial Q-waves
                qi, qri = _measure_territorial_q(sig, _INFERIOR_LEADS, qrs_on, qrs_off, beat_bls, fs)
                qa, qra = _measure_territorial_q(sig, _ANTERIOR_LEADS, qrs_on, qrs_off, beat_bls, fs)
                ql, qrl = _measure_territorial_q(sig, _LATERAL_LEADS, qrs_on, qrs_off, beat_bls, fs)
                q_amp_inf_list.append(qi)
                q_amp_ant_list.append(qa)
                q_amp_lat_list.append(ql)
                qr_inf_list.append(qri)
                qr_ant_list.append(qra)
                qr_lat_list.append(qrl)

                # Limb QRS RMS amplitude
                limb_rms = [
                    float(np.sqrt(np.mean((sig[ch, qrs_on : qrs_off + 1] - beat_bls[ch]) ** 2)))
                    for ch in _LIMB_LEADS
                ]
                qrs_rms_limb_list.append(float(np.mean(limb_rms)))

                # Territorial ST deviations at J + 60 ms
                j60 = qrs_off + int(0.06 * fs)
                if j60 + 2 < t_len and j60 - 2 >= 0:
                    st_v2 = float(np.median(sig[_V2, j60 - 2 : j60 + 3]) - beat_bls[_V2])
                    st_v3 = float(np.median(sig[_V3, j60 - 2 : j60 + 3]) - beat_bls[_V3])
                    st_dev_ant_list.append(0.5 * (st_v2 + st_v3))

                    st_inf = [float(np.median(sig[ch, j60 - 2 : j60 + 3]) - beat_bls[ch]) for ch in _INFERIOR_LEADS]
                    st_lat = [float(np.median(sig[ch, j60 - 2 : j60 + 3]) - beat_bls[ch]) for ch in _LATERAL_LEADS]
                    st_dev_inf_list.append(float(np.mean(st_inf)))
                    st_dev_lat_list.append(float(np.mean(st_lat)))

        # T-wave & ST/QT intervals
        if t_pk is not None:
            t_cnt += 1
            t_amps_ii.append(float(sig[_II, t_pk] - bl_ii))
            t_amps_v2.append(float(sig[_V2, t_pk] - _bl(_V2)))
            t_amps_v5.append(float(sig[_V5, t_pk] - _bl(_V5)))

            t_inf_vals = [_signed_t_amp(sig[ch], _bl(ch), t_pk, t_on, t_off, fs) for ch in _INFERIOR_LEADS]
            t_lat_vals = [_signed_t_amp(sig[ch], _bl(ch), t_pk, t_on, t_off, fs) for ch in _LATERAL_LEADS]
            t_amps_inf_list.append(float(np.median(t_inf_vals)))
            t_amps_lat_list.append(float(np.median(t_lat_vals)))
            for ch in _NON_AVR_LEADS:
                t_amps_by_lead[ch].append(_signed_t_amp(sig[ch], _bl(ch), t_pk, t_on, t_off, fs))

        if t_on is not None and t_off is not None and 60.0 <= (t_off - t_on) * ms_per_sample <= 350.0:
            t_durs.append((t_off - t_on) * ms_per_sample)
            t_area_i.append(float(np.sum(sig[_I, t_on : t_off + 1] - _bl(_I))))
            t_area_avf.append(float(np.sum(sig[_AVF, t_on : t_off + 1] - _bl(_AVF))))
            if t_pk is not None and t_on < t_pk < t_off:
                sym = (t_off - t_pk) / float(max(t_pk - t_on, 1))
                t_sym_list.append(sym)

        if qrs_off is not None and t_on is not None:
            st = (t_on - qrs_off) * ms_per_sample
            if 15.0 <= st <= 250.0:
                st_cnt += 1
                st_durs.append(st)

        if qrs_on is not None and t_off is not None:
            qt = (t_off - qrs_on) * ms_per_sample
            if 200.0 <= qt <= 660.0:
                qt_cnt += 1
                qt_durs.append(qt)

        # Precordial V2/V3 consensus U-wave post T_offset (40..220 ms)
        if t_off is not None:
            u_a = t_off + int(0.03 * fs)
            u_b = min(t_len - 1, t_off + int(0.24 * fs))
            if next_p_on is not None:
                u_b = min(u_b, next_p_on - int(0.015 * fs))
            if u_b - u_a >= int(0.04 * fs):
                v2_seg = sig[_V2, u_a:u_b] - _bl(_V2)
                v3_seg = sig[_V3, u_a:u_b] - _bl(_V3)
                u_avg = 0.5 * (v2_seg + v3_seg)
                pk_rel = int(np.argmax(u_avg))
                pk_val = float(u_avg[pk_rel])
                if pk_val >= 0.025 and 2 <= pk_rel <= len(u_avg) - 3:
                    u_cnt += 1
                    u_amps_v2v3.append(pk_val)
                    half = 0.5 * pk_val
                    above = np.where(u_avg >= half)[0]
                    if len(above) >= 2:
                        ud = (above[-1] - above[0] + 1) * ms_per_sample * 1.4
                        if 35.0 <= ud <= 240.0:
                            u_durs.append(ud)

    # Beat-level presence fractions [0, 1]
    denom = float(n_beats)
    _set("P_present", p_cnt / denom)
    _set("Q_present", q_cnt / denom)
    _set("R_present", r_cnt / denom)
    _set("S_present", s_cnt / denom)
    _set("T_present", t_cnt / denom)
    _set("U_present", u_cnt / denom)
    _set("PR_present", pr_cnt / denom)
    _set("QRS_present", qrs_cnt / denom)
    _set("ST_present", st_cnt / denom)
    _set("QT_present", qt_cnt / denom)

    # Durations & Intervals
    if p_durs:
        _set("P_dur", float(np.median(p_durs)))
    if q_durs:
        _set("Q_dur", float(np.median(q_durs)))
    if r_durs:
        _set("R_dur", float(np.median(r_durs)))
    if s_durs:
        _set("S_dur", float(np.median(s_durs)))
    if t_durs:
        _set("T_dur", float(np.median(t_durs)))
    if u_durs:
        _set("U_dur", float(np.median(u_durs)))

    if pr_durs:
        _set("PR_dur", float(np.median(pr_durs)))
    if qrs_durs:
        _set("QRS_dur", float(np.median(qrs_durs)))
    if st_durs:
        _set("ST_dur", float(np.median(st_durs)))
    if qt_durs:
        qt_med = float(np.median(qt_durs))
        _set("QT_dur", qt_med)
        if med_rr_s > 0.2:
            _set("QTc_Bazett", qt_med / math.sqrt(med_rr_s))
            _set("QTc_Fridericia", qt_med / (med_rr_s ** (1.0 / 3.0)))

    # Lead-II + U Amplitudes
    if p_amps_ii:
        _set("P_amp_II", float(np.median(p_amps_ii)))
    if q_amps_ii:
        _set("Q_amp_II", float(np.median(q_amps_ii)))
    if r_amps_ii:
        _set("R_amp_II", float(np.median(r_amps_ii)))
    if s_amps_ii:
        _set("S_amp_II", float(np.median(s_amps_ii)))
    if t_amps_ii:
        _set("T_amp_II", float(np.median(t_amps_ii)))
    if u_amps_v2v3:
        _set("U_amp_V2V3", float(np.median(u_amps_v2v3)))

    # Precordial & Conduction/Hypertrophy Voltages
    if r_amps_v5 and r_amps_v6 and s_amps_v1:
        r_v5 = float(np.median(r_amps_v5))
        r_v6 = float(np.median(r_amps_v6))
        s_v1 = float(np.median(s_amps_v1))
        _set("R_amp_V5", r_v5)
        _set("S_amp_V1", s_v1)
        _set("Sokolow_Lyon", abs(s_v1) + max(r_v5, r_v6))
    if r_amps_avl and s_amps_v3:
        r_avl = float(np.median(r_amps_avl))
        s_v3 = float(np.median(s_amps_v3))
        _set("R_amp_aVL", r_avl)
        _set("Cornell_voltage", max(0.0, r_avl) + abs(s_v3))
    elif r_amps_avl:
        _set("R_amp_aVL", float(np.median(r_amps_avl)))

    if r_amps_v1 and s_amps_v1:
        r_v1 = float(np.median(r_amps_v1))
        s_v1 = float(np.median(s_amps_v1))
        _set("R_amp_V1", r_v1)
        _set("R_S_ratio_V1", r_v1 / max(abs(s_v1), 0.05))
        _set("QRS_net_V1", r_v1 + s_v1)
    if r_amps_v6 and s_amps_v6:
        r_v6 = float(np.median(r_amps_v6))
        s_v6 = float(np.median(s_amps_v6))
        _set("S_amp_V6", s_v6)
        _set("QRS_net_V6", r_v6 + s_v6)
    if p_term_v1_list:
        _set("P_term_V1", float(np.median(p_term_v1_list)))

    if t_amps_v2:
        _set("T_amp_V2", float(np.median(t_amps_v2)))
    if t_amps_v5:
        _set("T_amp_V5", float(np.median(t_amps_v5)))

    # Axes & Repolarization
    qrs_ax: Optional[float] = None
    t_ax: Optional[float] = None
    if qrs_area_i and qrs_area_avf:
        ai = float(np.median(qrs_area_i))
        aavf = float(np.median(qrs_area_avf))
        if abs(ai) + abs(aavf) > 1e-6:
            qrs_ax = math.degrees(math.atan2(2.0 * aavf / math.sqrt(3.0), ai))
            _set("QRS_axis_deg", qrs_ax)
    if t_area_i and t_area_avf:
        ti = float(np.median(t_area_i))
        tavf = float(np.median(t_area_avf))
        if abs(ti) + abs(tavf) > 1e-6:
            t_ax = math.degrees(math.atan2(2.0 * tavf / math.sqrt(3.0), ti))
            _set("T_axis_deg", t_ax)
    if qrs_ax is not None and t_ax is not None:
        diff = abs(((qrs_ax - t_ax + 180.0) % 360.0) - 180.0)
        _set("QRS_T_angle_deg", diff)

    st_abs_cands: List[float] = []
    if st_dev_ant_list:
        v_ant = float(np.median(st_dev_ant_list))
        _set("ST_dev_ant", v_ant)
        st_abs_cands.append(abs(v_ant))
    if st_dev_inf_list:
        v_inf = float(np.median(st_dev_inf_list))
        _set("ST_dev_inf", v_inf)
        st_abs_cands.append(abs(v_inf))
    if st_dev_lat_list:
        v_lat = float(np.median(st_dev_lat_list))
        _set("ST_dev_lat", v_lat)
        st_abs_cands.append(abs(v_lat))
    if st_abs_cands:
        _set("ST_dev_max_abs", max(st_abs_cands))

    if t_sym_list:
        _set("T_symmetry", float(np.median(t_sym_list)))
    if t_amps_inf_list:
        _set("T_amp_inf", float(np.median(t_amps_inf_list)))
    if t_amps_lat_list:
        _set("T_amp_lat", float(np.median(t_amps_lat_list)))
    inv_flags = [
        1.0 if (t_amps_by_lead[ch] and float(np.median(t_amps_by_lead[ch])) < -0.05) else 0.0
        for ch in _NON_AVR_LEADS
    ]
    if any(t_amps_by_lead[ch] for ch in _NON_AVR_LEADS):
        _set("T_inv_count", float(np.mean(inv_flags)))

    # Territorial Q-waves & limb QRS RMS
    if q_amp_inf_list:
        _set("Q_amp_inf", float(np.median(q_amp_inf_list)))
    if q_amp_ant_list:
        _set("Q_amp_ant", float(np.median(q_amp_ant_list)))
    if q_amp_lat_list:
        _set("Q_amp_lat", float(np.median(q_amp_lat_list)))
    if qr_inf_list:
        _set("Q_R_ratio_inf", float(np.median(qr_inf_list)))
    if qr_ant_list:
        _set("Q_R_ratio_ant", float(np.median(qr_ant_list)))
    if qr_lat_list:
        _set("Q_R_ratio_lat", float(np.median(qr_lat_list)))
    if qrs_rms_limb_list:
        _set("QRS_rms_limb", float(np.median(qrs_rms_limb_list)))

    return values, mask
