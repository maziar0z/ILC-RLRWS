"""Warning block with the IDM-AR individualised warning (replaces the IDM-ILC of
warning_block_Jianshe.py; that file is unchanged).  Same UDP ports, same 1 Hz loop, same NMPC.

Differences to warning_block_Jianshe.py
  * warning shown = idm_ar.individual_warning() (IDM-AR v2): the MPC warning plus an individual
    adjustment. Conservative drivers (braking style b <= b_MPC) see the MPC warning unchanged; others
    see the MPC plan an individual lead time earlier plus an extra proportional to their braking
    deficit, never more than 1.0 m/s^2 beyond the MPC request (idm_ar.CAP_ADD).
    Display scale u = 100 <-> -3.5 m/s^2 (max hard brake).
  * calibration every 10 s from this session's record_data.csv (+ optional earlier sessions of the
    same driver, DRIVER_HISTORY) by Bayesian MAP around the population prior.  No seed file and no
    50/50 blending are needed: with little data the estimate stays at the prior.
  * post-filters: the system rules are kept (far away -> 0, false detection at the bar -> 0,
    stopped at red bar -> 35, cap 100).  Removed: the "w0, w1, w2 < 1 -> 0" rule (it cancels the
    early warning) and the "MPC_warning <= 20 and u > 50 -> 1.5 * MPC_warning" cap (it overrode
    39 % of the warnings in the road tests; MPC_warning is small by construction because the NMPC
    starts every plan from acc = 0).
  * newestData_msg is initialised (the original crashes if it starts before the prediction block).
  * extra record columns: ILC_a_target, ILC_a_natural, ILC_lead_s (lead used at that tick).
"""
import sys
import pickle as pkl
import traceback
import datetime
import socket
import os
import time

import numpy as np
import pandas as pd

from time_convert import *
from coord2dist import *
from cav_data import *
from prediction import *
from UKF import *
from estimation_param import *
from est_pred_param import *
from warning import *
import idm_ar

TEST_NAME = "test35"
CALIBRATION_INTERVAL = 10          # s
DRIVER_HISTORY = []                # optional: earlier record_data.csv files of the same driver

safe_test_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in TEST_NAME.strip()) or "unnamed_test"
Run_data_dir = os.path.join("run_data", f"{safe_test_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
os.makedirs(Run_data_dir, exist_ok=True)
Record_data = os.path.join(Run_data_dir, "record_data.csv")
ILC_params_file = os.path.join(Run_data_dir, "ilc_params_log.csv")

Yellow_limit = 30

HOST_REC, PORT_REC = "", 10889
s_rec = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s_rec.bind((HOST_REC, PORT_REC))
HOST_REC1, PORT_REC1 = "", 10900
s_rec1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s_rec1.bind((HOST_REC1, PORT_REC1))
HOST_SEND, PORT_SEND = "localhost", 10890
s_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

s_rec.setblocking(False)
s_rec1.setblocking(False)
sim_param = SimParameter()
current_time = datetime.datetime.now()
last_time = current_time
last_calibration_time = time.time()
pos_ego = 2000
ff_spd = None
newestData_msg = None

# ---- driver model: start from the population prior (or from earlier sessions of this driver)
REC_COLS = ["timestamp", "pos_ego", "spd_ego", "tl_now", "MPC_warning", "warning_2", "ILC_warning"]
history = [pd.read_csv(f, usecols=REC_COLS) for f in DRIVER_HISTORY if os.path.exists(f)]
hist_samples = pd.concat([idm_ar.build_samples(h) for h in history]) if history else None
theta, cal_info = idm_ar.calibrate(hist_samples)
print(f"[IDM-AR] start  b={theta[0]:.3f} kappa={theta[1]:.3f} rho={theta[2]:.3f} "
      f"lead={idm_ar.lead_time(theta):.2f}s  (n_hist={cal_info['n']})")


def append_csv_row(csv_path, row):
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    pd.DataFrame([row]).to_csv(csv_path, mode="a", header=write_header, index=False)


def summarize_tl_prediction(predicted_tl_state, dt=0.2, n_preview=20):
    tl_values = np.asarray(predicted_tl_state).reshape(-1)
    if len(tl_values) == 0:
        return None, None, None, ""
    tl_now = float(tl_values[0])
    tl_change_step = None
    for idx, value in enumerate(tl_values[1:], start=1):
        if value != tl_values[0]:
            tl_change_step = idx
            break
    tl_change_time_s = None if tl_change_step is None else round(tl_change_step * dt, 2)
    tl_first_20 = " ".join(str(int(v)) if float(v).is_integer() else str(float(v)) for v in tl_values[:n_preview])
    return tl_now, tl_change_step, tl_change_time_s, tl_first_20


def make_record_row(current_time, pos_ego, spd_ego, warning_signal, predicted_tl_state, warning_showed,
                    current_ref_file=None, current_intersection=None, current_approach=None, info=None):
    tl_now, tl_change_step, tl_change_time_s, tl_first_20 = summarize_tl_prediction(predicted_tl_state)
    info = info or {}
    return {
        "timestamp": current_time, "pos_ego": pos_ego, "spd_ego": spd_ego,
        "current_ref_file": current_ref_file, "current_intersection": current_intersection,
        "current_approach": current_approach, "tl_now": tl_now, "tl_change_step": tl_change_step,
        "tl_change_time_s": tl_change_time_s, "tl_first_20": tl_first_20,
        "MPC_warning": warning_signal[0], "warning_1": warning_signal[1], "warning_2": warning_signal[2],
        "warning_3": warning_signal[3], "warning_4": warning_signal[4], "warning_5": warning_signal[5],
        "predicted_tl_state": predicted_tl_state, "ILC_warning": warning_showed,
        "ILC_a_target": info.get("a_tgt"), "ILC_a_natural": info.get("a_nat"),
        "ILC_lead_s": info.get("lead"),
    }


def make_ilc_param_row(current_time, theta, info):
    return {"timestamp": current_time, "b": theta[0], "kappa": theta[1], "rho": theta[2],
            "T_lead_at_8s": idm_ar.lead_time(theta, 8.0), "extra_gain": idm_ar.extra_gain(theta),
            "n_samples": info.get("n", 0),
            "J_final": info.get("cost", np.nan), "calib_time_s": info.get("sec", np.nan)}


def passer(pos_ego, spd_ego, predicted_tl_state):
    """Stopped (<= 4 m/s) within 60 m of the bar on red."""
    return 0 <= pos_ego <= 60 and spd_ego <= 4 and predicted_tl_state[0, 0] == 0


append_csv_row(ILC_params_file, make_ilc_param_row(current_time, theta, cal_info))

while True:
    current_time = datetime.datetime.now()
    if (current_time - last_time).total_seconds() >= 1:
        last_time = current_time
        newestData_predicted = None
        while True:
            try:
                data_predicted, _ = s_rec.recvfrom(500000)
                if data_predicted:
                    newestData_predicted = data_predicted
            except socket.error:
                break
        while True:
            try:
                data_msg, _ = s_rec1.recvfrom(500000)
                if data_msg:
                    newestData_msg = data_msg
            except socket.error:
                break
        if newestData_msg:
            ff_spd = pkl.loads(newestData_msg).ff_spd
        if not newestData_predicted:
            continue

        data_orig = pkl.loads(newestData_predicted)
        pos_pred_ego = data_orig.pos_pred_ego
        pos_pred_max_ego = data_orig.pos_pred_max_ego
        pos_pred_min_ego = data_orig.pos_pred_min_ego
        spd_pred_ego = data_orig.spd_pred_ego
        predicted_tl_state = data_orig.predicted_tl_state
        pos_ego = data_orig.pos_ego
        spd_ego = data_orig.spd_ego
        current_ref_file = getattr(data_orig, "current_ref_file", None)
        current_intersection = getattr(data_orig, "current_intersection", None)
        current_approach = getattr(data_orig, "current_approach", None)
        if pos_ego < 500:
            warning_signal = warning(pos_pred_ego, pos_pred_max_ego, pos_pred_min_ego, pos_ego, spd_ego,
                                     spd_pred_ego, predicted_tl_state, sim_param)
        else:
            warning_signal = np.zeros((50))

        # ---- individualised warning (IDM-AR inverse)
        tl0 = float(predicted_tl_state[0][0])
        warning_showed, info = idm_ar.individual_warning(theta, spd_ego, pos_ego, tl0, warning_signal)

        # ---- system rules
        if pos_ego > 2.5 * 30 + 30 ** 2 / (2 * 3.414):        # far from the bar
            warning_showed = 0
        if pos_ego < 3 and spd_ego > 18:                      # false detection at the bar
            warning_showed = 0
            warning_signal[0] = 0
        if passer(pos_ego, spd_ego, predicted_tl_state):      # stopped at red: red message
            warning_signal[0] = Yellow_limit + 5
            warning_showed = Yellow_limit + 5
        warning_showed = float(min(max(warning_showed, 0.0), 100.0))

        print("MPC warning ", warning_signal[0], " shown ", round(warning_showed, 2),
              " a_tgt ", round(info["a_tgt"], 2), " a_nat ", round(info["a_nat"], 2))
        s_send.sendto(pkl.dumps(warning_showed), (HOST_SEND, PORT_SEND))

        append_csv_row(Record_data, make_record_row(current_time, pos_ego, spd_ego, warning_signal,
                                                    predicted_tl_state, warning_showed, current_ref_file,
                                                    current_intersection, current_approach, info))

        # ---- every 10 s: recalibrate on this session (+ history)
        now = time.time()
        if now - last_calibration_time >= CALIBRATION_INTERVAL:
            last_calibration_time = now
            try:
                t0 = time.time()
                rec = pd.read_csv(Record_data, usecols=REC_COLS)
                samples = idm_ar.build_samples(rec)
                if hist_samples is not None:
                    samples = pd.concat([hist_samples, samples])
                theta, cal_info = idm_ar.calibrate(samples, x0=theta)
                cal_info["sec"] = time.time() - t0
                print(f"[IDM-AR] n={cal_info['n']} b={theta[0]:.3f} kappa={theta[1]:.3f} rho={theta[2]:.3f} "
                      f"lead={idm_ar.lead_time(theta):.2f}s ({cal_info['sec']:.3f}s)")
            except Exception:
                print("[IDM-AR] calibration error:")
                traceback.print_exc()

        append_csv_row(ILC_params_file, make_ilc_param_row(current_time, theta, cal_info))
