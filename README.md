# RLRWS: real-time red-light running warning system (IDM-AR v2.1)

The live code for the road tests. Each block is a separate process. The blocks talk over UDP on
localhost.

| # | Script | Role | Receives on | Sends to |
|---|---|---|---|---|
| 1 | `obu_info_block.py` | Reads OBU BSM/SPaT (Commsignia SDK). Detects the intersection and approach and the distance to the stop bar. | 8000 / 7000 on 192.168.0.60 | 10888 |
| 2 | `traffic_prediction_block.py` | Runs the UKF state estimate and the ego prediction | 10888 | 10889, 10900 |
| 3 | `warning_block_IDMAR.py` | Runs the NMPC warning and the individualised IDM-AR v2.1 warning, recalibrates every 10 s and logs to `run_data/` | 10889, 10900 | 10890 |
| 4 | `plotting_block.py` | Shows the driver display (green, yellow or red circle) | 10890 | |

## Run

Open one terminal per block, run each from this folder, and start them in the order above:

```
python obu_info_block.py
python traffic_prediction_block.py
python warning_block_IDMAR.py
python plotting_block.py
```

Before each driver, edit the top of `warning_block_IDMAR.py`:

- Set `TEST_NAME`.
- For a returning driver, list their earlier `record_data.csv` files in `DRIVER_HISTORY`.

Restart the warning block between drivers. The laptop must have the IP 192.168.0.60 on the OBU
network.

## Files

- `idm_ar.py`: the driver model (b, κ, ρ), the calibration (Bayesian MAP around the population
  prior) and the individual warning.
- `map/`, `traj_ref/`: the reference trajectories and the stop-bar distances for intersections 1-5.
  `readme` lists the intersection ids.
- The other modules are the supporting code (UKF, prediction, NMPC, geometry).

## Requirements

Python 3 with the packages in `requirements.txt`. You also need `pycmssdk` (the Commsignia SDK), which
is installed from the OBU vendor package and not from pip.

## Known issue

`time_convert.calc_change_time` does not wrap at the hour. J2735 `minEndTime` is given in tenths of a
second within the hour. Close to hh:00, when the light's next change falls in the next hour, the
signal prediction is wrong:

- a red light is read as green;
- a green or yellow light is read as red.

The fix, not yet applied, is `sec = (sec + 1800) % 3600 - 1800`.
