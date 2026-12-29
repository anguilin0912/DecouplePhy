# datasets

Raw SWaT, BATADAL, and HAI data are **not** redistributed in this repository because they are governed by their original licences. Download them from the official sources and convert them to IPAL newline-delimited state logs.

## Official sources

| Dataset | Source | Notes |
|---|---|---|
| SWaT | https://itrust.sutd.edu.sg/itrust-labs_datasets/ | Use the normal/attack state files from SWaT Dataset A1–A6. |
| BATADAL | https://www.batadal.net/ | Use training dataset 03 and the official test dataset (dataset04 is also part of the evaluation stream in this work). |
| HAI | https://github.com/icsdataset/hai | Use the HAI 1.0 train/test state logs. |

## Expected files

```text
datasets/
├── SWaT/
│   ├── SWaT_Dataset_Normal_v1.state.gz
│   ├── SWaT_Dataset_Attack_v0.state.gz
│   └── attacks.json
├── BATADAL/
│   ├── BATADAL_dataset03.state.gz
│   ├── BATADAL_dataset04.state.gz
│   ├── BATADAL_test_dataset.state.gz
│   └── attacks.json
└── HAI/
    ├── train1.state.gz
    ├── test1.state.gz ... test5.state.gz
    └── attacks.json
```

Each `.state.gz` file is gzip-compressed newline-delimited JSON. Every line contains at least:

```json
{"timestamp": 1, "state": {"SENSOR_1": 0.0, "...": 0.0}, "malicious": false}
```

For test files, `malicious` may be `true/false` or an attack identifier; the evaluation helpers treat `false`, `0`, empty strings, and `none` as normal. `attacks.json` is a JSON list of event objects:

```json
[
  {"id": "1", "start": 100, "end": 180, "attack_point": ["state;MV504"], "description": "Open MV504"}
]
```

The conversion utility in the public IPAL dataset repository can convert the original CSV/state logs into this format: https://github.com/fkie-cad/ipal_datasets

## Protocol used in the paper

- **SWaT**: skip the first 80,000 normal states during training; evaluate on the attack state file.
- **BATADAL**: train on `BATADAL_dataset03.state.gz`; evaluate on the concatenation of `BATADAL_dataset04.state.gz` and `BATADAL_test_dataset.state.gz`.
- **HAI**: train on `train1.state.gz` only; evaluate on `test1`–`test5` as one stream.

The paths and file names are read by `scripts/run_ids_seed.py`; see the `DATASETS` dictionary in that file.
