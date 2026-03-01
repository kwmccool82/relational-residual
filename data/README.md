# Source Datasets

The classification pipeline expects the following datasets to be
downloaded and placed in the project root directory.

## ACI-BENCH (Yim et al., 2023)

- **Download**: https://doi.org/10.6084/m9.figshare.22494601
- **Expected path**: `aci-bench/data/challenge_data_json/`
- **Files used**: `train.json` (contains transcript-note pairs)
- **187 transcripts** used in this study

## MTS-Dialog (Ben Abacha et al., 2023)

- **Download**: https://github.com/abachaa/MTS-Dialog
- **Expected path**: `MTS-Dialog/Main-Dataset/MTS-Dialog-TrainingSet.csv`
- **1,201 dialogue-note pairs** in the training set (1,200 used; 1
  excluded due to processing timeout)

## PriMock57 (Papadopoulos Korfiatis et al., 2022)

- **Download**: https://github.com/babylonhealth/primock57
- **Expected path**: `primock57/`
- **57 mock consultations**, each with separate Doctor.json and
  Patient.json files in day/consultation subdirectories

## Directory Structure

After downloading, your project root should look like:

```
project-root/
├── aci-bench/
│   └── data/
│       └── challenge_data_json/
│           └── train.json
├── MTS-Dialog/
│   └── Main-Dataset/
│       └── MTS-Dialog-TrainingSet.csv
├── primock57/
│   ├── day1/
│   │   ├── consultation01/
│   │   │   ├── Doctor.json
│   │   │   └── Patient.json
│   │   └── ...
│   └── ...
├── scripts/
│   └── ...
└── results/
    └── ...
```

## References

- Yim, W., et al. (2023). ACI-BENCH: a novel ambient clinical
  intelligence dataset for benchmarking automatic visit note generation.
  *Scientific Data*, 10, 586.
- Ben Abacha, A., et al. (2023). An empirical study of clinical note
  generation from doctor-patient encounters. *EACL 2023*.
- Papadopoulos Korfiatis, A., et al. (2022). PriMock57: A dataset of
  primary care mock consultations. *ACL 2022*.
