# config.py
DATASET_PATH = r"E:\Master\papers\repo for rel\relevagan-main\datasets"

DATASETS = {
    "ISCX-2014": f"{DATASET_PATH}/ISCX-2014",
    "CIC-2017": f"{DATASET_PATH}/CIC-2017",
    "CIC-2018": f"{DATASET_PATH}/CIC-2018"
}

# عدد epochs و batch size (تقدر تغير حسب قدرات جهازك)
EPOCHS = 3
BATCH_SIZE = 50
