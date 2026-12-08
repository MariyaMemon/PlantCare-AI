import os

DATASET_PATH = r"/dataset/dataset/plantvillage dataset"

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("Dataset path does not exist!")

print("Dataset found successfully!")
print("Dataset location:", DATASET_PATH)

print("\nAvailable folders:")

for folder in os.listdir(DATASET_PATH):
    print(folder)