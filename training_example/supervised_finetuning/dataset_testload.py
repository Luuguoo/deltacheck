from datasets import *
path = "/root/.cache/huggingface/hub/datasets--Dahoas--full-hh-rlhf/snapshots/75f72c304cfde536c03d1ecb0b63e564424338da/"
dataset = load_dataset(path)
print(dataset)
