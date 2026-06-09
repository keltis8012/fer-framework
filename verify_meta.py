import sys
sys.path.insert(0, r'D:\Programming\pycharm\machine learning\experiments')
from lib.data import load_dataset

names = ['adult','covertype','higgs','cifar10','tiny_imagenet','celeba',
         'ag_news','imdb','sst2','ecg200','forda','etth1','weather']

print(f"{'Dataset':<16} {'modality':<13} n_classes  train_shape")
print("-" * 65)
for n in names:
    X_tr, y_tr, X_te, y_te, meta = load_dataset(n, small=True)
    mod = meta.get("modality", "?")
    nc = meta.get("n_classes", "?")
    shape = str(X_tr.shape)
    print(f"  {n:<14} {mod:<13} {str(nc):<10} {shape}")
print("\nDone.")
