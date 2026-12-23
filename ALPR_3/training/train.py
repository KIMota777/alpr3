"""Обучение блока чтения российских номеров. Общие веса для всех позиций."""
from pathlib import Path
import numpy as np,torch,time,sys
from torch import nn
P=Path(__file__).resolve().parent
ABC='0123456789ABEKMHOPCTYX_'
def encode(labels):
    return torch.tensor([[ABC.index(c) for c in label.ljust(9,'_')] for label in labels])
class PlateHead(nn.Module):
    """Только для маски. Создание слоёв в исходном порядке сохраняет состояние
    генератора PyTorch перед перемешиванием и Dropout в LocalHead.
    Параметры этого временного объекта в оптимизатор не передаются.
    """
    def __init__(self):
        super().__init__()
        centers=[6,11,16,21,26,31,36,39,42]
        ind=torch.tensor(centers)[:,None]+torch.arange(-5,6)
        self.register_buffer('roi',ind.clamp(0,46).flatten())
        self.inp=nn.Sequential(nn.BatchNorm1d(512),nn.Linear(512,96,bias=False),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(.16))
        self.hidden=nn.Sequential(nn.Linear(1056,224,bias=False),nn.BatchNorm1d(224),nn.SiLU(),nn.Dropout(.2))
        self.out=nn.Linear(224,len(ABC))
        mask=torch.full((9,len(ABC)),-100.0)
        mask[[0,4,5],10:22]=0
        mask[[1,2,3,6,7,8],:10]=0
        mask[8,-1]=0
        self.register_buffer('mask',mask)
def score(out,truth):
    ok=out.argmax(2)==truth
    return (int(ok.all(dim=1).sum()),'err',(~ok).sum(dim=0).tolist())
