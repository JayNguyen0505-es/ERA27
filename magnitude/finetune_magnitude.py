"""Fine-tune a checkpoint on the first N local events; export held-out station tables."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from dl.magnet import gaussian_nll, scalar_matrix
from e2e_magnitudes import MagnitudeRun, reference_events, event_summary, STATION_COLUMNS
from e2e.pipeline import WaveformStore


class WindowCollector:
    """Capture the exact deployment windows without retaining held-out waveforms."""
    def __init__(self, predictor):
        self.predictor = predictor
        self.windows, self.distances = [], []
        self.cfg = predictor.cfg
        self.response_output = predictor.response_output
        self.output_for = predictor.output_for

    def station_window(self, stream, p_time):
        return self.predictor.station_window(stream, p_time)

    def predict(self, windows, distances):
        self.windows.extend(windows)
        self.distances.extend(distances)
        x = np.stack(windows)
        x = x-x.mean(axis=-1, keepdims=True)
        self.last_features = np.column_stack([np.log10(np.abs(x).max(axis=-1)+1e-12),
                                              np.log10(np.maximum(distances,.1))])
        return np.zeros(len(x)), np.zeros(len(x))


def freeze_model(model, mode):
    """Freeze encoder/LSTM and their running statistics; optionally train the last conv block."""
    if mode not in ('all-but-head','last-block'):
        raise ValueError('unknown freeze mode')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.head.parameters():
        parameter.requires_grad_(True)
    if mode == 'last-block':
        for parameter in model.encoder[-1].parameters():
            parameter.requires_grad_(True)
    model.eval()
    model.head.train()
    if mode == 'last-block':
        model.encoder[-1].train()


def train_head(predictor, windows, distances, labels, mode='all-but-head', epochs=5,
               batch_size=32, workers=2, lr=1e-4, seed=0):
    """Small-batch Gaussian NLL; retain the source scalar scaler unchanged."""
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    if not windows or epochs < 1 or batch_size < 1 or workers < 0 or lr <= 0:
        raise ValueError('invalid training data or options')
    torch.manual_seed(seed)
    x = np.stack(windows).astype(np.float64)
    x -= x.mean(axis=-1,keepdims=True)
    amp = np.log10(np.abs(x).max(axis=-1)+1e-12)
    x /= np.abs(x).max(axis=-1,keepdims=True)+1e-10
    scalars = predictor.scaler.transform(scalar_matrix(amp,np.log10(np.maximum(distances,.1)),
                                                      predictor.cfg.get('use_amplitude',True)))
    dataset = TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(scalars),
                            torch.tensor(labels,dtype=torch.float32))
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=True,num_workers=workers,
                        generator=torch.Generator().manual_seed(seed))
    freeze_model(predictor.model,mode)
    optimizer = torch.optim.Adam([p for p in predictor.model.parameters() if p.requires_grad],lr=lr)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for wave, scalar, y in loader:
            wave, scalar, y = [v.to(predictor.device) for v in (wave,scalar,y)]
            mu, lv = predictor.model(wave,scalar)
            loss = gaussian_nll(mu,lv,y)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.model.parameters(),5.)
            optimizer.step()
            total += loss.item()*len(y)
        history.append(dict(epoch=epoch+1,loss=total/len(dataset)))
    predictor.model.eval()
    return history


def main(argv=None):
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--checkpoint','--magnitude-model',dest='magnitude_model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--n',type=int,default=30)
    p.add_argument('--device',default='cpu')
    p.add_argument('--max-epochs',type=int,default=5)
    p.add_argument('--freeze',choices=['all-but-head','last-block'],default='all-but-head')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--p-source',choices=['analyst','theory'],default='analyst')
    p.add_argument('--max-dist-km',type=float,default=300)
    a = p.parse_args(argv)
    if a.n < 1 or a.max_epochs < 1 or a.batch_size < 1 or a.workers < 0 or a.lr <= 0:
        p.error('invalid training options')
    # MagnitudeRun workers controls inference device; training uses its own loader workers.
    opts = SimpleNamespace(**dict(vars(a),workers=1,loc_source='ref',auto_dir=None,max_events=None,no_ml=True))
    stations = pd.read_csv(a.run/'stations.csv')
    store = WaveformStore(a.run,stations.station)
    events = reference_events(opts,store.hours).sort_values(['time','event_id'])
    if len(events) <= a.n:
        p.error('N must leave held-out events')
    run = MagnitudeRun(opts,stations,events.depth_km.max())
    predictor = run.predictor
    collector = WindowCollector(predictor)
    run.predictor = collector
    labels = []
    for row in events.iloc[:a.n].to_dict('records'):
        before = len(collector.windows)
        run.event_rows(SimpleNamespace(**row))
        labels.extend([row['m_true']]*(len(collector.windows)-before))
    history = train_head(predictor,collector.windows,collector.distances,labels,a.freeze,
                         a.max_epochs,a.batch_size,a.workers,a.lr,a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    ck = torch.load(a.magnitude_model,map_location='cpu',weights_only=False)
    ck['state_dict'] = {k:v.cpu() for k,v in predictor.model.state_dict().items()}
    ck['finetune'] = dict(vars(a),train_event_ids=events.iloc[:a.n].event_id.tolist())
    torch.save(ck,a.out/'model.pt')
    predictor.model.to(a.device)
    run.predictor = predictor
    rows = [r for row in events.iloc[a.n:].to_dict('records') for r in run.event_rows(SimpleNamespace(**row))]
    table = pd.DataFrame(rows,columns=STATION_COLUMNS)
    table.to_csv(a.out/'station_magnitudes.csv',index=False)
    event_summary(table).to_csv(a.out/'events_summary.csv',index=False)
    pd.DataFrame(history).to_csv(a.out/'training_history.csv',index=False)
    manifest = events[['event_id','time']].copy()
    manifest['split'] = ['train']*a.n+['test']*(len(events)-a.n)
    manifest.to_csv(a.out/'split_manifest.csv',index=False)
    (a.out/'config.json').write_text(json.dumps(ck['finetune'],default=str,indent=2)+'\n')


if __name__ == '__main__':
    main()
