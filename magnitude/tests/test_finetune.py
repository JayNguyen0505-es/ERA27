import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dl.magnet import build_model
from finetune_magnitude import main, freeze_model, WindowCollector, train_head
from e2e.fake_fdsn import FakeFDSN
from e2e.fetch import run_fetch
from e2e.regions import get_region, velocity_model


class FinetuneTests(unittest.TestCase):
    def test_freeze(self):
        model=build_model(4,width=2,lstm=2)
        for mode in ('all-but-head','last-block'):
            freeze_model(model,mode)
            self.assertFalse(next(model.lstm.parameters()).requires_grad)
            self.assertFalse(model.encoder[0].training)
            self.assertTrue(next(model.head.parameters()).requires_grad)
            self.assertEqual(next(model.encoder[-1].parameters()).requires_grad,mode=='last-block')
        with self.assertRaises(ValueError):
            freeze_model(model,'bad')

    def test_synthetic_run(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            run,out=root/'run',root/'out'
            region=get_region('central_italy')
            start,end='2020-01-01T00:00:00','2020-01-01T01:00:00'
            fake=FakeFDSN(region,velocity_model(region),start,end,n_events=4,seed=0)
            run_fetch(region,start,end,run,n_stations=4,bands=['HH'],clients={'INGV':fake})
            model=build_model(4,width=2,lstm=2)
            checkpoint=root/'model.pt'
            torch.save(dict(config=dict(window=256,pre=100,physical_units=False,use_amplitude=True,
                arch=dict(width=2,lstm=2)),scaler_mean=np.zeros(4),scaler_std=np.ones(4),
                state_dict=model.state_dict()),checkpoint)
            main(['--run',str(run),'--checkpoint',str(checkpoint),'--out',str(out),
                  '--n','2','--max-epochs','1','--workers','0','--p-source','theory'])
            table=pd.read_csv(out/'station_magnitudes.csv')
            manifest=pd.read_csv(out/'split_manifest.csv')
            train=set(manifest.loc[manifest.split=='train','event_id'])
            self.assertFalse(train & set(table.event_id))
            self.assertEqual(table.event_id.nunique(),2)
            self.assertTrue(np.isfinite(table.m_pred).all())
            tuned=torch.load(out/'model.pt',weights_only=False)
            for key,value in model.state_dict().items():
                if not key.startswith('head.'):
                    torch.testing.assert_close(value,tuned['state_dict'][key])
            self.assertTrue(any(not torch.equal(v,tuned['state_dict'][k]) for k,v in model.state_dict().items() if k.startswith('head.')))
