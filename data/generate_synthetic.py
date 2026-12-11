import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
t = np.arange(1150)
raw = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=len(t)),
    'depth_m': 18 + .003*t + .9*np.sin(2*np.pi*t/365) + np.cumsum(rng.normal(0,.035,len(t))) + rng.normal(0,.05,len(t))})
raw.loc[rng.choice(len(t),40,replace=False),'depth_m'] = np.nan
raw.to_csv(Path(__file__).with_name('synthetic_groundwater.csv'), index=False)
