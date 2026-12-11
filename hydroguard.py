# Cell 01
import os, json, warnings, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from IPython.display import display, Image, Markdown
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score
import sklearn, requests
SEED = 42
OUT = Path('hydroguard_results'); OUT.mkdir(exist_ok=True)
print('scikit-learn:', sklearn.__version__, '| pandas:', pd.__version__)

# Cell 02
DATA_MODE = 'real' #@param ['real','synthetic_test']
# Local path or leave blank to upload in Colab. For the FAO export, set the exact sensor name below after Cell 03.
DATA_PATH = '' #@param {type:'string'}
STATION_ID = '' #@param {type:'string'}
SENSOR_NAME = '' #@param {type:'string'}
DATE_COL = '' #@param {type:'string'}
VALUE_COL = '' #@param {type:'string'}
# Verify source metadata first. elevation_m is converted to depth-equivalent by negating; a datum must be stable.
VALUE_KIND = 'depth_m' #@param ['depth_m','elevation_m']
UNIT_TO_METERS = 1.0 #@param {type:'number'}
METADATA_CONFIRMED = False #@param {type:'boolean'}
# Change to True only after confirming sensor, units, datum and missing-value flags.
USE_NASA_POWER = False #@param {type:'boolean'}
LATITUDE = None  # replace with documented well latitude if climate is enabled
LONGITUDE = None # replace with documented well longitude
HORIZONS = [7, 14, 30]
SENTINELS = [-999, -9999, -999.0]  # edit using metadata; do not remove valid readings
MIN_OBS = 365
# Explicit local smoke-test override; not enabled in delivered notebook.
if os.environ.get('HYDROGUARD_SMOKE') == '1': DATA_MODE = 'synthetic_test'
print('Mode:', DATA_MODE)

# Cell 03
if DATA_MODE == 'synthetic_test':
    rng = np.random.default_rng(SEED)
    t = np.arange(1150)
    raw = pd.DataFrame({'date':pd.date_range('2020-01-01',periods=len(t)),
      'depth_m': 18 + .003*t + .9*np.sin(2*np.pi*t/365) + np.cumsum(rng.normal(0,.035,len(t))) + rng.normal(0,.05,len(t))})
    raw.loc[rng.choice(len(t),40,replace=False),'depth_m']=np.nan
    source_name='SYNTHETIC_SMOKE_TEST'; source_hash=None
else:
    if not DATA_PATH:
        from google.colab import files
        uploaded=files.upload()
        if len(uploaded)!=1: raise ValueError('Upload exactly one station file.')
        DATA_PATH=next(iter(uploaded))
    p=Path(DATA_PATH); source_name=p.name
    source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
    raw=pd.read_excel(p) if p.suffix.lower() in ['.xlsx','.xls'] else pd.read_csv(p, sep=None, engine='python', encoding='utf-8-sig')
raw.columns=raw.columns.astype(str).str.strip().str.lower()
print('Rows:',len(raw),'| Columns:',raw.columns.tolist())
for c in ['station_id','station_number','sensorname','source']:
    if c in raw: print(c,raw[c].value_counts(dropna=False).head(25).to_dict())
display(raw.head(8))

# Cell 04
d=raw.copy(); station_label=STATION_ID or source_name
if DATA_MODE=='real':
    if not METADATA_CONFIRMED: raise ValueError('Verify sensor/units/datum/flags, set METADATA_CONFIRMED=True in Cell 02, rerun 02–04.')
    if 'station_id' in d:
        ids=d.station_id.dropna().astype(str).unique()
        if len(ids)>1 and not STATION_ID: raise ValueError('Set STATION_ID to one of the IDs printed in Cell 03.')
        if STATION_ID: d=d[d.station_id.astype(str)==STATION_ID]
        else: station_label=ids[0] if len(ids) else source_name
    if 'sensorname' in d:
        if not SENSOR_NAME: raise ValueError('Set SENSOR_NAME to the exact verified groundwater sensor in Cell 02.')
        d=d[d.sensorname.astype(str)==SENSOR_NAME]
dc=DATE_COL.lower() or ('time_tag' if 'time_tag' in d else 'date')
vc=VALUE_COL.lower() or ('orig_value' if 'orig_value' in d else 'depth_m')
if dc not in d or vc not in d: raise ValueError(f'Choose DATE_COL/VALUE_COL from {d.columns.tolist()}')
# Source timestamp timezone/day convention must be checked before use. UTC conversion here is explicit.
dates=pd.to_datetime(d[dc],errors='coerce',utc=True).dt.tz_convert(None).dt.normalize()
vals=pd.to_numeric(d[vc],errors='coerce').replace(SENTINELS,np.nan).replace([np.inf,-np.inf],np.nan)
vals=vals*UNIT_TO_METERS*(-1 if VALUE_KIND=='elevation_m' else 1)
valid=pd.DataFrame({'date':dates,'depth_m':vals}).dropna(subset=['date'])
if valid.empty: raise ValueError('No valid dates after filtering; check column and station/sensor selection.')
y=valid.groupby('date').depth_m.median().sort_index().asfreq('D')
y=y.loc[y.first_valid_index():y.last_valid_index()] if y.notna().any() else y
if y.notna().sum()<MIN_OBS: raise ValueError(f'Only {y.notna().sum()} observed days; need at least {MIN_OBS}, preferably multiple years.')
print('Station:',station_label,'| Days:',len(y),'| Observed:',y.notna().sum(),'| Missing fraction:',round(y.isna().mean(),3))
print('Span:',y.index.min(),y.index.max()); display(y.describe())

# Cell 05
climate=pd.DataFrame(index=y.index)
if USE_NASA_POWER:
    if DATA_MODE!='real': raise ValueError('Disable NASA for synthetic tests.')
    if LATITUDE is None or LONGITUDE is None: raise ValueError('Set documented station coordinates.')
    params=dict(parameters='PRECTOTCORR,T2M',community='AG',latitude=LATITUDE,longitude=LONGITUDE,
        start=(y.index.min()-pd.Timedelta(days=70)).strftime('%Y%m%d'),end=y.index.max().strftime('%Y%m%d'),format='JSON',**{'time-standard':'UTC'})
    res=requests.get('https://power.larc.nasa.gov/api/temporal/daily/point',params=params,timeout=90); res.raise_for_status()
    c=pd.DataFrame(res.json()['properties']['parameter']).replace(-999,np.nan).astype(float)
    c.index=pd.to_datetime(c.index,format='%Y%m%d'); c=c.sort_index().asfreq('D').shift(2)
    climate=pd.DataFrame({'rain_7d':c.PRECTOTCORR.rolling(7,min_periods=7).sum(),
       'rain_30d':c.PRECTOTCORR.rolling(30,min_periods=30).sum(),
       'temp_7d':c.T2M.rolling(7,min_periods=7).mean()}).reindex(y.index)
    if climate.notna().sum().min()==0: raise ValueError('Climate request had no usable observations.')
print('Climate features:',climate.columns.tolist())

# Cell 06
fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True)
y.plot(ax=ax[0],color='#087e8b',lw=1,label='Observed daily median'); ax[0].set_ylabel('Depth equivalent (m)'); ax[0].legend()
y.isna().astype(int).plot(ax=ax[1],color='#cb6d35',lw=.8); ax[1].set_ylabel('Missing (1=yes)'); ax[1].set_xlabel('Date')
fig.suptitle(f'{DATA_MODE.upper()} | {station_label}'); fig.tight_layout(); plt.show()

# Cell 07
a,b=int(len(y)*.60),int(len(y)*.80)
cut1,cut2=y.index[a],y.index[b]
threshold=float(y.iloc[:a].quantile(.90))
print('Train ends:',cut1-pd.Timedelta(days=1),'| Calibration ends:',cut2-pd.Timedelta(days=1),'| Test ends:',y.index[-1]); print('Screening threshold:',threshold)

# Cell 08
SCENARIOS={'native':(0.,1),'block7_10pct':(.10,7),'block14_30pct':(.30,14)}
def mask_period(series,start,end,frac,block,seed):
    s=series.copy(); rng=np.random.default_rng(seed)
    ix=np.flatnonzero((s.index>=start)&(s.index<end)); obs=s.notna().to_numpy()
    target=int(np.ceil(obs[ix].sum()*frac)); hidden=0
    if not target or not len(ix): return s
    for pos in rng.permutation(ix):
        seg=np.arange(pos,min(pos+block,ix[-1]+1)); seg=seg[s.iloc[seg].notna().to_numpy()]
        if len(seg): s.iloc[seg]=np.nan; hidden+=len(seg)
        if hidden>=target: break
    return s
end=y.index[-1]+pd.Timedelta(days=1)
def scenario_series(name,seed):
    f,k=SCENARIOS[name]; s=mask_period(y,cut1,cut2,f,k,seed)
    return mask_period(s,cut2,end,f,k,seed+100)
for name in SCENARIOS:
    s=scenario_series(name,SEED)
    print(name,'extra test gaps:',int((y.notna()&s.isna()&(y.index>=cut2)).sum()))

# Cell 09
def features(s):
    x=pd.DataFrame(index=s.index); ff=s.ffill(limit=60)
    x['last_depth']=ff
    for lag in [1,3,7,14,30]: x[f'lag_{lag}']=ff.shift(lag)
    for w in [7,14,30]:
        x[f'mean_{w}']=ff.rolling(w,min_periods=2).mean()
        x[f'std_{w}']=ff.rolling(w,min_periods=2).std()
    x['change_7']=ff-ff.shift(7); x['change_30']=ff-ff.shift(30)
    day=s.index.dayofyear.to_numpy(); x['season_sin']=np.sin(2*np.pi*day/365.25); x['season_cos']=np.cos(2*np.pi*day/365.25)
    last=pd.Series(s.index,index=s.index).where(s.notna()).ffill()
    x['age_days']=(pd.Series(s.index,index=s.index)-last).dt.days
    x['missing_now']=s.isna().astype(int)
    for w in [7,14,30]: x[f'missing_frac_{w}']=s.isna().rolling(w,min_periods=1).mean()
    return x.join(climate)
full=features(y)
aware_cols=full.columns.tolist(); plain_cols=[c for c in aware_cols if c!='age_days' and not c.startswith('missing_')]
display(full.tail(3))

# Cell 10
def period_mask(h,period):
    idx=y.index; target_dates=idx+pd.Timedelta(days=h)
    if period=='train': return (idx<cut1)&(target_dates<cut1)
    if period=='cal': return (idx>=cut1)&(target_dates<cut2)
    return (idx>=cut2)&(target_dates<end)
def dataset(s,h,period):
    X=features(s); target=y.shift(-h)
    # target date must be observed, never imputed; initial 30 days excluded for history.
    keep=period_mask(h,period)&target.notna().to_numpy()&(np.arange(len(y))>=30)
    return X.loc[keep],target.loc[keep]
train_aug=[y]+[mask_period(y,y.index[0],cut1,f,k,SEED+j*31+i)
    for j,(f,k) in enumerate([(.10,7),(.30,14)]) for i in range(2)]
for h in HORIZONS:
    sizes=[len(dataset(y,h,p)[1]) for p in ['train','cal','test']]
    print(h,'days:',sizes)
    if min(sizes)<20 or sizes[0]<60: raise ValueError('Too few observed labels for this horizon; choose a longer station record.')

# Cell 11
def rf(): return make_pipeline(SimpleImputer(strategy='median',add_indicator=False),RandomForestRegressor(n_estimators=120,min_samples_leaf=5,max_features=.8,random_state=SEED,n_jobs=2))
models={}; fallback={}
for h in HORIZONS:
    X,t=dataset(y,h,'train'); fallback[h]=float(t.median())
    models[h]={
      'Ridge':(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10)),plain_cols),
      'RF standard':(rf(),plain_cols),
      'RF missing features':(rf(),aware_cols),
      'HydroGuard':(rf(),aware_cols)}
    for name,(m,cols) in models[h].items():
        if name=='HydroGuard':
            parts=[dataset(s,h,'train') for s in train_aug]; xx=pd.concat([p[0] for p in parts]); tt=pd.concat([p[1] for p in parts])
        else: xx,tt=X,t
        m.fit(xx[cols],tt)
    print('Fitted',h,'day models')
def predict(name,h,X):
    if name=='Persistence': return X.last_depth.fillna(fallback[h]).to_numpy()
    m,cols=models[h][name]; return m.predict(X[cols])
NAMES=['Persistence','Ridge','RF standard','RF missing features','HydroGuard']

# Cell 12
ALPHA=.10
records=[]; forecasts=[]
for scenario in SCENARIOS:
    ss=scenario_series(scenario,SEED+500)
    for h in HORIZONS:
        xc,tc=dataset(ss,h,'cal'); xt,tt=dataset(ss,h,'test')
        for name in NAMES:
            pc=predict(name,h,xc); pt=predict(name,h,xt)
            errors=np.sort(np.abs(tc.to_numpy()-pc)); rank=int(np.ceil((len(errors)+1)*(1-ALPHA)))
            q=float(errors[min(rank,len(errors))-1])
            lo,hi=pt-q,pt+q; actual=tt.to_numpy(); event=actual>=threshold; alert=pt>=threshold
            records.append(dict(mode=DATA_MODE,station=str(station_label),scenario=scenario,horizon=h,model=name,n=len(tt),
              mae=mean_absolute_error(actual,pt),rmse=np.sqrt(mean_squared_error(actual,pt)),r2=r2_score(actual,pt),
              coverage=np.mean((actual>=lo)&(actual<=hi)),width=2*q,events=int(event.sum()),alerts=int(alert.sum()),
              precision=precision_score(event,alert,zero_division=0) if alert.any() else np.nan,
              recall=recall_score(event,alert,zero_division=0) if event.any() else np.nan,
              f1=f1_score(event,alert,zero_division=0) if event.any() else np.nan))
            forecasts.append(pd.DataFrame({'mode':DATA_MODE,'station':str(station_label),'scenario':scenario,'horizon':h,'model':name,
                'issue_date':tt.index,'target_date':tt.index+pd.Timedelta(days=h),'observed':actual,'predicted':pt,'lower':lo,'upper':hi,
                'event':event,'alert':alert}))
metrics=pd.DataFrame(records); predictions=pd.concat(forecasts,ignore_index=True)
display(metrics.round(3))

# Cell 13
table=metrics.pivot(index=['scenario','horizon'],columns='model',values='mae')
table['HydroGuard gain vs persistence (%)']=100*(table['Persistence']-table['HydroGuard'])/table['Persistence'].replace(0,np.nan)
display(table.round(3))
base=metrics[metrics.scenario=='native'][['model','horizon','mae']].rename(columns={'mae':'native_mae'})
degradation=metrics.merge(base,on=['model','horizon']); degradation['extra_mae']=degradation.mae-degradation.native_mae
display(degradation.pivot_table(index=['scenario','horizon'],columns='model',values='extra_mae').round(3))
for h in HORIZONS:
    ax=metrics[metrics.horizon==h].pivot(index='scenario',columns='model',values='mae').plot.bar(figsize=(10,3.5),rot=0)
    ax.set_ylabel('MAE (m)'); ax.set_title(f'{DATA_MODE.upper()} | {h}-day forecast'); ax.legend(loc='upper left',bbox_to_anchor=(1,1)); plt.tight_layout(); plt.show()

# Cell 14
focus=predictions.query("scenario=='block14_30pct' and horizon==14 and model=='HydroGuard'").sort_values('target_date')
fig,ax=plt.subplots(figsize=(12,4)); dates=focus.target_date.to_numpy()
ax.plot(dates,focus.observed.to_numpy(),label='Observed',color='#183b56'); ax.plot(dates,focus.predicted.to_numpy(),label='Forecast',color='#0d9488')
ax.fill_between(dates,focus.lower.to_numpy(),focus.upper.to_numpy(),alpha=.2,color='#0d9488',label='Calibrated interval')
ax.axhline(threshold,ls='--',color='#c66c31',label='Training P90 screening threshold'); ax.set_ylabel('Depth equivalent (m)'); ax.legend(); ax.set_title(DATA_MODE.upper()+' | 14-day forecast'); fig.autofmt_xdate(); plt.tight_layout(); plt.show()
focus=focus.copy(); focus['screening_status']=np.select([focus.lower>=threshold,focus.upper<threshold],['above threshold across interval','below threshold across interval'],default='uncertain — verify')
display(focus[['issue_date','target_date','predicted','lower','upper','screening_status']].tail(10))

# Cell 15
Xtest,t=dataset(scenario_series('block14_30pct',SEED+500),14,'test'); m,cols=models[14]['HydroGuard']
imp=permutation_importance(m,Xtest[cols],t,scoring='neg_mean_absolute_error',n_repeats=5,random_state=SEED,n_jobs=1)
importance=pd.DataFrame({'feature':cols,'mae_increase':imp.importances_mean,'sd':imp.importances_std}).sort_values('mae_increase',ascending=False)
display(importance.head(12)); ax=importance.head(12).sort_values('mae_increase').plot.barh(x='feature',y='mae_increase',xerr='sd',legend=False,figsize=(8,5)); ax.set_xlabel('Increase in MAE after permutation (m)'); plt.tight_layout(); plt.show()

# Cell 16
related=pd.DataFrame([
 {'work':'Veness et al. (2022), Water Resources Research','method':'Local hydrological drought indexing using in-situ well sensors and conceptual modelling','relevance':'Regional foundation (three abstraction wells, Somaliland)','comparison':'This notebook tests direct forecasts under controlled input gaps; not a reproduction','url':'https://doi.org/10.1029/2022WR032165'},
 {'work':'Bridging gaps in sparse groundwater data (2025), Frontiers in Water','method':'ARIMA, MICE, RF, XGBoost, LSTM imputation','relevance':'Groundwater gap reconstruction','comparison':'We score future observed values, not reconstruction of missing targets','url':'https://www.frontiersin.org/journals/water/articles/10.3389/frwa.2025.1726853/full'},
 {'work':'Mind the gap (2026), forecasting-oriented digital twin','method':'Missingness-aware LSTM with irregular sampling and hydroclimatic inputs','relevance':'Directly overlapping missingness-aware forecasting','comparison':'Our pilot uses simple baselines, contiguous outage stress tests and calibrated screening intervals in Somalia; no novelty claim without deeper review','url':'https://www.sciencedirect.com/science/article/pii/S2352801X26000974'},
 {'work':'Never Train a Deep Learning Model on a Single Well? (2026), HESS','method':'Local versus global LSTM training strategies','relevance':'Cross-well generalization is not guaranteed','comparison':'One-well pilot; independent-well evaluation remains future work','url':'https://hess.copernicus.org/articles/30/2373/2026/index.html'},
 {'work':'HydroGuard (proposed, this notebook)','method':'Persistence/Ridge/RF versus outage-augmented RF; interval calibration','relevance':'Regional short-horizon reliability benchmark','comparison':'Results are computed in Cells 12–15, not published','url':'Not published'}])
with pd.option_context('display.max_colwidth',None): display(related)

# Cell 17
metrics.to_csv(OUT/'metrics.csv',index=False); predictions.to_csv(OUT/'forecasts.csv',index=False); related.to_csv(OUT/'related_work.csv',index=False); importance.to_csv(OUT/'importance.csv',index=False); focus.to_csv(OUT/'screening_examples.csv',index=False)
manifest=dict(mode=DATA_MODE,station=str(station_label),source=source_name,sha256=source_hash,value_kind=VALUE_KIND,unit_to_meters=UNIT_TO_METERS, sensor=SENSOR_NAME,threshold=threshold,train_cut=str(cut1),test_cut=str(cut2),seed=SEED,horizons=HORIZONS,climate=USE_NASA_POWER,observations=int(y.notna().sum()),sklearn=sklearn.__version__)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)); print('Saved:',[p.name for p in OUT.iterdir()]); print('Mode:',DATA_MODE,'— synthetic outputs are not research evidence.' if DATA_MODE!='real' else '— pilot, not operational validation.')

# Cell 18
fig,ax=plt.subplots(figsize=(13,7)); ax.set_xlim(0,13); ax.set_ylim(0,7); ax.axis('off'); fig.patch.set_facecolor('#f4f8fa')
ax.text(.45,6.55,'HYDROGUARD  /  RESEARCH WORKFLOW',fontsize=21,weight='bold',color='#17364c'); ax.text(.45,6.15,'Groundwater depth forecasting under contiguous sensor outages',fontsize=12,color='#47687a')
boxes=[(.5,4.55,'01  OBSERVE','FAO well time series\nOptional NASA climate'),(4.55,4.55,'02  AUDIT','Verify units and sensor\nDaily median; retain gaps'),(8.6,4.55,'03  SPLIT','Chronological train / cal / test\nPurge crossing target dates'),(8.6,2.65,'04  STRESS','7–14 day block outages\nKeep observed targets intact'),(4.55,2.65,'05  FORECAST','Persistence / Ridge / RF\nOutage-augmented RF'),(.5,2.65,'06  EVALUATE','MAE / RMSE / coverage\n7, 14 and 30 day horizons'),(.5,.75,'07  INTERPRET','Permutation importance\nThreshold screening'),(4.55,.75,'08  COMPARE','Prior studies + ablations\nReport limitations'),(8.6,.75,'09  EXPORT','Forecasts, metrics, manifest\nResearch prototype only')]
for i,(x0,y0,head,body) in enumerate(boxes):
    col='#087e8b' if i in [3,4,5] else '#26536b'; ax.add_patch(FancyBboxPatch((x0,y0),3.85,1.25,boxstyle='round,pad=.04,rounding_size=.13',facecolor='white',edgecolor=col,linewidth=1.5)); ax.text(x0+.18,y0+.93,head,fontsize=12,weight='bold',color=col); ax.text(x0+.18,y0+.24,body,fontsize=10,color='#17364c',linespacing=1.5)
for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8)]:
    x1,y1,*_=boxes[i]; x2,y2,*_=boxes[j]
    if y1==y2:
        start=(x1+3.87 if x2>x1 else x1-.02,y1+.62); stop=(x2-.03 if x2>x1 else x2+3.88,y2+.62)
    else: start=(x1+1.92,y1-.02); stop=(x2+1.92,y2+1.28)
    ax.annotate('',xy=stop,xytext=start,arrowprops=dict(arrowstyle='-|>',color='#087e8b',lw=1.8,mutation_scale=13))
ax.text(.5,.25,'No synthetic results in a research paper • No future input leakage • Field validation required',fontsize=10,color='#47687a'); fig.savefig(OUT/'workflow.png',dpi=180,bbox_inches='tight'); plt.show()
import shutil
archive=shutil.make_archive('hydroguard_outputs','zip',OUT)
print('Outputs archive:',archive)
