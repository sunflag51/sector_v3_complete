from __future__ import annotations

import re
import unicodedata
from io import BytesIO
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

VERSION = '3.3.0'
HISTORY_YEARS = 6
CLOUD_WEEKS = 78
PRICE_TOL = .01  # comparison only; never rescale to force agreement
PATCH_TOL = .002
JUMP_FACTOR = 1.4
# Issuer disclosures: https://nextfunds.jp/news/2026/pd_260330a.html
KNOWN_SPLITS = {'1306.T': ('2026-04-01', 10), '1629.T': ('2026-04-01', 500)}
# Both ETFs traded on the NEW unit scale from the ex-date 2026-03-30.
# Actual JPX regular-session OHLC, normalized to the new unit scale.
# Volume is in units on the new scale, not number of board lots.
SPLIT_EX_DATE = pd.Timestamp('2026-03-30')
SPLIT_EFFECTIVE = pd.Timestamp('2026-04-01')
SPLIT_ANCHORS = {
 '1306.T': {'2026-03-27': (379.9,384.8,377.7,382.7,20778200),
            '2026-03-30': (370,376.4,367.4,376.4,7975490),
            '2026-03-31': (371.3,379.3,369.1,371.4,25178030),
            '2026-04-01': (383.5,389.2,381.3,389.2,19862090)},
 '1629.T': {'2026-03-27': (284.5,289,281.9,288.6,993000),
            '2026-03-30': (283,289.8,264.1,283.8,506020),
            '2026-03-31': (286.9,286.9,274.9,274.9,818280),
            '2026-04-01': (287,288.7,282.1,288.7,553490)},
}
SPLIT_SOURCE_URLS = {
 '2026-03-27':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000shm5-att/stq_20260327.pdf',
 '2026-03-30':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000smz1-att/stq_20260330.pdf',
 '2026-03-31':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000sqju-att/stq_20260331.pdf',
 '2026-04-01':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000swcd-att/stq_20260401.pdf',
}
JPX_SECOND_DATE = pd.Timestamp('2025-12-17')
JPX_SECOND_URL = 'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000cvpl-att/stq_20251217.pdf'
# JPX 1-172, regular session: preceding close = 33540 - 170.
JPX_SECOND = {'1632.T': (33310,33540,33130,33540,33370)}

# JPX 株式相場表 2025-10-24, p.1-172, 立会市場・普通取引 (not ToSTNeT).
# Actual exchange OHLC (morning open, max high, min low, afternoon close)
# and prior close derived from published net change. No NAV/estimated values.
# 1629 is intentionally excluded because of its later 500:1 split; no reported gap.
JPX_REFERENCE_DATE = pd.Timestamp('2025-10-24')
JPX_REFERENCE_URL = 'https://www.jpx.co.jp/markets/statistics-equities/daily/um3qrc0000028a0i-att/stq_20251024.pdf'
JPX_REFERENCE = {
 '1617.T': (40570,40590,40100,40100,40360),
 '1618.T': (25995,26100,25895,26010,25950),
 '1619.T': (39090,39180,38820,39180,38900),
 '1620.T': (30810,31000,30810,31000,30810),
 '1621.T': (27595,27600,27375,27375,27595),
 '1622.T': (34520,34690,34370,34670,34320),
 '1623.T': (38900,39690,38900,39690,38860),
 '1624.T': (76820,77420,76300,77420,76160),
 '1625.T': (47070,47100,46620,46950,46370),
 '1626.T': (44560,44790,44500,44700,44120),
 '1627.T': (10445,10445,10305,10305,10400),
 '1628.T': (20625,20665,20560,20560,20625),
 '1630.T': (36350,36350,35940,35940,36110),
 '1631.T': (24370,24570,24270,24370,24370),
 '1632.T': (31190,31190,30930,30990,31190),
 '1633.T': (48800,49650,48000,48090,48600),
}


US = {'XLB':'素材','XLC':'通信サービス','XLE':'エネルギー','XLF':'金融',
      'XLI':'資本財','XLK':'情報技術','XLP':'生活必需品','XLRE':'不動産',
      'XLU':'公益事業','XLV':'ヘルスケア','XLY':'一般消費財'}
JP = {f'{1617+i}.T': name for i,name in enumerate([
    '食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機',
    '鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス',
    '運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
CONFIG = {'日本株': (JP,'1306.T','TOPIX連動ETF（1306）','JPX','Asia/Tokyo','円'),
          '米国株': (US,'SPY','S&P 500連動ETF（SPY）','NYSE','America/New_York','ドル')}
COLS = ['Open','High','Low','Close','Volume']
DAILY = ['20日RSがプラス','20日RSが5日前より改善','終値が20日線以上','終値が50日線以上']
WEEKLY = ['確定週終値が30週線より上','30週線が4週前より上','直前12週高値を上抜け',
          '確定週終値が週足の雲より上','週出来高が直前10週平均の1.5倍以上']
PREFERRED = ['相対強さの改善','第2ステージの形','高値突破・追加確認','全18条件成立']
JPX_PAGE = 'https://www.jpx.co.jp/markets/statistics-equities/misc/01.html'


def finite(x):
    try: return bool(np.isfinite(float(x)))
    except (TypeError, ValueError): return False


def fmt(x, digits=2, suffix='', signed=False):
    return (f'{float(x):+,.{digits}f}' if signed else f'{float(x):,.{digits}f}')+suffix if finite(x) else 'データ不足'


def last(s):
    # Never silently reuse an old value when the current value is missing.
    return float(s.iloc[-1]) if len(s) and finite(s.iloc[-1]) else np.nan


def ret(s, n):
    a=s.iloc[-n-1:]
    if len(a)!=n+1 or a.isna().any() or not finite(a.iloc[0]) or a.iloc[0]<=0: return np.nan
    return float((a.iloc[-1]/a.iloc[0]-1)*100)


def normalize_ticker(value, market):
    t=unicodedata.normalize('NFKC',str(value)).strip().upper()
    if market=='日本株':
        t=t.removesuffix('.T')
        return t+'.T' if re.fullmatch(r'[0-9A-Z]{4}',t) and t[0].isdigit() else None
    return t.replace('.','-') if re.fullmatch(r'[A-Z][A-Z0-9-]*(?:\.[A-Z])?',t) and not t.endswith('.T') else None


@st.cache_data(ttl=900, show_spinner=False)
def market_schedule(calendar, timezone, today):
    end=pd.Timestamp(today)+pd.Timedelta(days=7)
    start=pd.Timestamp(today)-pd.DateOffset(years=HISTORY_YEARS)-pd.Timedelta(days=14)
    cal=mcal.get_calendar(calendar)
    schedule=cal.schedule(start_date=start.date(), end_date=end.date())
    schedule.index=pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    # Conservative buffer after exchange close for the data provider.
    if calendar=='JPX':
        current=schedule.index>=pd.Timestamp('2024-11-05')
        official=(schedule.index[current]+pd.Timedelta(hours=15,minutes=30)).tz_localize(timezone).tz_convert('UTC')
        schedule.loc[current,'market_close']=official
    return schedule


def clean_frame(frame, ticker):
    if frame is None or frame.empty: raise ValueError('価格データが空です')
    if isinstance(frame.columns,pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in frame.columns.get_level_values(level):
                frame=frame.xs(ticker,axis=1,level=level); break
        else: raise ValueError('銘柄列なし')
    if not set(COLS[:4]).issubset(frame.columns): raise ValueError('価格列が不足')
    x=frame.reindex(columns=COLS).apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    x.index=pd.DatetimeIndex(x.index).tz_localize(None).normalize()
    x=x.sort_index(); x=x.loc[~x.index.duplicated(keep='last')]
    x=x.loc[(x[COLS[:4]]>0).all(axis=1)]
    x=x.loc[(x.High>=x[['Open','Close','Low']].max(axis=1)) & (x.Low<=x[['Open','Close','High']].min(axis=1))]
    x['Volume']=x.Volume.where(x.Volume>=0)
    if x.empty: raise ValueError('有効な価格なし')
    return x


def jump_dates(close):
    """Heuristic scale-break alert; a genuine price move can also trigger it."""
    c=close.where(close>0).dropna()
    ratio=c/c.shift(1)
    near=c.index.to_series().diff().dt.days<=7
    return c.index[near & ((ratio>=JUMP_FACTOR)|(ratio<=1/JUMP_FACTOR))]


def price_jumps(frame):
    if frame.empty: return pd.DatetimeIndex([])
    j=jump_dates(frame.Close)
    # An erroneous intraday high/low can distort the cloud even if Close is normal.
    return j.union(frame.index[(frame.High/frame.Low>=JUMP_FACTOR).fillna(False)]).sort_values()


def safe_prices(frame):
    """Keep observed rows, but isolate the unverified older price regime.
    Never multiply by guessed split factors or bridge a suspicious break.
    """
    out=frame.copy(); j=price_jumps(frame)
    previous=frame.attrs.get('price_alert_dates',[])
    j=j.union(pd.DatetimeIndex(previous)).sort_values()
    if len(j):
        out.loc[out.index<=j[-1],COLS]=np.nan
    out.attrs['price_alert_dates']=[str(d.date()) for d in j]
    return out


def rs_unfiltered(asset, benchmark):
    a=pd.to_numeric(asset,errors='coerce'); b=pd.to_numeric(benchmark.reindex(a.index),errors='coerce')
    return (a.where(a>0)/b.where(b>0)).replace([np.inf,-np.inf],np.nan)


def rs_ratio(asset, benchmark):
    """One strict RS definition for rankings, conditions, charts and exports."""
    r=rs_unfiltered(asset,benchmark)
    j=jump_dates(r)
    if len(j): r.loc[:j[-1]]=np.nan
    return r


def cloud_window(w):
    return w.iloc[-78:-26] if len(w)>=78 else w.iloc[:0]


def split_anchor_audit(frame,ticker):
    """JPX reference ratios on the new unit scale. Adjusted prices differ
    from exchange prices by a common distribution adjustment near the event.
    No price or volume is filled here. Returns auditable numeric rows."""
    refs=SPLIT_ANCHORS.get(ticker,{})
    out=[]
    for date,values in refs.items():
        d=pd.Timestamp(date); ref=pd.Series(values[:4],index=COLS[:4],dtype=float)
        if d not in frame.index: continue
        v=frame.loc[d,COLS[:4]].astype(float); ratios=v/ref
        f=float(ratios.median()); spread=float((ratios/f-1).abs().max()) if finite(f) and f>0 else np.nan
        out.append({'日付':date,'取得終値':float(v.Close),'東証分割換算終値':float(ref.Close),'OHLC倍率':f,
                    'OHLC倍率最大誤差(%)':100*spread,'取得出来高':float(frame.loc[d,'Volume']),
                    '東証分割換算出来高':values[4]})
    return pd.DataFrame(out)


def normalize_known_split(frame,ticker,raw=None):
    """Use exact JPX OHLC on all four event days, including the actual ex-date.
    Require observed ratios to be uniform over OHLC and compatible with the
    disclosed split, not an estimated scaling. Never bridge other jumps.
    A dividend-adjustment factor is obtained from observed post-event OHLC,
    and independently checked against provider Adj Close/Close where present.
    No guessed factors and no blanket multiplication of the whole history.
    """
    if ticker not in SPLIT_ANCHORS or frame.empty or frame.index[-1]<SPLIT_EFFECTIVE:
        return frame,False,'公式分割照合対象外'
    a=split_anchor_audit(frame,ticker)
    if len(a)!=4: return frame,False,'公式照合4営業日不足'
    if not (a['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all(): return frame,False,'東証OHLCの形状不一致'
    f=float(a['OHLC倍率'].iloc[-1]); R=float(KNOWN_SPLITS[ticker][1]); factors=[1.,R,1/R]
    # Latest regime must be the actual new unit scale (with distributions).
    if not .80<=f<=1.02: return frame,False,'分割後の調整係数が想定範囲外'
    if raw is not None:
        d=SPLIT_EFFECTIVE
        if d not in raw.index or not {'Adj Close','Dividends','Stock Splits'}.issubset(raw.columns):
            return frame,False,'未調整価格・調整情報不足'
        row=raw.loc[d]; rf=float(row['Adj Close']/row.Close)
        ref=np.array(SPLIT_ANCHORS[ticker][str(d.date())][:4]); rv=row[COLS[:4]].to_numpy(dtype=float)
        if not (np.abs(rv/ref-1)<=PATCH_TOL).all() or not finite(rf) or abs(rf/f-1)>PATCH_TOL:
            return frame,False,'分割後の未調整OHLC・調整係数不一致'
        event=raw.loc['2026-03-27':'2026-04-01']
        if len(event)!=4 or event[['Dividends','Stock Splits']].isna().any().any() or (event.Dividends!=0).any():
            return frame,False,'分割周辺の配当情報が不明または配当あり'
        if not event['Stock Splits'].map(lambda v:v==0 or abs(v/R-1)<1e-6).all():
            return frame,False,'公式比率と異なる分割情報'
    # The two transition days can have distinct provider scale errors; 3/30
    # and 3/31 are corrected individually, never forced to one common factor.
    multipliers=[]
    for q in a['OHLC倍率']:
        matches=[k for k in factors if abs(q*k/f-1)<=PATCH_TOL]
        if len(matches)!=1: return frame,False,'公式分割比率では説明できない倍率'
        multipliers.append(matches[0])
    if multipliers[-1]!=1.: return frame,False,'分割後の価格尺度不一致'
    # Only modify earlier regime and the two documented transition sessions.
    if not any(k!=1 for k in multipliers):
        return frame,False,'公式4日OHLCと一致・倍率変更不要'
    if raw is None: return frame,False,'補正前の未調整価格情報なし（安全のため保留）'
    out=frame.copy(); out[COLS]=out[COLS].astype(float)
    masks=[out.index<SPLIT_EX_DATE,out.index==SPLIT_EX_DATE,out.index==pd.Timestamp('2026-03-31')]
    labels=['権利落ち前','3/30','3/31']; changes=[]
    for i,(mask,k) in enumerate(zip(masks,multipliers[:3])):
        if k==1: continue
        out.loc[mask,COLS[:4]]*=k
        # Volume is not necessarily adjusted in the same way as OHLC by Yahoo.
        # Only use a documented unit scale if it matches the official anchor.
        obs=float(a['取得出来高'].iloc[i]); expected=float(a['東証分割換算出来高'].iloc[i]); vm=[z for z in factors if finite(obs) and obs>0 and abs(obs*z/expected-1)<=PATCH_TOL]
        if i==0:
            # One volume anchor cannot prove six years of volume history.
            out.loc[mask,'Volume']=np.nan
        elif len(vm)==1: out.loc[mask,'Volume']*=vm[0]
        else: out.loc[mask,'Volume']=np.nan
        changes.append(f'{labels[i]} ×{k:g}')
    check=split_anchor_audit(out,ticker)
    if len(check)!=4 or not ((check['OHLC倍率']/f-1).abs()<=PATCH_TOL).all() or not (check['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all():
        return frame,False,'補正後の東証照合不一致'
    if len(price_jumps(out)) or not out.loc[out.index>=SPLIT_EFFECTIVE,COLS[:4]].equals(frame.loc[frame.index>=SPLIT_EFFECTIVE,COLS[:4]].astype(float)):
        return frame,False,'補正後も急変あり／最新側の価格変更'
    out.attrs['price_alert_dates']=[]
    return out,True,'東証4日OHLC・公式比率・分割後の未調整価格照合済み：'+'、'.join(changes)+'（過去の補正出来高は保留）'


def quality_score(raw, schedule, cutoff):
    days=schedule.index[schedule.index<=pd.Timestamp(cutoff)]
    x=safe_prices(align(raw,days)); w=weekly_bars(x,schedule,pd.Timestamp(cutoff))
    complete=w[COLS[:4]].notna().all(axis=1)
    window=cloud_window(complete)
    return (bool(len(x) and finite(last(x.Close))), bool(len(w) and finite(last(w.Close))),
            len(window)==52 and bool(window.all()), int(x.Close.tail(252).count()),
            int(window.sum()), -len(price_jumps(raw)), int(complete.sum()))


def missing_days(raw,schedule,cutoff):
    days=schedule.index[schedule.index<=pd.Timestamp(cutoff)]
    x=align(raw,days); w=weekly_bars(x,schedule,pd.Timestamp(cutoff))
    needed=cloud_window(w); weeks=needed.index[needed[COLS[:4]].isna().any(axis=1)].to_period('W-FRI')
    mask=x.index.isin(x.tail(252).index)|x.index.to_period('W-FRI').isin(weeks)
    return x.index[mask & x[COLS[:4]].isna().any(axis=1)]


def patch_daily(base, candidate, target):
    """Insert only observed missing rows. Require matching surrounding OHLC.
    Do not change any existing price or volume, nor fill with a previous close.
    """
    target=pd.Timestamp(target)
    if target in base.index or target not in candidate.index: return base,False,'対象日なし／既存足あり'
    q=candidate.loc[target,COLS[:4]].astype(float)
    if not np.isfinite(q).all() or not (q>0).all() or q.High<q[['Open','Close','Low']].max() or q.Low>q[['Open','Close','High']].min():
        return base,False,'対象日のOHLCが不正／不足'
    common=base.index.intersection(candidate.index)
    common=common[(common>=target-pd.Timedelta(days=14))&(common<=target+pd.Timedelta(days=14))]
    common=common[base.loc[common,COLS[:4]].notna().all(axis=1)&candidate.loc[common,COLS[:4]].notna().all(axis=1)]
    if len(common)<3 or not (common<target).any() or (target<base.index.max() and not (common>target).any()):
        return base,False,'前後の照合足不足'
    rel=(candidate.loc[common,COLS[:4]]/base.loc[common,COLS[:4]]-1).abs()
    if not (rel<=PATCH_TOL).all().all(): return base,False,'日足の前後OHLC不一致'
    out=pd.concat([base,candidate.loc[[target],COLS]]).sort_index(); out.attrs=dict(base.attrs)
    if len(price_jumps(out).difference(price_jumps(base))): return base,False,'補助足で新たな価格急変'
    return out,True,'前後OHLC照合済み'


def official_reference(ticker, target):
    target=pd.Timestamp(target)
    if target==JPX_REFERENCE_DATE and ticker in JPX_REFERENCE: return JPX_REFERENCE[ticker],JPX_REFERENCE_URL
    if target==JPX_SECOND_DATE and ticker in JPX_SECOND: return JPX_SECOND[ticker],JPX_SECOND_URL
    return None,None


def official_gap_patch(base, provider_raw, ticker, target, schedule):
    """Known 2025-10-24 gap only. Verify exchange previous close and a
    constant adjustment factor on both immediately adjacent market sessions.
    The app never manufactures an OHLC or assumes a missing day was a holiday.
    """
    target=pd.Timestamp(target)
    ref,_=official_reference(ticker,target)
    if ref is None or target in base.index:
        return base,False,'公式補助対象外／既存足あり'
    if target not in schedule.index or not {'Adj Close','Dividends','Stock Splits'}.issubset(provider_raw.columns):
        return base,False,'公式補助：取引日／調整情報不足'
    prev=schedule.index[schedule.index<target][-1:]; nxt=schedule.index[schedule.index>target][:1]
    if not len(prev) or not len(nxt): return base,False,'公式補助：前後営業日不足'
    ds=prev.append(nxt); raw=provider_raw.reindex(ds); adj=base.reindex(ds)
    if raw[COLS[:4]+['Adj Close','Dividends','Stock Splits']].isna().any().any() or adj[COLS[:4]].isna().any().any():
        return base,False,'公式補助：前後日足が不足'
    o,h,l,c,prev_c=ref
    if abs(raw.Close.iloc[0]/prev_c-1)>PATCH_TOL:
        return base,False,'公式補助：東証の前日終値と取得元が不一致'
    factor=raw['Adj Close']/raw.Close
    if (factor<=0).any() or factor.max()/factor.min()-1>1e-5 or (raw[['Dividends','Stock Splits']]!=0).any().any():
        return base,False,'公式補助：前後の調整係数が不連続／配当・分割あり'
    if not ((raw[COLS[:4]].mul(factor,axis=0)/adj[COLS[:4]]-1).abs()<=PATCH_TOL).all().all():
        return base,False,'公式補助：調整済みOHLCとの照合不一致'
    # When the missing day also exists in unadjusted data, independently
    # check its prices and factor. Do not overwrite an inconsistent record.
    if target in provider_raw.index:
        actual=provider_raw.loc[target]
        if not actual[COLS[:4]+['Adj Close','Dividends','Stock Splits']].notna().all() or abs((actual['Adj Close']/actual.Close)/factor.iloc[0]-1)>1e-5 or (actual[['Dividends','Stock Splits']]!=0).any():
            return base,False,'公式補助：対象日の調整情報が不一致'
        if not ((actual[COLS[:4]].astype(float)/pd.Series([o,h,l,c],index=COLS[:4])-1).abs()<=PATCH_TOL).all():
            return base,False,'公式補助：対象日の四本値が不一致'
    f=float(factor.median()); row=pd.DataFrame([[o*f,h*f,l*f,c*f,np.nan]],columns=COLS,index=[target])
    out=pd.concat([base,row]).sort_index(); out.attrs=dict(base.attrs)
    if len(price_jumps(out).difference(price_jumps(base))): return base,False,'公式補助：新たな価格急変'
    return out,True,'東証公式OHLC・前日終値・前後調整係数を照合（出来高は不明のまま）'


def raw_history(frame,ticker):
    """Keep un-dividend-adjusted prices and provider adjustment/action fields."""
    clean=clean_frame(frame,ticker)
    f=frame.copy(); f.index=pd.DatetimeIndex(f.index).tz_localize(None).normalize()
    f=f.loc[~f.index.duplicated(keep='last')]
    for col in ('Adj Close','Dividends','Stock Splits','Capital Gains'):
        if col in f: clean[col]=pd.to_numeric(f[col],errors='coerce').reindex(clean.index)
    return clean


def week_index(frame,schedule,asof):
    if frame is None or frame.empty: return pd.DataFrame()
    days=pd.Series(schedule.index,index=schedule.index).groupby(schedule.index.to_period('W-FRI')).last()
    days=days[days<=asof]
    wk=frame.copy(); wk.index=wk.index.to_period('W-FRI')
    if wk.index.has_duplicates: return pd.DataFrame()
    wk=wk.reindex(days.index); wk.index=pd.DatetimeIndex(days.values)
    return wk


def aggregate_observed(x):
    return pd.Series({'Open':x.Open.iloc[0],'High':x.High.max(),'Low':x.Low.min(),'Close':x.Close.iloc[-1]})


def raw_week_candidate(raw_daily, raw_week, observed, date, schedule):
    """Adjust direct weekly OHLC with a verified constant daily factor.
    Distribution/split weeks and factor changes are deliberately not repaired.
    """
    if raw_daily is None or raw_week is None or date not in raw_week.index: return None,'未調整データなし'
    if not {'Adj Close','Dividends','Stock Splits'}.issubset(raw_daily.columns) or not {'Dividends','Stock Splits'}.issubset(raw_week.columns):
        return None,'配当・分割情報なし'
    bar=raw_week.loc[date]; action_cols=['Dividends','Stock Splits']+(['Capital Gains'] if 'Capital Gains' in raw_week else [])
    if not bar[action_cols].notna().all() or (bar[action_cols]!=0).any(): return None,'配当・分割週は補助不可'
    week=date.to_period('W-FRI'); ds=schedule.index[schedule.index.to_period('W-FRI')==week]
    if not len(ds): return None,'予定取引日なし'
    # Need real daily observations on both sides of the week, and >=2 within it.
    before=schedule.index[schedule.index<ds[0]][-1:]; after=schedule.index[schedule.index>ds[-1]][:1]
    if not len(before) or not len(after): return None,'調整係数の前後確認不足'
    subset=raw_daily.reindex(before.append(ds).append(after)); inside=subset.reindex(ds).dropna(subset=COLS[:4]+['Adj Close'])
    factor=(subset['Adj Close']/subset.Close).replace([np.inf,-np.inf],np.nan)
    v=factor.dropna()
    if len(inside)<2 or not finite(factor.iloc[0]) or not finite(factor.iloc[-1]) or len(v)<4 or (v<=0).any() or v.max()/v.min()-1>1e-5:
        return None,'調整係数が不連続／確認不足'
    if (inside[['Dividends','Stock Splits']].fillna(1)!=0).any().any(): return None,'日足の配当・分割情報を確認できない'
    f=float(v.median())
    if observed is None: return None,'日足との照合なし'
    common=inside.index.intersection(observed[COLS[:4]].dropna().index)
    if len(common)<2 or not ((inside.loc[common,COLS[:4]]*f/observed.loc[common,COLS[:4]]-1).abs()<=PATCH_TOL).all().all():
        return None,'未調整日足と採用日足の価格尺度不一致'
    if not bar[COLS[:4]].notna().all(): return None,'未調整週足のOHLC不足'
    return bar[COLS[:4]].astype(float)*f,'一定の調整係数で変換'


def observed_week_ok(bar, observed, date,schedule):
    if observed is None: return True,'日足との部分照合なし'
    days=schedule.index[schedule.index.to_period('W-FRI')==date.to_period('W-FRI')]
    x=observed.reindex(days).dropna(subset=COLS[:4]);
    if x.empty: return False,'対象週の日足なし'
    if bar.High<x.High.max()*(1-PRICE_TOL) or bar.Low>x.Low.min()*(1+PRICE_TOL): return False,'観測日足の高安と矛盾'
    if days[0] in x.index and abs(bar.Open/x.loc[days[0],'Open']-1)>PRICE_TOL: return False,'始値不一致'
    if days[-1] in x.index and abs(bar.Close/x.loc[days[-1],'Close']-1)>PRICE_TOL: return False,'終値不一致'
    return True,f'対象週の観測日足{x.shape[0]}日と照合'


def verified_weekly_history(daily, native, schedule, asof, observed=None):
    """Local verification by calendar week; no volume or recent weekly repair.
    A mismatch in a remote distribution week must not automatically reject
    every otherwise verifiable historical week.
    """
    if native is None: return daily,0,'週足の直接取得なし'
    bundle=native if isinstance(native,dict) else {'adjusted':native}
    wk=week_index(bundle.get('adjusted'),schedule,asof)
    rw=week_index(bundle.get('raw_weekly'),schedule,asof)
    rd=bundle.get('raw_daily')
    if wk.empty and rw.empty: return daily,0,'直接週足の有効データなし'
    full_index=wk.index if not wk.empty else rw.index
    if len(full_index)<78: return daily,0,'直接週足の計算区間不足'
    target=full_index[-78:-26]
    d=daily.reindex(daily.index.union(target).sort_values())
    needed=target[d.loc[target,COLS[:4]].isna().any(axis=1)]
    if not len(needed): return daily,0,'直接週足による補助不要'
    # Never restore bars across an unverified price regime break.
    alerts=observed.attrs.get('price_alert_dates',[]) if observed is not None else []
    if alerts and target[0]<=pd.Timestamp(alerts[-1]): return daily,0,'価格急変区間を含むため週足補助保留'
    common=daily[COLS[:4]].dropna().index.intersection(wk[COLS[:4]].dropna().index) if not wk.empty else pd.DatetimeIndex([])
    rel=(wk.loc[common,COLS[:4]]/daily.loc[common,COLS[:4]]-1).abs() if len(common) else pd.DataFrame(columns=COLS[:4])
    good=rel.index[(rel<=PRICE_TOL).all(axis=1)]
    bad=rel.index.difference(good)
    details=''
    if len(bad):
        worst=rel.stack().sort_values(ascending=False).head(3)
        details='；OHLC不一致例 '+ '、'.join(f'{dt.date()} {col} {v*100:.2f}%' for (dt,col),v in worst.items())
    # For unadjusted-week path validate local raw weeks against daily-derived raw bars.
    raw_base=weekly_bars(align(rd,schedule.index[schedule.index<=asof]),schedule,asof) if rd is not None and not rd.empty else pd.DataFrame()
    raw_common=raw_base[COLS[:4]].dropna().index.intersection(rw[COLS[:4]].dropna().index) if not raw_base.empty and not rw.empty else pd.DatetimeIndex([])
    raw_rel=(rw.loc[raw_common,COLS[:4]]/raw_base.loc[raw_common,COLS[:4]]-1).abs() if len(raw_common) else pd.DataFrame(columns=COLS[:4])
    raw_good=raw_rel.index[(raw_rel<=PRICE_TOL).all(axis=1)]
    used=[]; rejected=[]
    def local_ok(good_dates,bad_dates,date):
        def near(z):
            z=pd.DatetimeIndex(z)
            return z[(z>=date-pd.Timedelta(weeks=8))&(z<=date+pd.Timedelta(weeks=8))]
        n=near(good_dates); b=near(bad_dates)
        # Require two verified weeks on each side, and no unexplained local mismatch.
        return len(n[n<date])>=2 and len(n[n>date])>=2 and len(b)==0
    for date in needed:
        bar=None; reason='直接週足の近傍OHLC照合不足／不一致'
        if local_ok(raw_good,raw_rel.index.difference(raw_good),date):
            bar,reason=raw_week_candidate(rd,rw,observed,date,schedule)
            if bar is not None: reason='未調整週足＋'+reason
        # Prefer raw+verified factors. Adjusted path requires no action metadata
        # warning on target week and verified overlap. Plain test/legacy inputs
        # without observed days may use strict full overlap only.
        if bar is None and date in wk.index and wk.loc[date,COLS[:4]].notna().all():
            actions=[k for k in ['Dividends','Stock Splits','Capital Gains'] if k in wk]
            no_action=bool(actions) and bool(wk.loc[date,actions].notna().all()) and bool((wk.loc[date,actions]==0).all())
            strict=len(common)>=12 and len(bad)==0
            if (observed is None and strict) or (no_action and local_ok(good,bad,date)):
                # Adjusted weekly is only safe when daily adjustment is known
                # constant across this week; use raw daily factors to confirm.
                if observed is None: bar=wk.loc[date,COLS[:4]]; reason='全照合週一致'
                elif rd is not None:
                    # Verify actual raw-to-adjusted conversion and compare
                    # with provider adjusted OHLC; never force-scale mismatch.
                    candidate,why=raw_week_candidate(rd,rw,observed,date,schedule)
                    if candidate is not None and ((wk.loc[date,COLS[:4]]/candidate-1).abs()<=PRICE_TOL).all():
                        bar=wk.loc[date,COLS[:4]]; reason='近傍OHLC・調整係数一致'
                    else: reason=why
        if bar is not None:
            ok,note=observed_week_ok(bar,observed,date,schedule)
            if ok:
                d.loc[date,COLS[:4]]=bar; d.loc[date,'Volume']=np.nan; used.append(f'{date.date()} {reason}・{note}'); continue
            reason=note
        rejected.append(f'{date.date()} {reason}')
    if not used: return daily,0,'直接週足の補助不可：'+'／'.join(rejected)+details
    full_index=full_index[full_index>=d.index.min()]; d=d.reindex(full_index)
    return d,len(used),'補助 '+ '／'.join(used)+('；未復旧 '+ '／'.join(rejected) if rejected else '')+details+'；出来高補完なし'


@st.cache_data(ttl=1800,show_spinner=False)
def download_prices(tickers, cutoff, schedule):
    data={}; errors={}; diagnostics={}; native_weeks={}
    cutoff=pd.Timestamp(cutoff); end=(cutoff+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    start=(cutoff-pd.DateOffset(years=HISTORY_YEARS)).strftime('%Y-%m-%d')
    for offset in range(0,len(tickers),25):
        batch=list(tickers[offset:offset+25]); raw=None
        try:
            raw=yf.download(batch,start=start,end=end,interval='1d',auto_adjust=True,repair=False,
                            group_by='ticker',progress=False,threads=4,timeout=20)
        except Exception: pass
        for t in batch:
            x=None; notes=[]; source='一括・日付指定'; tried=False; patched=[]; failed=[]; initial_jumps=[]; before_split=None; split_note='対象外'; split_raw=None
            try:
                if len(batch)>1 and raw is not None and not isinstance(raw.columns,pd.MultiIndex): raise ValueError('一括取得の銘柄別列が不足')
                x=clean_frame(raw,t).loc[:cutoff]
                if x.empty: raise ValueError('確定足なし')
                score=quality_score(x,schedule,cutoff); initial_jumps=list(price_jumps(x))
            except Exception as e: notes.append('一括取得: '+str(e)); x=None; score=None
            obj=yf.Ticker(t)
            if t in KNOWN_SPLITS and x is not None and cutoff>=SPLIT_EFFECTIVE:
                before_split=x.copy()
                try:
                    split_raw=raw_history(obj.history(start='2026-03-20',end='2026-04-10',interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t).loc[:cutoff]
                except Exception as e: notes.append('分割照合用未調整価格: '+str(e))
            needs=lambda: score is None or not all(score[:3]) or score[3]<252 or bool(len(price_jumps(x)))
            if needs():
                tried=True
                for opts,method in [({'start':start,'end':end},'個別・日付指定 repair=True'),({'period':'max'},'個別・最大期間 repair=True'),({'start':start,'end':end},'個別・日付指定 repair=False')]:
                    if not needs(): break
                    try:
                        y=clean_frame(obj.history(**opts,interval='1d',auto_adjust=True,repair=method.endswith('True'),actions=True,timeout=20),t).loc[start:cutoff]
                        if y.empty: raise ValueError('確定足なし')
                        if t in KNOWN_SPLITS and cutoff>=SPLIT_EFFECTIVE:
                            if before_split is None: before_split=y.copy()
                            y2,ok,why=normalize_known_split(y,t,split_raw)
                            # A clean provider repair may be adopted only with matching JPX anchor scales.
                            if ok: y=y2; notes.append(method+' '+why)
                            audit=split_anchor_audit(y,t)
                            if len(audit)!=4 or not (audit['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all() or not .80<=audit['OHLC倍率'].iloc[-1]<=1.02 or not ((audit['OHLC倍率']/audit['OHLC倍率'].iloc[-1]-1).abs()<=PATCH_TOL).all():
                                notes.append(method+'：東証分割価格照合不一致／不足'); continue
                        sy=quality_score(y,schedule,cutoff)
                        # A provider revision may change history, but not the latest
                        # price scale. Use one whole response; never splice corrections.
                        common=x.index.intersection(y.index)[-10:] if x is not None else pd.DatetimeIndex([])
                        if len(common)>=3 and not ((y.loc[common,'Close']/x.loc[common,'Close']-1).abs()<=PRICE_TOL).all():
                            notes.append(method+'：直近終値の尺度不一致（採用せず）'); continue
                        if score is None or sy>score: x,score,source=y,sy,method
                    except Exception as e: notes.append(method+': '+str(e))
            if t in KNOWN_SPLITS and x is not None and cutoff>=SPLIT_EFFECTIVE:
                if before_split is None: before_split=x.copy()
                fixed,ok,split_note=normalize_known_split(x,t,split_raw)
                if ok and quality_score(fixed,schedule,cutoff)>quality_score(x,schedule,cutoff):
                    x=fixed; source+='＋東証分割尺度補正'
                # Even a continuous provider series must agree with actual JPX prices.
                audit=split_anchor_audit(x,t)
                pass_anchor=(len(audit)==4 and (audit['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all() and .80<=audit['OHLC倍率'].iloc[-1]<=1.02 and ((audit['OHLC倍率']/audit['OHLC倍率'].iloc[-1]-1).abs()<=PATCH_TOL).all())
                if pass_anchor and not len(price_jumps(x)):
                    split_note=('東証4日OHLC照合済み（提供元価格／補正後）' if not ok else split_note)
                else:
                    x.attrs['price_alert_dates']=[str(SPLIT_EFFECTIVE.date())]
                    split_note='保留：'+split_note
            if x is None: errors[t]='／'.join(notes) or '価格データなし'; diagnostics[t]={'取得方式':'取得失敗','取得時の注記':errors[t]}; continue
            # Bounded focused recovery, first for recent missing sessions, then cloud inputs.
            gaps=missing_days(x,schedule,cutoff)
            for target in gaps[::-1][:6]:
                tried=True; done=False; reason='対象日未取得'
                for repair in (False,True):
                    try:
                        y=clean_frame(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=True,repair=repair,actions=True,timeout=20),t).loc[:cutoff]
                        x,done,reason=patch_daily(x,y,target)
                        if done: patched.append(f'{target.date()} (repair={repair})'); break
                    except Exception as e: reason=str(e)
                if not done:
                    try:
                        rr=raw_history(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t)
                        if 'Adj Close' in rr:
                            z=rr[COLS].copy(); z[COLS[:4]]=rr[COLS[:4]].mul(rr['Adj Close']/rr.Close,axis=0)
                            x,done,reason=patch_daily(x,z,target)
                            if done: patched.append(f'{target.date()} 未調整日足＋調整係数（照合済み）')
                    except Exception as e: reason='未調整日足：'+str(e)
                if not done and official_reference(t,target)[0] is not None:
                    try:
                        rr=raw_history(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t)
                        x,done,reason=official_gap_patch(x,rr,t,target,schedule)
                        if done: patched.append(f'{target.date()} JPX公式OHLC（照合済み）')
                    except Exception as e: reason='公式補助：'+str(e)
                if not done: failed.append(f'{target.date()} {reason}')
            score=quality_score(x,schedule,cutoff); data[t]=x
            split_before=[]; split_after=[]; split_plot=[]
            if before_split is not None:
                split_before=split_anchor_audit(before_split,t).to_dict('records'); split_after=split_anchor_audit(x,t).to_dict('records')
                pp=pd.concat([before_split.Close.rename('修復前'),x.Close.rename('採用後')],axis=1).loc['2026-03-16':'2026-04-17']
                split_plot=[{'日付':str(dt.date()),'修復前':float(r['修復前']),'採用後':float(r['採用後'])} for dt,r in pp.iterrows()]
                x.attrs['split_audit_before']=split_before; x.attrs['split_audit_after']=split_after; x.attrs['split_plot']=split_plot

            diagnostics[t]={'取得方式':source,'個別再取得実施':tried,'取得時の注記':'／'.join(notes) or 'なし',
              '初回価格急変日':'、'.join(str(d.date()) for d in initial_jumps) or 'なし',
              'カレンダー外日足数':int((~x.index.isin(schedule.index)).sum()),'カレンダー外日足日（最大5）':'、'.join(x.index[~x.index.isin(schedule.index)][-5:].strftime('%Y-%m-%d')) or 'なし',
              '欠損日限定復旧本数':len(patched),'欠損日限定復旧詳細':'、'.join(patched) or 'なし',
              '欠損日限定未復旧':'／'.join(failed) or 'なし','欠損日再取得上限':'1銘柄6日・各2方式＋対象日の東証公式補助',
              '東証公式補助本数':sum('JPX公式' in q for q in patched),'東証公式補助出典':' ／ '.join([u for dt,u in [(JPX_REFERENCE_DATE,JPX_REFERENCE_URL),(JPX_SECOND_DATE,JPX_SECOND_URL)] if official_reference(t,dt)[0] is not None]) or '対象外',
              '公式分割情報':f'{KNOWN_SPLITS[t][0]} 効力発生・1対{KNOWN_SPLITS[t][1]}（権利落ち3/30）' if t in KNOWN_SPLITS else '個別の公式情報は未確認'}
            diagnostics[t]['分割照合・修復結果']=split_note
            diagnostics[t]['分割前後公式照合本数']=len(split_after)
            diagnostics[t]['分割前後補正前倍率']='、'.join(f'{r["日付"]} {r["OHLC倍率"]:.6g}' for r in split_before) or '対象外／未取得'
            diagnostics[t]['分割前後採用後倍率']='、'.join(f'{r["日付"]} {r["OHLC倍率"]:.6g}' for r in split_after) or '対象外／未取得'
            if not score[2]:
                bundle={}
                for key,interval,adjusted in [('adjusted','1wk',True),('raw_weekly','1wk',False),('raw_daily','1d',False)]:
                    try:
                        q=obj.history(start=start,end=end,interval=interval,auto_adjust=adjusted,repair=False,actions=True,timeout=20)
                        bundle[key]=raw_history(q,t).loc[:cutoff]
                    except Exception as e: notes.append(key+'取得: '+str(e))
                if bundle: native_weeks[t]=bundle
                diagnostics[t]['直接週足取得']='／'.join(bundle) or '取得失敗'
            else: diagnostics[t]['直接週足取得']='不要'
            diagnostics[t]['取得時の注記']='／'.join(notes) or 'なし'
    return data,errors,diagnostics,native_weeks


def align(raw,sessions):
    if raw is None or raw.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    return raw.reindex(sessions[sessions>=raw.index[0]])


def indicators(df):
    x=df.copy(); c,h,l,v=x.Close,x.High,x.Low,x.Volume
    for n in (20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    prev=c.shift(1)
    tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1).where(c.notna())
    x['ATR14']=tr.rolling(14).mean()
    span=h-l
    clv=((2*c-h-l)/span.replace(0,np.nan)).clip(-1,1).where(span!=0,0).where(c.notna())
    vol=v.where(c.notna()); avg=vol.rolling(20).mean().replace(0,np.nan)
    direction=np.sign(c.diff()); signed=direction*vol; pressure=clv*vol
    x['CMF20']=pressure.rolling(20).sum()/vol.rolling(20).sum().replace(0,np.nan)
    x['OBV']=signed.fillna(0).cumsum().where(signed.notna())
    x['ADL']=pressure.fillna(0).cumsum().where(pressure.notna())
    x['OBV20_change']=signed.rolling(20).sum()/avg
    x['ADL20_change']=pressure.rolling(20).sum()/avg
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    x['雲A']=((mid(9)+mid(26))/2).shift(26); x['雲B']=mid(52).shift(26)
    x['雲上']=x[['雲A','雲B']].max(axis=1,skipna=False); x['雲下']=x[['雲A','雲B']].min(axis=1,skipna=False)
    return x


def weekly_bars(df,schedule,asof):
    if df.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    # Weekly index uses the real last scheduled session, not an artificial Friday.
    weeks=pd.Series(schedule.index,index=schedule.index).groupby(schedule.index.to_period('W-FRI'))
    records=[]; dates=[]
    for _,group in weeks:
        days=pd.DatetimeIndex(group.values); end=days[-1]
        if end>asof or days[0]<df.index[0]: continue
        x=df.reindex(days)
        if x[COLS[:4]].isna().any().any(): row={c:np.nan for c in COLS}
        else: row={'Open':x.Open.iloc[0],'High':x.High.max(),'Low':x.Low.min(),'Close':x.Close.iloc[-1],
                   'Volume':x.Volume.sum(min_count=len(days))}
        dates.append(end); records.append(row)
    return pd.DataFrame(records,index=pd.DatetimeIndex(dates),columns=COLS,dtype=float)


def history_diagnostics(raw,w,asof):
    complete=w[COLS[:4]].notna().all(axis=1)
    window=complete.iloc[-78:-26] if len(complete)>=78 else complete.iloc[:0]
    missing=window.index[~window].strftime('%Y-%m-%d').tolist()
    if len(w)<CLOUD_WEEKS: reason=f'週足期間不足（{len(w)}/78本）'
    elif not bool(window.all()): reason=f'雲計算区間の欠損週 {len(missing)}本'
    else: reason='雲計算に必要な52週あり'
    gaps=raw.index[raw[COLS[:4]].isna().any(axis=1)]
    abnormal=price_jumps(raw)[-5:]
    return {'日足開始日':str(raw.index[0].date()) if len(raw) else 'なし',
            '日足有効本数':int(raw.Close.count()),'直近252日欠損数':int(raw.Close.tail(252).isna().sum()),
            '週足予定本数':len(w),'週足有効本数':int(complete.sum()),'週足雲計算区間有効本数':int(window.sum()),
            '週足雲診断':reason,'雲計算区間欠損週': '、'.join(missing) or 'なし',
            '直近欠損日（最大10）':'、'.join(gaps[-10:].strftime('%Y-%m-%d')) or 'なし',
            '価格急変要確認（倍率1.4以上・最大5日）':'、'.join(abnormal.strftime('%Y-%m-%d')) or 'なし'}


def compare(a,b,op='>'):
    if not (finite(a) and finite(b)): return None
    return bool(a>=b if op=='>=' else a>b)


def cloud_label(c,top,bottom):
    if not all(map(finite,[c,top,bottom])): return 'データ不足'
    return '雲の上' if c>top else '雲の下' if c<bottom else '雲の中'


def evaluate(raw,market_df,schedule,asof,sector_df=None,native_week=None):
    original=raw; raw=safe_prices(raw); market_df=safe_prices(market_df)
    if sector_df is not None: sector_df=safe_prices(sector_df)
    x=indicators(raw); base_w=weekly_bars(raw,schedule,asof)
    w,used,weekly_note=verified_weekly_history(base_w,native_week,schedule,asof,observed=raw if isinstance(native_week,dict) or raw.attrs.get("price_alert_dates") else None)
    # Only use verified supplementary bars for the shifted cloud. Other weekly
    # conditions continue to use the daily-derived confirmed bars.
    wi=indicators(w); w_calc=w; w=base_w
    ratio=rs_ratio(x.Close,market_df.Close)
    rs5,rs20,rs60=[ret(ratio,n) for n in (5,20,60)]
    accel=rs20-ret(ratio.iloc[:-5],20)
    c,ma20,ma50,atr=map(last,[x.Close,x.MA20,x.MA50,x.ATR14])
    top,bottom=last(x['雲上']),last(x['雲下']); cloud=cloud_label(c,top,bottom)
    distance=(top-c)/atr if cloud=='雲の下' and finite(atr) and atr>0 else (0.0 if cloud=='雲の中' else ((c-top)/atr if cloud=='雲の上' and finite(atr) and atr>0 else np.nan))
    wc=last(w.Close); wma=w.Close.rolling(30).mean(); wm=last(wma); wd=last(wma.diff(4)); wh=last(w.High.shift(1).rolling(12).max())
    wt,wb=last(wi['雲上']),last(wi['雲下']); prior=last(w.Volume.shift(1).rolling(10).mean()); wv=last(w.Volume)
    vr=wv/prior if finite(prior) and prior>0 and finite(wv) else np.nan
    dc=[(rs20,0,'>'),(accel,0,'>'),(c,ma20,'>='),(c,ma50,'>=')]
    wc_pairs=[(wc,wm,'>'),(wd,0,'>'),(wc,wh,'>'),(wc,wt,'>'),(vr,1.5,'>=')]
    checks=[compare(*a) for a in dc]; week_checks=[compare(*a) for a in wc_pairs]
    stage=all(q is True for q in week_checks)
    n=sum(q is True for q in checks); sn=sum(q is True for q in week_checks)
    r20=ret(x.Close,20); mr20=ret(market_df.Close.reindex(x.index),20)
    rs_sector=ret(rs_ratio(x.Close,sector_df.Close),20) if sector_df is not None else np.nan
    valid_dates=original.Close.dropna().index
    data_date=str(valid_dates[-1].date()) if len(valid_dates) else 'なし'
    # Same rules for both markets. Each indicator enforces its own history;
    # the latest daily close must match the common date, never forward-fill.
    enough=bool(len(x) and x.index[-1]==asof and finite(c) and finite(last(market_df.Close.reindex(x.index))))
    if sector_df is not None: enough=enough and finite(last(sector_df.Close.reindex(x.index)))
    if not enough: state='データ不足・比較対象外'
    elif sector_df is not None:
        if stage and cloud=='雲の上': state='第2ステージ初期・確認候補'
        elif rs_sector>0 and rs20>0 and c>=ma20: state='個別株の改善初期'
        elif rs_sector>0: state='セクター内で相対的に強い'
        else: state='候補条件不足'
    elif stage: state='第2ステージ初期・週足確認'
    elif n>=3: state='改善初期候補'
    elif r20>mr20: state='市場より底堅い・上昇未確認'
    else: state='改善条件不足'
    row={'状態':state,'旧日足成立数':f'{n}/4（不足{checks.count(None)}）','旧週足成立数':f'{sn}/5（不足{week_checks.count(None)}）',
         '5日RS(%)':rs5 if enough else np.nan,'20日RS(%)':rs20 if enough else np.nan,'60日RS(%)':rs60 if enough else np.nan,
         '20日RSの5日改善(ポイント)':accel if enough else np.nan,'20日株価(%)':r20,'市場20日(%)':mr20,
         '市場との差(ポイント)':r20-mr20,'終値':c,'20日線':ma20,'50日線':ma50,'200日線':last(x.MA200),
         '週終値':wc,'30週線':wm,'30週線4週変化':wd,'上抜け基準':wh,'週出来高比':vr,
         '週足雲上限':wt,'週足雲下限':wb,'週足雲':cloud_label(wc,wt,wb),'日足雲状況':cloud,'雲までATR':distance,
         'CMF20':last(x.CMF20),'CMF20の5日変化':last(x.CMF20.diff(5)),
         'OBV20変化':last(x.OBV20_change),'OBV20の5日変化':last(x.OBV20_change.diff(5)),
         'A/D20変化':last(x.ADL20_change),'A/D20の5日変化':last(x.ADL20_change.diff(5)),
         '252日高値から(%)':last((x.Close/x.Close.rolling(252).max()-1)*100),
         '20日平均売買代金（概算）':last((x.Close*x.Volume).rolling(20).mean()),
         '20日対セクターRS(%)':rs_sector if enough else np.nan,'データ最終日':data_date,
         '確定週最終日':str(w.index[-1].date()) if len(w) else 'なし'}
    attach_v3(row,x,w,market_df,schedule,enough)
    row.update(history_diagnostics(original,w_calc,asof))
    row.update({'価格品質・銘柄': '要確認・急変以前を除外' if raw.attrs.get('price_alert_dates') else '大幅急変なし（検査範囲内）',
                '銘柄価格急変日':'、'.join(raw.attrs.get('price_alert_dates',[])[-5:]) or 'なし',
                '市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし',
                '所属セクター価格急変日':'、'.join(sector_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし' if sector_df is not None else '対象外',
                'RS比率急変日':'、'.join(jump_dates(rs_unfiltered(x.Close,market_df.Close))[-5:].strftime('%Y-%m-%d')) or 'なし',
                'RS直近252日有効本数':int(ratio.tail(252).count()),
                'RS最終有効日':str(ratio.dropna().index[-1].date()) if ratio.notna().any() else 'なし',
                'RS20日検算差':rs20-((1+r20/100)/(1+mr20/100)-1)*100 if all(map(finite,[rs20,r20,mr20])) and mr20>-100 else np.nan})
    row.update({'日足由来の週足有効本数':int(w.Close.count()),'補助前の雲診断':history_diagnostics(raw,w,asof)['週足雲診断'],'直接週足補助本数':used,'直接週足照合':weekly_note if native_week is not None else '直接週足の補助なし', '基準日一致':data_date==str(asof.date())})
    if sector_df is None: row['20日対セクターRS(%)']=np.nan; row['対セクターRSの適用']='対象外（ETF自身）'
    else: row['対セクターRSの適用']='個別株' 
    if used:
        w=w.copy(); w['補助雲A']=wi['雲A'].reindex(w.index); w['補助雲B']=wi['雲B'].reindex(w.index)
    return row, x, w, dc, wc_pairs


def style(fig,title,height=370,ytitle=''):
    fig.update_layout(title=dict(text=title,font=dict(size=16)),height=height,template='plotly_white',
        paper_bgcolor='white',plot_bgcolor='white',font=dict(color='#111',size=12),
        legend=dict(orientation='h',y=-.22),margin=dict(l=12,r=16,t=52,b=100),hovermode='x unified')
    fig.update_yaxes(title=ytitle,gridcolor='#e6e6e6',automargin=True)
    fig.update_xaxes(automargin=True,gridcolor='#f0f0f0')
    return fig


def rs_panel(ratios, sessions, lookback=180, common_start=False):
    """Same baseline for every shown series. A missing value stays missing.
    Moving averages are computed from all available history BEFORE slicing.
    """
    idx=pd.DatetimeIndex(sessions)[-int(lookback):]
    data=pd.DataFrame(index=idx); omitted=[]
    if not len(idx): return data,None,list(ratios)
    # Full-sector display fixes the first scheduled session. On a detailed
    # chart choose the first common valid date, and explicitly show it.
    base=idx[0]
    if common_start and ratios:
        usable=[r for r in ratios.values() if finite(r.reindex(idx).iloc[-1])]
        ok=pd.concat([r.reindex(idx).notna() for r in usable],axis=1).all(axis=1) if usable else pd.Series(False,index=idx)
        if ok.any(): base=ok.index[ok][0]; idx=idx[idx>=base]; data=pd.DataFrame(index=idx)
    for name,r in ratios.items():
        v=r.reindex(idx); ref=v.iloc[0]
        if not finite(ref) or ref<=0 or not finite(v.iloc[-1]): omitted.append(name); continue
        data[name]=v/ref*100
        for n in (20,50): data[f'{name} RS{n}日線']=r.rolling(n,min_periods=n).mean().reindex(idx)/ref*100
    return data,base,omitted


def rolling_rs(r,n):
    return ((r/r.shift(n)-1)*100).where(r.rolling(n+1,min_periods=n+1).count()==n+1)


def rs_audit(asset,comparisons):
    rows=[]
    for name,b in comparisons.items():
        b=b.reindex(asset.index); r=rs_ratio(asset,b)
        for n in (5,20,60):
            a_ret,b_ret,rr=ret(asset,n),ret(b,n),ret(r,n)
            check=((1+a_ret/100)/(1+b_ret/100)-1)*100 if all(map(finite,[a_ret,b_ret])) and b_ret>-100 else np.nan
            rows.append({'比較先':name,'営業日':n,'銘柄騰落率(%)':a_ret,'比較先騰落率(%)':b_ret,'RS(%)':rr,
                         '検算値(%)':check if finite(rr) else np.nan,'差(pt)':rr-check if finite(rr) and finite(check) else np.nan,
                         'RS比率急変日':'、'.join(jump_dates(rs_unfiltered(asset,b))[-5:].strftime('%Y-%m-%d')) or 'なし',
                         '期間開始日':str(asset.index[-n-1].date()) if len(asset)>n else '不足',
                         '期間終了日':str(asset.index[-1].date()) if len(asset) else '不足','有効比率本数':int(r.tail(n+1).count())})
    return pd.DataFrame(rows)


def rs_coverage_view(ratios,sessions,lookback,base):
    idx=pd.DatetimeIndex(sessions)[-int(lookback):]
    rows=[]
    for name,r in ratios.items():
        q=r.reindex(idx); good=q.dropna()
        rows.append({'比較先':name,'指定営業日':int(lookback),'有効本数':int(q.count()),'最初の有効日':str(good.index[0].date()) if len(good) else 'なし','最終有効日':str(good.index[-1].date()) if len(good) else 'なし','共通基準日':str(base.date()) if base is not None else 'なし'})
    if rows and any(r['有効本数']<lookback for r in rows):
        st.warning('指定期間の一部に不足があります。実際の共通基準日から表示し、不明区間を接続しません。期間を短縮しても元データが復旧したことにはなりません。')
    with st.expander('RSの有効期間・表示本数'): st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)


def split_quality_view(data):
    """Real before/after prices with independent official exchange close."""
    for t in KNOWN_SPLITS:
        if t not in data: continue
        raw=data[t]; before=raw.attrs.get('split_audit_before',[]); after=raw.attrs.get('split_audit_after',[]); plot=raw.attrs.get('split_plot',[])
        with st.expander(f'{t} 分割前後の価格・公式照合',expanded=False):
            st.caption('東証の終値は分割後1口当たりへ換算した配当未調整値。採用価格は配当調整後なので一定の差があり得ます。')
            if before: st.write('修復前'); st.dataframe(pd.DataFrame(before),hide_index=True,use_container_width=True)
            if after: st.write('採用後'); st.dataframe(pd.DataFrame(after),hide_index=True,use_container_width=True)
            if plot:
                df=pd.DataFrame(plot); fig=go.Figure()
                for col in ['修復前','採用後']:
                    fig.add_trace(go.Scatter(x=df['日付'],y=df[col],name=col,connectgaps=False))
                refs=SPLIT_ANCHORS[t]; fig.add_trace(go.Scatter(x=list(refs),y=[v[3] for v in refs.values()],name='東証換算終値（配当未調整）',mode='markers',marker=dict(size=9)))
                fig.update_yaxes(type='log'); st.plotly_chart(style(fig,f'{t} 分割前後の実取得価格（対数目盛）',380,'価格'),use_container_width=True,key='split_'+t)
                st.download_button('分割前後比較CSV',df.to_csv(index=False).encode('utf-8-sig'),t+'_split.csv','text/csv',key='splitcsv_'+t)
            else: st.info('分割周辺の比較用データなし')
            for day,url in SPLIT_SOURCE_URLS.items(): st.markdown(f'[{day} 東証株式相場表]({url})')


def rs_plot(data,names,title,base,show_ma=True,height=400):
    fig=go.Figure(); colors=['#1769aa','#d17c00','#8057a6','#16834a','#d62728','#008b8b','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf','#003f5c','#ffa600','#444','#2f4b7c','#a05195']
    for i,name in enumerate(names):
        if name not in data: continue
        color=colors[i%len(colors)]
        fig.add_trace(go.Scatter(x=data.index,y=data[name],name=name,line=dict(color=color,width=2),connectgaps=False))
        if show_ma:
            for n,dash in ((20,'dot'),(50,'dash')):
                col=f'{name} RS{n}日線'
                fig.add_trace(go.Scatter(x=data.index,y=data[col],name=col,line=dict(color=color,width=1.3,dash=dash),connectgaps=False))
    fig.add_hline(y=100,line_dash='dash',line_color='#999')
    fig.update_xaxes(type='date',tickformat='%Y-%m-%d',nticks=6)
    fig=style(fig,title+(f'｜{base.date()}=100' if base is not None else ''),height,'RS（基準日=100）')
    if len(names)>8: fig.update_layout(height=max(height,670),margin=dict(l=12,r=16,t=60,b=180),legend=dict(orientation='h',y=-.13,font=dict(size=10)))
    return fig


def rs_chart(asset,comparisons,title,lookback=180):
    ratios={name:rs_ratio(asset,b) for name,b in comparisons.items()}
    panel,base,_=rs_panel(ratios,asset.index,lookback,common_start=True)
    return rs_plot(panel,ratios,title,base)


def rs_detail(asset,comparisons,title,lookback,key):
    ratios={name:rs_ratio(asset,b) for name,b in comparisons.items()}
    panel,base,omitted=rs_panel(ratios,asset.index,lookback,common_start=True)
    if base is None or not len(panel.columns): st.warning('RSラインの共通基準日・最終日のデータ不足。短い表示期間もお試しください。')
    else:
        st.plotly_chart(rs_plot(panel,ratios,title,base),use_container_width=True,key=key+'_rs')
        st.caption(f'指定 {lookback}営業日｜実表示 {len(panel)}営業日｜共通基準日：{base.date()}｜最終日：{panel.index[-1].date()}｜実線RS・点線20日平均・破線50日平均。欠損は線を結びません。')
        if omitted: st.warning('表示できない比較先：'+'、'.join(omitted))
        # Price and benchmark rebased to the SAME date as the RS line.
        fig=go.Figure(); out=panel.copy()
        for name,p in [('対象株価',asset),*[(name+'（価格）',v) for name,v in comparisons.items() if name in panel]]:
            v=p.reindex(panel.index); first=v.iloc[0]
            if not finite(first) or first<=0: continue
            out[name+' 実価格']=v; out[name+' 基準100']=v/first*100
            fig.add_trace(go.Scatter(x=v.index,y=out[name+' 基準100'],name=name,connectgaps=False))
        fig.add_hline(y=100,line_dash='dash',line_color='#999')
        st.plotly_chart(style(fig,'対象株価と比較先の値動き（同じ基準日=100）',360,'基準100'),use_container_width=True,key=key+'_prices')
        fig2=go.Figure()
        for name,r in ratios.items():
            for n in (5,20,60):
                col=f'{name} {n}営業日RS(%)'; out[col]=rolling_rs(r,n).reindex(panel.index)
                if name in panel and n==20:
                    fig2.add_trace(go.Scatter(x=panel.index,y=out[col],name=name+' 20日RS',connectgaps=False))
        fig2.add_hline(y=0,line_dash='dash',line_color='#999')
        st.plotly_chart(style(fig2,'20営業日RSの推移（順位表と同じ計算）',340,'20日RS（%）'),use_container_width=True,key=key+'_rolling')
        st.caption('基準100のRSラインと20日RS（%）は意味が異なります。後者の最新値は20日RS順位と一致します。')
        st.download_button('RSライン・比較価格のCSV',out.to_csv(index_label='日付').encode('utf-8-sig'),key+'_rs.csv','text/csv',key=key+'_csv')
    rs_coverage_view(ratios,asset.index,lookback,base if len(panel.columns) else None)
    with st.expander('RSの計算検算（5・20・60営業日）'):
        st.dataframe(rs_audit(asset,comparisons),hide_index=True,use_container_width=True)
        st.caption('RS＝（銘柄終値÷比較先終値）の期間変化率。検算値＝（1+銘柄騰落率）÷（1+比較先騰落率）−1。差はほぼ0が正常。価格急変・欠損区間は検算も保留。')


def price_chart(d,title,unit,weekly=False):
    x=indicators(d); ma=x.Close.rolling(30).mean() if weekly else None
    if weekly and {'補助雲A','補助雲B'}.issubset(d.columns):
        x['雲A']=d['補助雲A']; x['雲B']=d['補助雲B']
    x=x.tail(180)
    fig=go.Figure(go.Candlestick(x=x.index,open=x.Open,high=x.High,low=x.Low,close=x.Close,name='価格',
        increasing_line_color='#d62728',increasing_fillcolor='#d62728',decreasing_line_color='#16834a',decreasing_fillcolor='#16834a'))
    lines={'30週線':ma.reindex(x.index)} if weekly else {f'{n}日線':x[f'MA{n}'] for n in (20,50,200)}
    for (name,line),color in zip(lines.items(),['#2878b5','#d17c00','#8057a6']):
        fig.add_trace(go.Scatter(x=x.index,y=line,name=name,line=dict(color=color,width=1.5)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲A'],name='雲A',line=dict(color='#a68ab8',width=.8)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲B'],name='雲B',line=dict(color='#b28bc7',width=.8),fill='tonexty',fillcolor='rgba(145,105,170,.15)'))
    fig.update_xaxes(rangeslider_visible=False,type='category',nticks=7,tickformat='%Y-%m-%d')
    # String categories remove non-session gaps while keeping readable dates.
    for trace in fig.data: trace.x=x.index.strftime('%Y-%m-%d')
    return style(fig,title,490,f'調整後価格（{unit}）')


def flow_charts(x):
    x=x.tail(160); fig=go.Figure(go.Scatter(x=x.index,y=x.CMF20,name='CMF20',line=dict(color='#7b3294')))
    for y in (0,.05,-.05): fig.add_hline(y=y,line_dash='dash' if y==0 else 'dot',line_color='#888')
    f2=go.Figure(); avg=x.Volume.rolling(20).mean().replace(0,np.nan)
    for col,name,color in [('OBV','OBV','#d17c00'),('ADL','A/D','#167c80')]:
        base=x[col].dropna()
        if len(base): f2.add_trace(go.Scatter(x=x.index,y=(x[col]-base.iloc[0])/avg,name=name,line=dict(color=color)))
    f2.add_hline(y=0,line_dash='dash',line_color='#888')
    return style(fig,'CMF20｜買い・売り圧力の参考',330,'CMF'),style(f2,'OBV・A/D｜累積売買圧力の変化',330,'20日平均出来高換算')


def canonical(s): return re.sub(r'[\s・･（）()、,－―−-]','',unicodedata.normalize('NFKC',str(s)))


def parse_jpx(frame):
    frame=frame.copy(); frame.columns=[str(c).strip() for c in frame.columns]
    need=['コード','銘柄名','市場・商品区分','17業種区分']
    if not set(need).issubset(frame.columns): raise ValueError('JPXの列名が変更された可能性があります')
    mapping={canonical(v):k for k,v in JP.items()}
    frame=frame[frame['市場・商品区分'].astype(str).str.contains('内国株式',regex=False)].copy()
    out=pd.DataFrame({'Ticker':frame['コード'].map(lambda x:normalize_ticker(x,'日本株')),
        '名称':frame['銘柄名'],'SectorETF':frame['17業種区分'].map(lambda x:mapping.get(canonical(x))),
        '市場':frame['市場・商品区分'],'規模':frame.get('規模区分',pd.Series('',index=frame.index))})
    out=out.dropna(subset=['Ticker','SectorETF']).drop_duplicates('Ticker')
    if out.empty: raise ValueError('JPXの業種分類を取得できません')
    out['優先']=out['規模'].astype(str).map(lambda x:0 if 'Core30' in x else 1 if 'Large70' in x else 2 if 'Mid400' in x else 3 if 'Small' in x else 4)
    out['市場順']=out['市場'].astype(str).map(lambda x:0 if 'プライム' in x else 1 if 'スタンダード' in x else 2)
    return out.sort_values(['優先','市場順','Ticker'])


@st.cache_data(ttl=86400,show_spinner=False)
def jpx_universe():
    headers={'User-Agent':'Mozilla/5.0'}; urls=[]
    try:
        r=requests.get(JPX_PAGE,headers=headers,timeout=15); r.raise_for_status()
        urls=[urljoin(JPX_PAGE,u) for u in re.findall(r'href=[\"\']([^\"\']*data_j[^\"\']*\.xlsx?)[\"\']',r.text,re.I)]
    except Exception: pass
    urls+=['https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.'+ext for ext in ('xlsx','xls')]
    errors=[]
    for url in dict.fromkeys(urls):
        try:
            r=requests.get(url,headers=headers,timeout=20); r.raise_for_status()
            engine='xlrd' if r.content.startswith(b'\xd0\xcf') else 'openpyxl'
            raw=pd.read_excel(BytesIO(r.content),dtype=str,engine=engine)
            return parse_jpx(raw),url,''
        except Exception as e: errors.append(str(e))
    return pd.DataFrame(columns=['Ticker','名称','SectorETF']),JPX_PAGE,' / '.join(errors)


@st.cache_data(ttl=86400,show_spinner=False)
def top_holdings(etf,limit):
    try:
        x=yf.Ticker(etf).funds_data.top_holdings
        if x is not None and not x.empty:
            return list(dict.fromkeys(t for v in x.index[:limit] if (t:=normalize_ticker(v,'米国株'))))
    except Exception: pass
    return []


def checks_view(labels,pairs):
    for label,pair in zip(labels,pairs):
        ok=compare(*pair)
        st.write(f"{'✅' if ok is True else '⚪' if ok is None else '○'} {label}：{'成立' if ok is True else 'データ不足' if ok is None else '未成立'} ｜ {fmt(pair[0])} / 基準 {fmt(pair[1])}")


def explain(row):
    if row['状態'].startswith('データ不足'): return '価格の不足や日付の不一致があるため、現在の状態を判定できません。'
    parts=[f"20日RSは{fmt(row['20日RS(%)'],suffix='%',signed=True)}。"]
    if finite(row['20日RS(%)']): parts.append('市場より相対的に強い状態です。' if row['20日RS(%)']>0 else '市場に対して相対的に弱い状態です。')
    if finite(row['20日株価(%)']): parts.append('価格自体は上昇しています。' if row['20日株価(%)']>0 else '価格自体は上昇していません。')
    if finite(row['20日RSの5日改善(ポイント)']): parts.append('最近の相対強度は改善しています。' if row['20日RSの5日改善(ポイント)']>0 else '最近の相対強度の改善は確認できません。')
    parts.append(f"旧週足条件（参考）は{row['旧週足成立数']}。日足は{row['日足雲状況']}、週足は{row['週足雲']}です。")
    return ''.join(parts)


def report_row(r):
    r=dict(r)
    if r.get('正式ステージ判定')=='判定可能': r['暫定進行区分']='対象外（正式分類済み）'
    return '｜'.join(f'{k} '+('対象外（ETF自身）' if k=='20日対セクターRS(%)' and r.get('対セクターRSの適用')=='対象外（ETF自身）' else fmt(v,3 if 'CMF' in k or '上昇率' in k else 2,signed=True) if isinstance(v,(float,np.floating)) else str(v)) for k,v in r.items())


# v3: independent, auditable report criteria. Legacy 4/5 criteria are retained.
GROUPS = {
    '相対的な強さ': ['20日RSがプラス','5日RSがプラス','20日RSが5日前より改善','RSラインが20日平均より上'],
    '株価自身の回復': ['20日株価騰落がプラス','日終値が50日線より上'],
    '長期トレンド・雲': ['週終値が30週線より上','30週線が4週前より上','日終値が日足雲上限より上','週終値が週足雲上限より上'],
    '売買圧力': ['CMF20がプラス','CMF20が5日前より改善','OBV20変化がプラス','OBV20が5日前より改善','A/D20変化がプラス','A/D20が5日前より改善'],
    '高値・出来高': ['週終値が直前12確定週高値を突破','通常週出来高が直前10通常週平均の1.5倍以上'],
}
PHASES = ['相対的に弱い','市場より底堅い','相対強さの改善','第2ステージの形','高値突破・追加確認','全18条件成立']


def slope_pct(wm, delta):
    return 100*delta/(wm-delta) if finite(wm) and finite(delta) and wm-delta>0 else np.nan


def week_volume(w, schedule):
    """No short week is used as a normal-week observation. No missing-volume fill."""
    empty = dict(days=np.nan, normal=None, ratio=np.nan, adjusted=np.nan, hours=np.nan)
    if w.empty: return empty
    s=schedule.copy()
    hours=(s.market_close-s.market_open).dt.total_seconds()/3600
    if 'break_start' in s and 'break_end' in s:
        hours=hours-(s.break_end-s.break_start).dt.total_seconds().fillna(0)/3600
    # US early closes: each session must have the regular 6.5 hours.
    # Other exchanges: compare each day to the longest session within its week.
    # NYSE has no lunch break; JPX normal sessions may vary by era.
    weeks=pd.DataFrame({'hours':hours},index=s.index).groupby(s.index.to_period('W-FRI')).hours
    count=weeks.count(); total=weeks.sum(); minimum=weeks.min(); maximum=weeks.max()
    regular=(count==5)&(minimum>=maximum-0.01)
    # Detect an all-short week too, using the prior typical full session length.
    typical=maximum.rolling(12,min_periods=1).median()
    regular=regular & (minimum>=typical-0.01)
    keys=w.index.to_period('W-FRI'); normal=regular.reindex(keys).fillna(False).to_numpy(dtype=bool)
    vols=w.Volume.to_numpy(dtype=float); positions=np.flatnonzero(normal[:-1])[-10:]
    naive=last(w.Volume.shift(1).rolling(10).mean())
    baseline=float(np.mean(vols[positions])) if len(positions)==10 and np.isfinite(vols[positions]).all() else np.nan
    h=total.reindex(keys).to_numpy(dtype=float)
    current=vols[-1]; elapsed=h[-1]
    ratio=current/baseline if finite(current) and finite(baseline) and baseline>0 else np.nan
    reference_rate=baseline/np.mean(h[positions]) if finite(baseline) and len(positions)==10 and np.isfinite(h[positions]).all() and np.mean(h[positions])>0 else np.nan
    adjusted=(current/elapsed)/reference_rate if finite(current) and finite(elapsed) and elapsed>0 and finite(reference_rate) and reference_rate>0 else np.nan
    return dict(days=int(count.get(keys[-1],0)), normal=bool(normal[-1]), ratio=ratio, adjusted=adjusted, hours=elapsed,
                naive=current/naive if finite(current) and finite(naive) and naive>0 else np.nan)


def attach_v3(row,x,w,market_df,schedule,enough):
    r=rs_ratio(x.Close,market_df.Close)
    top=last(x['雲上']); atr=last(x.ATR14); c=row['終値']
    v=week_volume(w,schedule)
    pairs=[[(row['20日RS(%)'],0),(row['5日RS(%)'],0),(row['20日RSの5日改善(ポイント)'],0),(last(r),last(r.rolling(20).mean()))],
           [(row['20日株価(%)'],0),(c,row['50日線'])],
           [(row['週終値'],row['30週線']),(row['30週線4週変化'],0),(c,top),(row['週終値'],row['週足雲上限'])],
           [(row[k],0) for k in ('CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化')],
           [(row['週終値'],row['上抜け基準']),(v['ratio'] if v['normal'] else np.nan,1.5)]]
    checks={g:[compare(*p,op='>=' if gi==4 and i==1 else '>') if enough else None for i,p in enumerate(ps)] for gi,(g,ps) in enumerate(zip(GROUPS,pairs))}
    flat=[q for qs in checks.values() for q in qs]; n=flat.count(True); missing=flat.count(None)
    rs,price,long,flow,breakout=checks.values()
    phase=None; provisional=None
    core=rs+price+long
    if enough and all(q is not None for q in core):
        if all(rs) and all(price) and all(long):
            phase=5 if n==18 else 4 if breakout[0] is True else 3
        elif all(rs): phase=2
        elif rs[0] is True: phase=1
        else: phase=0
    elif enough and all(q is not None for q in rs):
        # Unknown is never counted as pass; the label is explicitly provisional.
        if all(rs) and not any(q is False for q in price+long):
            provisional=4 if breakout[0] is True else 3
        elif all(rs): provisional=2
        elif rs[0] is True: provisional=1
        else: provisional=0
    status=PHASES[phase] if phase is not None else ('暫定：'+PHASES[provisional] if provisional is not None else '判定保留・一部データ不足' if enough else 'データ不足・比較対象外')
    row.update({'旧判定':row['状態'],'状態':status,'RS比較可否':'比較可能' if enough and finite(row['20日RS(%)']) else 'データ不足','正式ステージ判定':'判定可能' if phase is not None else '保留','暫定進行区分':provisional if provisional is not None else np.nan,
                '30週線4週上昇率(%)':slope_pct(row['30週線'],row['30週線4週変化']) if enough else np.nan,
                '日足雲上限':top,'終値−雲上限/ATR':(c-top)/atr if all(map(finite,[c,top,atr])) and atr>0 else np.nan,
                '通常週基準出来高比':v['ratio'],'時間補正出来高比':v['adjusted'],'時間補正1.5倍（参考のみ）':('基準以上' if v['adjusted']>=1.5 else '基準未満') if finite(v['adjusted']) else '不明','週営業日':v['days'],'週取引時間':v['hours'], '通常週':v['normal'],
                '18条件成立':n,'18条件未成立':flat.count(False),'18条件不明':missing,
                '進行区分':phase if phase is not None else np.nan,
                '252日高値から(%)':last((x.Close/x.High.rolling(252).max()-1)*100)})
    for g,qs in checks.items():
        row[g]=f'{qs.count(True)}/{len(qs)}（不明{qs.count(None)}）'
        for label,q in zip(GROUPS[g],qs): row['条件：'+label]='成立' if q is True else '未成立' if q is False else '不明'
    return row


def fill_missing_report(frame):
    frame=frame.copy()
    for name,labels in GROUPS.items():
        for k in labels:
            col='条件：'+k
            if col not in frame: frame[col]='不明'
            else: frame[col]=frame[col].fillna('不明')
        if name not in frame: frame[name]=f'0/{len(labels)}（不明{len(labels)}）'
        else: frame[name]=frame[name].fillna(f'0/{len(labels)}（不明{len(labels)}）')
    for k,value in [('18条件成立',0),('18条件未成立',0),('18条件不明',18)]:
        if k not in frame: frame[k]=value
        else: frame[k]=frame[k].fillna(value).astype(int)
    for col in ['進行区分','暫定進行区分']:
        if col not in frame: frame[col]=np.nan
    for col,default in [('RS比較可否','データ不足'),('正式ステージ判定','保留')]:
        if col not in frame: frame[col]=default
        else: frame[col]=frame[col].fillna(default)
    for col in ['5日RS(%)','20日RS(%)','60日RS(%)','20日RSの5日改善(ポイント)','20日対セクターRS(%)','30週線4週上昇率(%)']:
        if col not in frame: frame[col]=np.nan
    return frame


def qualified(frame):
    if '進行区分' not in frame: return frame.iloc[:0]
    return frame.loc[frame['進行区分'].notna()].copy()


def comparable(frame):
    return frame.loc[frame['RS比較可否']=='比較可能'].copy() if 'RS比較可否' in frame else frame.iloc[:0]

def preferred_row(row):
    return row.get('状態') in PREFERRED or (finite(row.get('暫定進行区分')) and row['暫定進行区分']>=2)

def rank_chart(frame,col,title, label='ETF',suffix='%',key=None):
    f=frame.dropna(subset=[col]).sort_values(col,ascending=False) if col in frame else frame.iloc[:0]
    if f.empty: st.info(title+'：比較できるデータがありません。'); return
    names=f[label].astype(str)
    if label=='ETF' and 'セクター' in f: names=names+' '+f['セクター']
    vals=f[col].astype(float)
    fig=go.Figure(go.Bar(x=vals,y=names,orientation='h',marker_color=['#16834a' if a>0 else '#d62728' if a<0 else '#888888' for a in vals],
                         text=[f'{a:+.3f}{suffix}' for a in vals],textposition='outside',cliponaxis=False))
    fig.add_vline(x=0,line_color='#888'); fig.update_yaxes(autorange='reversed'); fig.update_layout(showlegend=False)
    lo=min(0,vals.min()); hi=max(0,vals.max()); pad=max((hi-lo)*.25,.01); fig.update_xaxes(range=[lo-pad,hi+pad])
    st.plotly_chart(style(fig,title,max(320,34*len(f)+140)),use_container_width=True,key=key)


def condition_value(r,k):
    value=r.get('条件：'+k,'不明')
    return value if isinstance(value,str) and value in ('成立','未成立','不明') else '不明'


def matrix_chart(frame,label='ETF',key=None):
    if frame.empty: st.info('条件比較データがありません。'); return
    z=[]; txt=[]; hover=[]
    for _,r in frame.iterrows():
        a=[]; b=[]; c=[]
        for g,labels in GROUPS.items():
            vals=[condition_value(r,k) for k in labels]; ok=vals.count('成立'); unknown=vals.count('不明')
            a.append(0 if unknown==len(labels) else 1 if unknown else 2 if ok==0 else 4 if ok==len(labels) else 3)
            b.append(f'{ok}/{len(labels)}'+(f' ?{unknown}' if unknown else '')); c.append('／'.join(f'{k}: {q}' for k,q in zip(labels,vals)))
        z.append(a); txt.append(b); hover.append(c)
    colors=['#b6bdc7','#94a3b8','#e9a5a5','#f2d594','#a8ddbe']
    fig=go.Figure(go.Heatmap(z=z,x=list(GROUPS),y=frame[label].astype(str),zmin=-.5,zmax=4.5,colorscale=[[p/5,col] for i,col in enumerate(colors) for p in (i,i+1)],showscale=False,text=txt,texttemplate='%{text}',textfont=dict(color='#111',size=12),customdata=hover,hovertemplate='%{y}｜%{x}<br>%{customdata}<extra></extra>',xgap=4,ygap=4))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(tickangle=-25,side='bottom')
    st.plotly_chart(style(fig,'第2ステージの成立状況（18条件・5分類）',max(330,36*len(frame)+170)),use_container_width=True,key=key)
    st.caption('緑＝全成立、黄＝一部成立、赤＝成立なし、灰＝不明を含む。? は不明数。成立数は上昇確率ではありません。')


def progression_chart(frame,label='ETF',key=None):
    if frame.empty: st.info('進行状況のデータがありません。'); return
    # Ordinal screening groups, not measured historical price or forecast.
    f=qualified(frame); provisional=frame[frame['暫定進行区分'].notna()]; fig=go.Figure(); colors=['#94a3b8','#94a3b8','#e5a33f','#58a6a6','#278b65','#166534']
    for i,name in enumerate(PHASES):
        subset=f[f['進行区分']==i] if not f.empty else f
        fig.add_trace(go.Bar(y=[name],x=[len(subset)],orientation='h',marker_color=colors[i],text=[str(len(subset))],textposition='outside',cliponaxis=False,customdata=['、'.join(subset[label].astype(str)) if len(subset) else 'なし'],hovertemplate='%{y}<br>%{customdata}<extra></extra>',showlegend=False))
    fig.add_trace(go.Bar(y=PHASES,x=[int((provisional['暫定進行区分']==i).sum()) for i in range(6)],orientation='h',marker_color='#a5b4fc',name='暫定（正式判定保留）',text=[str(int((provisional['暫定進行区分']==i).sum())) for i in range(6)],textposition='auto')); fig.update_layout(barmode='stack',showlegend=True)
    fig.update_yaxes(categoryorder='array',categoryarray=PHASES,autorange='reversed'); fig.update_xaxes(range=[0,max(2,len(frame)+1)],dtick=1,title='銘柄数')
    st.plotly_chart(style(fig,'第2ステージまでの進行イメージ｜現在の分類',400),use_container_width=True,key=key)
    # An explicitly illustrative price/MA curve. No ticker is placed on this synthetic curve.
    with st.expander('上昇転換の模式図（株価の予測ではありません）',expanded=True):
        x=list(range(19)); p=[85,78,80,69,73,67,70,69,77,74,83,79,90,86,98,93,103,99,108]; ma=[85,83,81,79,77,75,74,73,73,74,75,77,79,81,84,87,90,93,96]
        g=go.Figure(); g.add_trace(go.Scatter(x=x,y=p,name='株価イメージ',line=dict(color='#16834a',width=3))); g.add_trace(go.Scatter(x=x,y=ma,name='長期線イメージ',line=dict(color='#d97706',dash='dash',width=2)))
        for a,b,c in [(0,6,'#d1d5db'),(6,12,'#f2d594'),(12,18,'#a8ddbe')]: g.add_vrect(x0=a,x1=b,fillcolor=c,opacity=.22,line_width=0,layer='below')
        g.update_xaxes(tickvals=[3,9,15],ticktext=['下降・底固め','回復初期','上昇構造・突破'],showgrid=False); g.update_yaxes(showticklabels=False)
        st.plotly_chart(style(g,'概念図｜下降 → 回復 → 上昇',310),use_container_width=True,key=str(key)+'_concept')
    st.caption('各区分は当日の条件による分類で、順番どおりに進む保証はありません。分類不明：'+str(len(frame)-len(f))+'件（うち暫定 '+str(len(provisional))+'件）。')
    st.dataframe(pd.DataFrame({'進行区分':PHASES,'該当銘柄':['、'.join(f.loc[f['進行区分']==i,label].astype(str)) if not f.empty else '' for i in range(6)],'暫定候補':['、'.join(provisional.loc[provisional['暫定進行区分']==i,label].astype(str)) for i in range(6)]}),hide_index=True,use_container_width=True)


def narrative(r,unit):
    if not finite(r.get('20日RS(%)')): return '共通基準日の20日RSが不足。比較・総合判定は保留します。' 
    rs=r['20日RS(%)']; change=r['20日RSの5日改善(ポイント)']; p=r['20日株価(%)']; cmf=r['CMF20']; obv=r['OBV20変化']; ad=r['A/D20変化']
    flow=[cmf,obv,ad]; signs=lambda a: 'プラス' if finite(a) and a>0 else 'マイナス' if finite(a) and a<0 else 'ゼロ' if finite(a) else '不明'
    missing=[k for labels in GROUPS.values() for k in labels if r.get('条件：'+k)=='不明']; failed=[k for labels in GROUPS.values() for k in labels if r.get('条件：'+k)=='未成立']
    levels=[(k,r.get(k)) for k in ('20日線','50日線','200日線','日足雲上限') if finite(r.get(k)) and finite(r.get('終値')) and r[k]>r['終値']]
    levels += [(k,r.get(k)) for k in ('30週線','週足雲上限','上抜け基準') if finite(r.get(k)) and finite(r.get('週終値')) and r[k]>r['週終値']]
    levels.sort(key=lambda q:q[1]); resistance='、'.join(f'{k} {fmt(v)}{unit}' for k,v in levels) or '今回の比較水準に限り、上側の抵抗候補なし（過去全期間の抵抗は未確認）'
    msg=f"【事実】{r['状態']}。20日RS {fmt(rs,suffix='%',signed=True)}、改善 {fmt(change,suffix='pt',signed=True)}、株価20日 {fmt(p,suffix='%',signed=True)}。30週線4週上昇率 {fmt(r['30週線4週上昇率(%)'],3,'%',True)}。"
    msg+=f"\n\n【解釈】市場に対して{'強い' if rs>0 else '弱い' if rs<0 else '同程度'}値動きです。{'株価自体も上昇しています。' if p>0 else '株価自体の上昇は未確認です。'} CMFは{signs(cmf)}、OBV20変化は{signs(obv)}、A/D20変化は{signs(ad)}。買い・売り圧力の参考で、実際の資金流入額ではありません。"
    if not finite(r.get('進行区分')): msg+=' 正式なステージ判定は保留です。暫定表示は不明条件が成立したことを意味しません。'
    msg+=f"\n\n【頭上抵抗】{resistance}。"
    if r.get('条件：週終値が直前12確定週高値を突破')=='成立': msg+=' 12週高値は突破済みですが、維持・定着は未確認です。'
    msg+=f"\n\n【未成立】{'、'.join(failed) or 'なし'}。\n\n【不明】{'、'.join(missing) or 'なし'}。"
    if isinstance(r.get('通常週'),(bool,np.bool_)) and not r['通常週']: msg+=' 短縮・祝日週のため出来高条件を保留します。'
    msg+=f"\n\n【価格品質】{r.get('価格品質・銘柄','不明')}。市場急変日：{r.get('市場価格急変日','不明')}。RS20日検算差：{fmt(r.get('RS20日検算差'),6,'pt')}。"
    msg+=f"\n\n【データ診断】{r.get('週足雲診断','不明')}。欠損週：{r.get('雲計算区間欠損週','不明')}。{r.get('直接週足照合','')}。"
    return msg


def detail_report(r,unit):
    all_checks=[condition_value(r,k) for labels in GROUPS.values() for k in labels]
    p,q,s=st.columns(3); p.metric('成立',all_checks.count('成立')); q.metric('未成立',all_checks.count('未成立')); s.metric('不明',all_checks.count('不明'))
    st.write(narrative(r,unit))
    with st.expander('18条件の内訳',expanded=False):
        for g,labels in GROUPS.items():
            vals=[condition_value(r,k) for k in labels]
            st.markdown(f'**{g}｜{vals.count("成立")}/{len(labels)}（不明{vals.count("不明")}）**')
            for k in labels:
                v=condition_value(r,k); st.write(f"{'✅' if v=='成立' else '⚪' if v=='不明' else '○'} {k}：{v}")
    st.caption('RS＝市場との価格比の変化。CMF＝終値位置と出来高、OBV＝上昇・下落日の出来高差、A/D＝終値位置を加味した出来高。OBV/A/Dは20日平均出来高換算。')


def flow_matrix(frame,label='ETF',key=None):
    if frame.empty: return
    cols=['CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化']
    z=[]; txt=[]
    for _,r in frame.iterrows():
        vals=[r.get(k,np.nan) if finite(r.get('20日RS(%)')) else np.nan for k in cols]
        z.append([0 if not finite(v) else 1 if v<0 else 2 if v==0 else 3 for v in vals]); txt.append([fmt(v,3 if i<2 else 2,signed=True) if finite(v) else '?' for i,v in enumerate(vals)])
    colors=['#b6bdc7','#e9a5a5','#f2d594','#a8ddbe']
    fig=go.Figure(go.Heatmap(z=z,x=['CMF','5日差','OBV','5日差 ','A/D','5日差  '],y=frame[label].astype(str),zmin=-.5,zmax=3.5,colorscale=[[j/4,col] for i,col in enumerate(colors) for j in (i,i+1)],text=txt,texttemplate='%{text}',textfont=dict(color='#111',size=11),showscale=False,xgap=3,ygap=3,hovertemplate='%{y} %{x}: %{text}<extra></extra>'))
    fig.update_yaxes(autorange='reversed')
    st.plotly_chart(style(fig,'CMF・OBV・A/D｜売買圧力の比較',max(330,33*len(frame)+140)),use_container_width=True,key=key)
    st.caption('緑＝プラス、赤＝マイナス、黄＝ゼロ、灰＝不明。数値の大きさは指標間で直接比較できません。')


def resistance_chart(r,unit,key):
    c=r.get('終値'); wc=r.get('週終値')
    if not finite(r.get('20日RS(%)')) or not finite(c) or not finite(wc): return
    levels=[(k,r.get(k),c) for k in ('20日線','50日線','200日線','日足雲上限')]+[(k,r.get(k),wc) for k in ('30週線','週足雲上限','上抜け基準')]
    levels=[(k,v,100*(v/base-1)) for k,v,base in levels if finite(v) and base>0]
    if not levels: return
    names=[('直前12週高値' if k=='上抜け基準' else k) for k,v,d in levels]; vals=[d for k,v,d in levels]
    fig=go.Figure(go.Bar(y=names,x=vals,orientation='h',marker_color=['#d62728' if d>0 else '#16834a' for d in vals],text=[f'{d:+.2f}%' for d in vals],textposition='outside',cliponaxis=False,customdata=[v for k,v,d in levels],hovertemplate='%{y}: %{customdata:,.2f} '+unit+'<br>基準終値から %{x:+.2f}%<extra></extra>'))
    lo=min(0,min(vals)); hi=max(0,max(vals)); pad=max((hi-lo)*.25,.5); fig.update_xaxes(range=[lo-pad,hi+pad],title='各終値から見た水準の距離（%）'); fig.update_yaxes(autorange='reversed'); fig.add_vline(x=0,line_color='#888')
    st.plotly_chart(style(fig,'頭上抵抗候補・移動平均線との距離',360),use_container_width=True,key=key)
    st.caption('右側＝終値より上の水準。日足は日終値、週足は確定週終値を基準とします。すべての抵抗を網羅するものではありません。')


def auto_report(summary,stock_table,mx,mw,unit,asof,expected,market):
    st.subheader('初心者向け総合自動分析レポート')
    st.caption(f'分析基準日 {asof.date()}｜予定最新日 {expected.date()}｜ルール方式・外部AI/API不要')
    f=comparable(summary); formal=qualified(summary); wm=last(mw.Close.rolling(30).mean()); wd=last(mw.Close.rolling(30).mean().diff(4)); wc=last(mw.Close); mr=ret(mx.Close,20)
    shape=formal[formal['進行区分']>=3]; early=formal[formal['進行区分']==2]; tentative=summary[summary['暫定進行区分']>=3]
    st.caption(f'RS比較 {len(f)}/{len(summary)}｜正式分類 {len(formal)}/{len(summary)}｜第2ステージ形以上の暫定候補 {len(tentative)}')
    if len(tentative): st.write('**暫定候補（正式判定保留）：** '+ '、'.join(tentative['セクター'].astype(str)))
    cols=st.columns(3); cols[0].metric('市場20日騰落',fmt(mr,suffix='%',signed=True)); cols[1].metric('正式分類：第2ステージの形以上',f'{len(shape)}/{len(summary)}'); cols[2].metric('正式分類：改善初期',f'{len(early)}/{len(summary)}')
    if all(map(finite,[wm,wd,wc])):
        msg='週足上昇基調' if wc>wm and wd>0 else '長期線上向き・株価調整中' if wc<=wm and wd>0 else '週足弱含み' if wc<=wm and wd<=0 else '条件混在・回復確認待ち'
        st.write(f'**市場：{msg}**。週終値 {fmt(wc)}、30週線 {fmt(wm)}、4週上昇率 {fmt(slope_pct(wm,wd),3,"%",True)}。市場の将来方向は未確定です。')
    else: st.warning('市場の週足データ不足。')
    if len(f):
        leader=shape.sort_values(['18条件成立','20日RS(%)','20日RSの5日改善(ポイント)'],ascending=False).iloc[0] if len(shape) else None
        ranked_improvers=f.dropna(subset=['20日RSの5日改善(ポイント)']).sort_values('20日RSの5日改善(ポイント)',ascending=False)
        improver=ranked_improvers.iloc[0] if len(ranked_improvers) else None
        st.write(f'**上昇構造の監視候補：** {leader["ETF"]} {leader["セクター"]}（成立数→20日RS→改善幅の順で比較）' if leader is not None else '**上昇構造の監視候補：** なし')
        if improver is not None: st.write(f'**RS改善幅首位：** {improver["ETF"]} {improver["セクター"]} {fmt(improver["20日RSの5日改善(ポイント)"],suffix="pt",signed=True)}。改善幅だけで上昇転換とは判定しません。')
    if len(f)!=len(summary): st.warning(f'比較可能 {len(f)}/{len(summary)}。RS不足銘柄はRS順位から除外。週足雲不足のみでは除外しません。')
    rank_chart(summary,'30週線4週上昇率(%)','30週移動平均線の4週間上昇率',key='report_slope')
    st.caption('計算式：（現在の30週線 ÷ 4週前の30週線 − 1）×100。0に近い上向きと大きな上向きを区別できます。')
    matrix_chart(summary,key='report_matrix'); progression_chart(summary,key='report_progress'); flow_matrix(summary,key='report_flow')
    rank_chart(f,'20日RS(%)','市場に対する20日RS',key='report_rs'); rank_chart(f,'20日RSの5日改善(ポイント)','RSの改善速度',suffix='pt',key='report_accel')
    parts=[f'日米第2ステージ v{VERSION}｜{market}｜{asof.date()}（予定最新 {expected.date()}）',f'市場20日 {fmt(mr,suffix="%",signed=True)}｜30週線4週上昇率 {fmt(slope_pct(wm,wd),3,"%",True)}']
    if len(summary):
        t=st.selectbox('自動解説するセクター',summary.ETF.tolist(),format_func=lambda k:f'{k}｜'+str(summary.loc[summary.ETF==k,'セクター'].iloc[0]),key='auto_sector_'+market)
        r=summary.loc[summary.ETF==t].iloc[0].to_dict(); detail_report(r,unit); resistance_chart(r,unit,'report_resistance_sector')
        for _,r0 in summary.iterrows(): parts.append(str(r0['ETF'])+' '+str(r0['セクター'])+'\n'+narrative(r0.to_dict(),unit))
    if not stock_table.empty:
        st.subheader('探索した個別株の比較'); st.caption('③の探索結果を使用。所属未確認は参考。')
        fs=comparable(stock_table)
        rank_chart(stock_table,'30週線4週上昇率(%)','個別株の30週線4週間上昇率',label='銘柄',key='report_stock_slope'); matrix_chart(stock_table,label='銘柄',key='report_stock_matrix')
        rank_chart(fs,'20日対セクターRS(%)','選択セクターに対する20日RS',label='銘柄',key='report_stock_rs')
        pick=st.selectbox('自動解説する個別株',stock_table['銘柄'].tolist(),key='auto_stock_'+market)
        rr=stock_table.loc[stock_table['銘柄']==pick].iloc[0].to_dict(); st.caption(str(rr.get('所属',''))); detail_report(rr,unit); resistance_chart(rr,unit,'report_resistance_stock')
        for _,rr in stock_table.iterrows(): parts.append(str(rr['銘柄'])+'（'+str(rr.get('所属',''))+'）\n'+narrative(rr.to_dict(),unit))
    else: st.info('③で個別株を探索すると、このレポートにも表示されます。')
    report='\n\n'.join(parts)+'\n\n判定は独自ルール。上昇確率・購入推奨ではありません。'
    st.download_button('自動分析レポート全文を保存（TXT）',report.encode('utf-8-sig'),f'analysis_{market}_{asof.date()}.txt','text/plain',key='auto_save')
    with st.expander('レポート全文・コピー'): st.code(report,language=None)


def main():
    st.set_page_config(page_title='日米セクター改善・第2ステージ探索',page_icon='📈',layout='wide')
    st.title('日米セクター改善・第2ステージ探索'); st.caption(f'v{VERSION}｜市場 → セクター → 個別株 → 自動分析（ChatGPT不要）')
    try:
        import scipy
        st.caption(f'株価修復ライブラリ SciPy {scipy.__version__}：利用可能')
    except ImportError:
        st.error('SciPyが不足しています。requirements.txtをv3.3版に置き換えて再起動してください。通常取得・公式補助は可能ですがrepair=Trueが失敗する場合があります。')
    with st.sidebar:
        st.header('分析設定'); market=st.radio('分析する市場',['米国株','日本株'])
        sectors,benchmark,bname,calendar,tz,unit=CONFIG[market]
        lookback=st.selectbox('セクター比較期間',[5,20,60],index=1,format_func=lambda n:f'{n}営業日')
        rs_days=st.selectbox('RSライン表示期間',[60,120,180,252],index=1,format_func=lambda n:f'{n}営業日（グラフ）')
        limit=st.slider('自動取得する代表銘柄数',10,40,20,5,key=f'limit_{market}')
        manual=st.text_input('個別株を追加（カンマ区切り）',placeholder='7203, 6857, 8306' if market=='日本株' else 'NVDA, MSFT, GOOG',key=f'manual_{market}')
        upload=st.file_uploader('銘柄一覧CSV（Ticker,SectorETF）',type=['csv'],key=f'upload_{market}')
        if st.button('株価・銘柄一覧を再取得'):
            download_prices.clear(); top_holdings.clear(); jpx_universe.clear(); market_schedule.clear(); st.rerun()
    st.caption(f'{market}｜比較対象：{bname}｜{len(sectors)}セクター｜調整後価格（{unit}）')
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(tz).date()
    try:
        schedule=market_schedule(calendar,tz,str(today)); closed=schedule.index[schedule.market_close+pd.Timedelta(minutes=20)<=now]
        if not len(closed): raise ValueError('取引日カレンダーが空です')
    except Exception as e: st.error(f'取引日カレンダーの取得エラー：{e}'); return
    expected=closed[-1]
    with st.spinner('市場とセクターの確定日足を取得中…'):
        data,errors,fetch_info,native_weeks=download_prices(tuple([benchmark,*sectors]),str(expected.date()),schedule)
    if benchmark not in data: st.error(f'{benchmark}の価格を取得できません。再取得してください。'); return
    observed=data[benchmark].index.intersection(closed)
    if observed.empty: st.error('市場の確定足がありません'); return
    asof=observed[-1]; sessions=closed[closed<=asof]
    market_raw=align(data[benchmark],sessions); market_df=safe_prices(market_raw); mx=indicators(market_df); mw=weekly_bars(market_df,schedule,asof)
    market_cloud,mc_used,mc_note=verified_weekly_history(mw,native_weeks.get(benchmark),schedule,asof,observed=market_df)
    mc=indicators(market_cloud)
    market_quality={**history_diagnostics(market_raw,market_cloud,asof),'日足由来の週足有効本数':int(mw.Close.count()),'直接週足補助本数':mc_used,'直接週足照合':mc_note,'週足雲上限':last(mc['雲上']),'週足雲下限':last(mc['雲下']),'市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし',**fetch_info.get(benchmark,{})}
    st.info(f'市場の取得済み確定日足：{asof.date()}｜予定上の最新確定足：{expected.date()}（取引終了20分後から対象）')
    if asof!=expected: st.warning('市場データの更新が遅れています。最新の相場を示すものではありません。')
    if market_df.attrs.get('price_alert_dates'):
        st.warning('市場ETFに未解決の価格急変：'+ '、'.join(market_df.attrs['price_alert_dates'][-5:])+'。急変以前はRS・指標計算から除外しています。')
    rows=[]; details={}; aligned={}
    for t,name in sectors.items():
        if t not in data: rows.append({'ETF':t,'セクター':name,'状態':'データ不足・比較対象外',**fetch_info.get(t,{})}); continue
        d=align(data[t],sessions); aligned[t]=safe_prices(d)
        result=evaluate(d,market_df,schedule,asof,native_week=native_weeks.get(t)); result[0].update(fetch_info.get(t,{})); details[t]=result; rows.append({'ETF':t,'セクター':name,**result[0]})
    summary=fill_missing_report(pd.DataFrame(rows)); rankcol=f'{lookback}日RS(%)'
    if rankcol not in summary: summary[rankcol]=np.nan
    summary=summary.sort_values(rankcol,ascending=False,na_position='last').reset_index(drop=True)
    valid=summary.loc[summary[rankcol].notna(),'ETF'].tolist()
    if len(valid)!=len(sectors): st.warning(f'比較可能：{len(valid)}/{len(sectors)}業種。全業種の順位ではありません。欠損銘柄は順位から除外します。')
    with st.expander('データ取得・週足の雲の診断',expanded=bool(len(qualified(summary))<len(summary))):
        st.caption('日米共通：6年取得 → repair=Trueで再取得 → 欠損日限定再取得 → 既知の東証欠損日を公式OHLCで照合 → 直接週足を未調整OHLC・近傍週・調整係数で照合。未確認の価格は推測で補いません。')
        st.write('**市場ETFの取得・品質診断**'); st.dataframe(pd.DataFrame([{'ETF':benchmark,**market_quality}]),hide_index=True,use_container_width=True)
        st.write('**セクターの取得・品質診断**')
        diagcols=['ETF','セクター','RS比較可否','正式ステージ判定','基準日一致','日足開始日','日足有効本数','週足予定本数','週足有効本数','週足雲計算区間有効本数','週足雲診断','日足由来の週足有効本数','補助前の雲診断','直接週足補助本数','直接週足照合','直接週足取得','雲計算区間欠損週','直近欠損日（最大10）','価格急変要確認（倍率1.4以上・最大5日）','初回価格急変日','価格品質・銘柄','銘柄価格急変日','市場価格急変日','RS比率急変日','RS直近252日有効本数','RS20日検算差','公式分割情報','分割照合・修復結果','分割前後公式照合本数','分割前後補正前倍率','分割前後採用後倍率','カレンダー外日足数','カレンダー外日足日（最大5）','欠損日限定復旧本数','東証公式補助本数','東証公式補助出典','欠損日限定復旧詳細','欠損日限定未復旧','取得方式','個別再取得実施','取得時の注記']
        st.dataframe(summary[[k for k in diagcols if k in summary]],hide_index=True,use_container_width=True)
        st.caption('週足雲の52本区間は26週前までの52確定週。欠損週を削除して期間を詰めません。価格の1.4倍以上または逆数以下の急変・日中高安比1.4以上は警戒目安（実際の急変も含む）。未解決区間は指標から除外します。')
        st.markdown('[1306・1629の分割に関する公式資料](https://nextfunds.jp/news/2026/pd_260330a.html) ｜ [2025年10月24日 東証株式相場表 p.1-172]('+JPX_REFERENCE_URL+')')
        st.caption('日本株の既知の欠損日についてだけ公式相場表のOHLCを内蔵し、前日終値・前後調整係数と一致するときに補助します。その他の日は共通復旧処理を使います。'); st.markdown('[2025年12月17日 東証株式相場表 p.1-172]('+JPX_SECOND_URL+')'); split_quality_view(data)
        market_diag={'ETF':benchmark,'セクター':'市場ETF',**market_quality}; export=pd.concat([pd.DataFrame([market_diag]),summary[[k for k in diagcols if k in summary]]],ignore_index=True); st.download_button('データ品質診断CSV（市場ETFを含む）',export.to_csv(index=False).encode('utf-8-sig'),f'quality_{market}.csv','text/csv')
    if errors:
        with st.expander('取得エラー'): st.write(errors)
    a,b,c,e,d=st.tabs(['① 市場とセクター','② 指標と週足の壁','③ セクター内の個別株','④ 自動分析レポート','⑤ ChatGPTに相談（任意）'])
    with a:
        st.subheader('市場全体の現在地'); wm=mw.Close.rolling(30).mean(); delta=last(wm.diff(4)); dd=last((mx.Close/mx.High.rolling(252).max()-1)*100)
        p,q,r,s=st.columns(4); p.metric('市場20営業日',fmt(ret(mx.Close,20),suffix='%',signed=True)); q.metric('30週線',fmt(last(wm))); r.metric('30週線4週上昇率',fmt(slope_pct(last(wm),delta),3,'%',True)); s.metric('252日高値から',fmt(dd,suffix='%'))
        if all(map(finite,[last(mw.Close),last(wm),delta])):
            if last(mw.Close)<last(wm) and delta<0: st.warning('市場は週足で弱い状態です。')
            elif last(mw.Close)>last(wm) and delta>0: st.success('市場は週足で上昇基調です。')
            else: st.info('市場の週足は移行中、または条件が混在しています。')
        st.plotly_chart(price_chart(market_df,'市場全体｜日足',unit),use_container_width=True)
        with st.expander('市場ETFの週足・一目均衡表'):
            mw_chart=mw.copy()
            if mc_used: mw_chart['補助雲A']=mc['雲A'].reindex(mw.index); mw_chart['補助雲B']=mc['雲B'].reindex(mw.index)
            st.plotly_chart(price_chart(mw_chart,'市場全体｜確定週足',unit,True),use_container_width=True)
            st.caption(f'週足雲上限 {fmt(last(mc["雲上"]))}｜週足雲下限 {fmt(last(mc["雲下"]))}｜雲計算区間 {market_quality["週足雲計算区間有効本数"]}/52週')
        st.subheader(f'{len(sectors)}セクターの比較'); st.caption('RSは市場に対する価格比の変化率です。市場との差は騰落率の単純な差で、RSとは異なります。')
        if valid:
            ranked=summary[summary[rankcol].notna()].copy(); labels=ranked['セクター']+' '+ranked.ETF.str.replace('.T','',regex=False)
            fig=go.Figure(go.Bar(x=ranked[rankcol],y=labels,orientation='h',marker_color=['#d62728' if x>=0 else '#16834a' for x in ranked[rankcol]],text=ranked[rankcol].map(lambda x:f'{x:+.2f}%'),textposition='outside',cliponaxis=False))
            fig.update_yaxes(autorange='reversed'); fig.add_vline(x=0,line_color='#777'); fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig,f'{lookback}営業日 RS順位',max(390,34*len(valid)+130),'業種'),use_container_width=True)
            st.write('**RS上位：**'+'、'.join(sectors[t] for t in valid[:3]))
        cols=['ETF','セクター','状態','RS比較可否','正式ステージ判定','18条件成立','18条件未成立','18条件不明','30週線4週上昇率(%)',rankcol,'市場との差(ポイント)','日足雲状況','雲までATR','CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化','20日平均売買代金（概算）','データ最終日']
        st.dataframe(summary[[k for k in cols if k in summary]],hide_index=True,use_container_width=True)
        with st.expander('全業種の詳細数値'): st.dataframe(summary,hide_index=True,use_container_width=True)
        st.download_button('セクター比較CSVを保存',summary.to_csv(index=False).encode('utf-8-sig'),f'sectors_{market}.csv','text/csv')
        st.markdown('**RSラインの比較（全セクター）**')
        ratios={sectors[t]:rs_ratio(aligned[t].Close.reindex(market_df.index),market_df.Close) for t in valid}
        panel,base,omitted=rs_panel(ratios,market_df.index,rs_days,common_start=True)
        if len(panel.columns):
            st.plotly_chart(rs_plot(panel,ratios,'全業種の相対強度',base,False,560),use_container_width=True)
            st.caption(f'指定 {rs_days}営業日｜実表示 {len(panel)}営業日｜共通基準日 {base.date()}｜最終日 {panel.index[-1].date()}｜全線が同一日の100から開始。RS=価格比の変化、上昇線は市場より強い。')
            rolling=pd.DataFrame({name:rolling_rs(r,lookback).reindex(panel.index) for name,r in ratios.items() if name in panel})
            fig2=go.Figure()
            for name in rolling: fig2.add_trace(go.Scatter(x=rolling.index,y=rolling[name],name=name,connectgaps=False))
            fig2.add_hline(y=0,line_dash='dash',line_color='#999')
            st.plotly_chart(style(fig2,f'{lookback}営業日RSの推移（順位表と同じ計算）',500,'RS（%）'),use_container_width=True)
            for name in rolling: panel[f'{name} {lookback}営業日RS(%)']=rolling[name]
            st.download_button('全セクターRSラインのCSV',panel.to_csv(index_label='日付').encode('utf-8-sig'),f'rs_{market}.csv','text/csv')
        else: st.warning('指定期間の共通基準日から表示できるRSラインがありません。短い期間をお試しください。')
        rs_coverage_view(ratios,market_df.index,rs_days,base if len(panel.columns) else None)
        if omitted: st.warning('基準日・最終日不足／急変で表示対象外：'+'、'.join(omitted)+'。順位とグラフの表示対象は異なる場合があります。')
        st.write('市場より底堅い＝市場より下がりにくい場合も含みます。状態はv3.3の18条件判定です。暫定区分は正式判定と分離しています。旧4/5条件は詳細数値に保存しています。④に自動分析があります。')
        rank_chart(summary,'30週線4週上昇率(%)','30週移動平均線の4週間上昇率',key='main_slope')
        matrix_chart(summary,key='main_matrix')
        progression_chart(summary,key='main_progress')
    with b:
        if not details: st.warning('セクターデータなし')
        else:
            t=st.selectbox('確認するセクター',list(details),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'detail_{market}')
            row,x,w,dc,wc=details[t]; st.subheader(f'{sectors[t]}｜{row["状態"]}'); st.write(explain(row))
            detail_report(row,unit)
            st.markdown('**旧判定：改善初期の4条件**'); checks_view(DAILY,dc)
            rs_detail(x.Close,{f'対{bname}':market_df.Close},'市場に対するRSライン',rs_days,f'detail_{market}_{t}')
            st.plotly_chart(price_chart(aligned[t],'日足｜20・50・200日線と雲',unit),use_container_width=True)
            st.markdown('**旧判定：第2ステージ初期の週足5条件（参考）**'); checks_view(WEEKLY,wc)
            st.plotly_chart(price_chart(w,'確定週足｜30週線と雲',unit,True),use_container_width=True)
            if finite(row['週足雲上限']) and finite(row['週終値']) and row['週足雲上限']>row['週終値']:
                st.warning(f"週足雲上限まで {fmt(row['週足雲上限']-row['週終値'])}{unit}。上に抵抗があります。")
            st.caption(f"日足の雲：{row['日足雲状況']}｜雲上限との距離（雲内は0）：{fmt(row['雲までATR'],suffix=' ATR')}｜確定週最終日：{row['確定週最終日']}")
            for f in flow_charts(x): st.plotly_chart(f,use_container_width=True)
            st.write('CMF20は出来高と終値位置から見た売買圧力。OBVは上昇日と下落日の出来高の累積差、A/Dは終値位置を加味した累積売買圧力です。ETF自体の出来高であり、業種への実際の資金流入額ではありません。')
    stock_table=pd.DataFrame(); stock_details={}; stock_sector=None
    with c:
        preferred=[t for t in valid if preferred_row(details[t][0])]
        show_all=st.checkbox('改善条件外の業種も調査する（参考）',value=False,key=f'all_{market}')
        options=valid if show_all else preferred
        if not options: st.info('改善初期・第2ステージ初期のセクターがありません。参考調査は上のチェックを選択してください。')
        else:
            stock_sector=st.selectbox('個別株を探すセクター',options,format_func=lambda t:f'{t}｜{sectors[t]}',key=f'stocksector_{market}')
            st.caption('候補は買いの推奨ではありません。個別株の分析も同じ基準日を使用します。')
            if st.button('このセクターの個別株を探索',key=f'run_{market}'):
                st.session_state[f'run_sector_{market}']=stock_sector
            if st.session_state.get(f'run_sector_{market}')==stock_sector:
                chosen=stock_sector; names={}; auto=[]; known={}; source=''
                if market=='日本株':
                    with st.spinner('JPXの上場銘柄一覧を取得中…'):
                        universe,url,err=jpx_universe()
                    if err: st.warning('JPX一覧取得に失敗しました。手入力またはCSVで探索できます。'); st.caption(err[:500])
                    else:
                        known=dict(zip(universe.Ticker,universe.SectorETF)); names=dict(zip(universe.Ticker,universe['名称']))
                        auto=universe.loc[universe.SectorETF==chosen,'Ticker'].head(limit).tolist(); source='JPXの17業種分類・規模区分優先（ETF実保有一覧ではない）'
                        st.caption('JPXの月末上場銘柄一覧から同業種の代表銘柄を抽出。全銘柄・実際のETF保有銘柄を網羅するものではありません。'); st.markdown(f'[出典：JPX上場銘柄一覧]({JPX_PAGE})')
                else:
                    with st.spinner('ETF上位保有銘柄を取得中…'): auto=top_holdings(chosen,limit)
                    source='Yahoo Finance ETF上位保有銘柄（取得できた範囲）'
                    if not auto: st.warning('ETF構成銘柄を取得できません。手入力またはCSVを利用してください。')
                entered=[]; invalid=[]
                for v in re.split(r'[,、;\s]+',manual.strip()):
                    if not v: continue
                    t=normalize_ticker(v,market)
                    if t: entered.append(t)
                    else: invalid.append(v)
                csv=[]
                if upload is not None:
                    try:
                        try: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='utf-8-sig')
                        except UnicodeDecodeError: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='cp932')
                        if not {'Ticker','SectorETF'}.issubset(u.columns): raise ValueError('Ticker,SectorETF列が必要')
                        for _,rr in u.dropna(subset=['Ticker','SectorETF']).iterrows():
                            if normalize_ticker(rr.SectorETF,market)==chosen:
                                t=normalize_ticker(rr.Ticker,market)
                                if t: csv.append(t)
                    except Exception as e: st.error(f'CSV読込エラー：{e}')
                sample=pd.DataFrame({'Ticker':['7203','7267','7201'] if market=='日本株' else ['XOM','CVX','COP'],'SectorETF':['1622']*3 if market=='日本株' else ['XLE']*3})
                st.download_button('銘柄CSVの入力例',sample.to_csv(index=False).encode('utf-8-sig'),f'candidate_{market}.csv','text/csv')
                if invalid: st.warning('形式が正しくないコード：'+'、'.join(invalid))
                all_t=list(dict.fromkeys([*auto,*csv,*entered])); wrong=[t for t in all_t if t in known and known[t]!=chosen]
                if wrong: st.warning('JPX分類で別業種の銘柄を除外：'+'、'.join(wrong))
                all_t=[t for t in all_t if t not in wrong and t not in sectors and t!=benchmark]
                if len(all_t)>100: st.warning('通信負荷を抑えるため、1回の探索を先頭100銘柄に制限します。')
                tickers=tuple(all_t[:100]); st.caption(f'自動候補 {len(auto)}件／CSV {len(csv)}件／手入力 {len(entered)}件／実際の探索 {len(tickers)}件。所属不明の手入力・CSV銘柄は参考比較です。')
                if not tickers: st.info('左の入力欄に銘柄コードを追加してください。')
                else:
                    with st.spinner(f'{len(tickers)}銘柄の価格を取得中…'): prices,stock_errors,stock_fetch,stock_weekly=download_prices(tickers,str(expected.date()),schedule)
                    stock_rows=[]
                    for t in tickers:
                        membership='JPX業種確認' if t in known else 'ETF上位保有' if t in auto and market=='米国株' else '所属未確認（参考）'
                        base={'銘柄':t,'名称':names.get(t,''),'セクターETF':chosen,'所属':membership}
                        if t not in prices: stock_rows.append({**base,'状態':'データ不足・比較対象外',**stock_fetch.get(t,{})}); continue
                        raw=align(prices[t],sessions); result=evaluate(raw,market_df,schedule,asof,aligned[chosen],native_week=stock_weekly.get(t)); result[0].update(stock_fetch.get(t,{})); stock_details[t]=(raw,result)
                        stock_rows.append({**base,**result[0]})
                    stock_table=fill_missing_report(pd.DataFrame(stock_rows))
                    if '20日対セクターRS(%)' in stock_table: stock_table=stock_table.sort_values(['20日対セクターRS(%)','20日RS(%)'],ascending=False,na_position='last')
                    cols=['銘柄','名称','所属','状態','20日対セクターRS(%)','20日RS(%)','終値','20日線','50日線','18条件成立','18条件未成立','18条件不明','週終値','30週線','30週線4週上昇率(%)','日足雲状況','週足雲','週出来高比','データ最終日']
                    st.dataframe(stock_table[[k for k in cols if k in stock_table]],hide_index=True,use_container_width=True)
                    st.download_button('個別株の詳細CSV',stock_table.to_csv(index=False).encode('utf-8-sig'),f'stocks_{chosen}.csv','text/csv')
                    if stock_details:
                        pick=st.selectbox('詳しく見る銘柄',[t for t in stock_table['銘柄'] if t in stock_details],key=f'pick_{market}_{chosen}',format_func=lambda t:f'{t} {names.get(t,"")}')
                        raw,(row,x,w,dc,wc)=stock_details[pick]; st.write(f'**{row["状態"]}**｜対業種RS20日 {fmt(row["20日対セクターRS(%)"],suffix="%",signed=True)}'); st.write(explain(row)); detail_report(row,unit)
                        rs_detail(x.Close,{'対セクター':aligned[chosen].Close,f'対{bname}':market_df.Close},'個別株の相対強度',rs_days,f'stock_{market}_{pick}')
                        st.plotly_chart(price_chart(safe_prices(raw),f'{pick}｜日足',unit),use_container_width=True)
                        st.plotly_chart(price_chart(w,f'{pick}｜確定週足',unit,True),use_container_width=True)
                        with st.expander('旧判定：個別株の週足5条件（参考）'): checks_view(WEEKLY,wc)
                    if stock_errors:
                        with st.expander('取得できない個別株'): st.write(stock_errors)
                    st.caption('候補元：'+source)
    with e:
        auto_report(summary,stock_table,mx,mw,unit,asof,expected,market)
    with d:
        st.subheader('ChatGPTに渡す相談文（任意）'); st.write('下のコード枠のコピーアイコンでコピーし、ChatGPTへ貼り付けてください。')
        if not details: st.warning('相談用データなし')
        else:
            options=list(details); default=stock_sector if stock_sector in options else next((t for t in valid if preferred_row(details[t][0])),options[0])
            selected=st.selectbox('相談するセクター',options,index=options.index(default),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'chat_{market}')
            stock_report='個別株：指定なし'
            if selected==stock_sector and not stock_table.empty:
                pick=st.selectbox('相談する個別株（任意）',['指定しない',*stock_table['銘柄'].tolist()],key=f'chatstock_{market}_{selected}')
                if pick!='指定しない': stock_report=report_row(stock_table.loc[stock_table['銘柄']==pick].iloc[0].to_dict())
            else:
                pick=st.text_input('個別株コード（任意・未比較）',key=f'chatmanual_{market}_{selected}')
                if pick: stock_report=f'個別株 {pick}（価格未取得）'
            report='\n'.join([f'【{market}市場・セクター改善の相談 v{VERSION}】',f'分析日：{asof.date()}／予定最新確定日：{expected.date()}／通貨：{unit}',
                f'市場 {bname}｜日終値 {fmt(last(mx.Close))}｜週終値 {fmt(last(mw.Close))}｜20日 {fmt(ret(mx.Close,20),suffix="%",signed=True)}｜30週線 {fmt(last(mw.Close.rolling(30).mean()))}｜30週線4週変化 {fmt(last(mw.Close.rolling(30).mean().diff(4)),signed=True)}｜252日高値から {fmt(last((mx.Close/mx.High.rolling(252).max()-1)*100),suffix="%")}',
                '【市場ETFの取得・品質診断】',report_row({**market_quality,'市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし'}),f'【{len(sectors)}セクターの状況】比較可能 {len(valid)}業種',*[report_row(r.to_dict()) for _,r in summary.iterrows()],
                '【選択セクター】',f'{selected} {sectors[selected]}',report_row(details[selected][0]),stock_report,
                '【ChatGPTへのお願い】', 'このデータだけを使い、初心者向けの自然な日本語で最初に結論を説明してください。市場全体、業種の改善、RS・CMF・OBV・A/D、週足の抵抗、第2ステージ成立・未成立条件を分けてください。データ不足や日付不一致を明記し、資金流入や利益を保証せず、事実と解釈を区別してください。'])
            st.code(report,language=None); st.download_button('相談文をテキストで保存',report.encode('utf-8'),f'consult_{market}.txt','text/plain')
    with st.expander('判定ルールと注意点'):
        st.write('v3：RS4・株価2・長期4・売買圧力6・高値出来高2の計18条件。RS4、株価2、長期4が成立すると第2ステージの形、高値突破で追加確認、18条件成立で全条件成立。旧日足4・週足5条件も参考として保存。独自スクリーニングであり一般的な第2ステージの全定義ではありません。')
        st.write('出来高は直前10通常週（5営業日・短縮なし）平均の1.5倍。短い週は正式条件を不明とし、時間補正比は参考。照合済みの実データ以外で欠損を補完しません。RSは必要期間がそろえば比較でき、週足雲の不足だけで除外しません。暫定区分は正式判定ではありません。')
        st.write('日足は取引カレンダーの終了20分後を対象とします。祝日や米国短縮取引も考慮します。週足は予定された最終営業日までのデータを使用します。カレンダーの臨時変更や価格提供元の遅れはあり得ます。欠損を前日価格で補いません。未解決の価格急変以前は判定・RSから除外します。')
        st.write('RSは配当・分割調整後のETF価格比です。全表示線は同じ基準日の100を使用し、RS20・50日線は表示前の履歴から計算します。価格は実際の現在の注文価格とは異なる場合があります。日本の業種ETFには売買が少ないものもあるため、出来高条件やCMFなどを過信しないでください。平均売買代金は調整後終値×出来高による概算で、実際の取引代金ではありません。')
        st.write('週足一目均衡表は26本先行表示された雲をその日付で照合します。雲の両線がそろわない場合は判定しません。条件の成立数は上昇確率ではなく、将来の利益は保証されません。')
        st.write('個別株の自動候補は最新の公開分類・保有情報から抽出し、過去時点の銘柄構成を再現するバックテストではありません。')


if __name__=='__main__': main()
