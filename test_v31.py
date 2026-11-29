"""Offline regression tests; no network, no real market values."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Import calculation code even on machines without Streamlit or yfinance.
class Dummy:
    def __call__(self,*a,**k): return self
    def __getattr__(self,n): return self
    def __enter__(self): return self
    def __exit__(self,*a): pass
st=types.ModuleType('streamlit'); st.cache_data=lambda **kw:lambda f:f
st.__getattr__=lambda name:Dummy()
st.columns=lambda n:[Dummy() for _ in range(n)]
st.selectbox=lambda label,options,**kwargs:options[0]
yf=types.ModuleType('yfinance'); mc=types.ModuleType('pandas_market_calendars')
for n,m in [('streamlit',st),('yfinance',yf),('pandas_market_calendars',mc)]: sys.modules[n]=m
spec=importlib.util.spec_from_file_location('app',Path(__file__).with_name('main.py')); app=importlib.util.module_from_spec(spec); spec.loader.exec_module(app)

def fixture(hours=6.5, short=False):
    ix=pd.bdate_range('2023-01-02','2026-11-27'); ix=ix.delete(-5) if short else ix
    op=ix.tz_localize('UTC')+pd.Timedelta(hours=9); cl=op+pd.Timedelta(hours=hours)
    if short: cl=cl[:-1].append(pd.DatetimeIndex([op[-1]+pd.Timedelta(hours=hours-2)]))
    cal=pd.DataFrame({'market_open':op,'market_close':cl},index=ix)
    t=np.arange(len(ix),dtype=float); v=100*np.exp(.0003*t+.0000006*t*t)
    market=100*np.exp(.0002*t)
    def bars(c): return pd.DataFrame({'Open':c*.994,'High':c*1.005,'Low':c*.98,'Close':c,'Volume':1000+t},index=ix)
    return cal,bars(v),bars(market)

class Tests(unittest.TestCase):
    def test_full_same_rules(self):
        for hours in (5.5,6.5):
            cal,a,m=fixture(hours); end=cal.index[-1]; row,x,w,*_=app.evaluate(a,m,cal,end)
            self.assertTrue(np.isfinite(row['週足雲上限'])); self.assertEqual(row['正式ステージ判定'],'判定可能'); self.assertEqual(row['RS比較可否'],'比較可能')
            self.assertEqual(sum(row[k] for k in ['18条件成立','18条件未成立','18条件不明']),18)
            self.assertAlmostEqual(row['30週線4週上昇率(%)'],100*(w.Close.rolling(30).mean().iloc[-1]/w.Close.rolling(30).mean().iloc[-5]-1))
            self.assertTrue(row['通常週']); self.assertEqual(row['週足雲計算区間有効本数'],52)
    def test_short_week(self):
        cal,a,m=fixture(short=True); row,*_=app.evaluate(a,m,cal,cal.index[-1]); self.assertFalse(row['通常週']); self.assertEqual(row['週営業日'],4)
        self.assertEqual(row['条件：'+app.GROUPS['高値・出来高'][1]],'不明'); self.assertTrue(np.isfinite(row['時間補正出来高比']))
    def test_short_history_and_verified_weekly(self):
        cal,a,m=fixture(); end=cal.index[-1]; full=app.weekly_bars(a,cal,end); limited=a.tail(260)
        row,*_=app.evaluate(limited,m,cal,end); self.assertEqual(row['RS比較可否'],'比較可能'); self.assertEqual(row['正式ステージ判定'],'保留'); self.assertTrue(np.isnan(row['週足雲上限'])); self.assertEqual(row['条件：週終値が週足雲上限より上'],'不明'); self.assertTrue(np.isfinite(row['暫定進行区分']))
        row2,x,w,*_=app.evaluate(limited,m,cal,end,native_week=full); self.assertGreater(row2['直接週足補助本数'],0); self.assertEqual(row2['正式ステージ判定'],'判定可能'); self.assertTrue(np.isfinite(row2['週足雲上限'])); self.assertAlmostEqual(row2['週足雲上限'],app.last(app.indicators(full)['雲上'])); self.assertEqual(row2['通常週基準出来高比'],row['通常週基準出来高比']); app.price_chart(w,'test','円',True)
        bad=full.copy(); bad[app.COLS[:4]]*=2
        row3,*_=app.evaluate(limited,m,cal,end,native_week=bad); self.assertEqual(row3['直接週足補助本数'],0); self.assertEqual(row3['正式ステージ判定'],'保留')
    def test_historical_gap(self):
        cal,a,m=fixture(); end=cal.index[-1]; full=app.weekly_bars(a,cal,end); gap=a.copy(); gap.loc[full.index[-60],app.COLS]=np.nan
        row,*_=app.evaluate(gap,m,cal,end); self.assertEqual(row['週足雲計算区間有効本数'],51); self.assertEqual(row['RS比較可否'],'比較可能'); self.assertTrue(np.isnan(row['週足雲上限']))
        row2,*_=app.evaluate(gap,m,cal,end,native_week=full); self.assertEqual(row2['直接週足補助本数'],1); self.assertTrue(np.isfinite(row2['週足雲上限']))
    def test_stale_no_rank(self):
        cal,a,m=fixture(); end=cal.index[-1]; a.loc[end]=np.nan; row,*_=app.evaluate(a,m,cal,end)
        self.assertEqual(row['RS比較可否'],'データ不足'); self.assertEqual(row['18条件不明'],18); self.assertFalse(row['基準日一致'])
    def test_retry(self):
        cal,a,m=fixture(); end=cal.index[-1]; yf.download=lambda *args,**kw:a.tail(260)
        class Ticker:
            def __init__(self,t): pass
            def history(self,**kw): return a
        yf.Ticker=Ticker
        data,err,diag,native=app.download_prices(('XLP',),str(end.date()),cal)
        self.assertFalse(err); self.assertEqual(len(data['XLP']),len(a)); self.assertTrue(diag['XLP']['個別再取得実施']); self.assertFalse(native)
    def test_report_and_charts(self):
        cal,a,m=fixture(); end=cal.index[-1]; row,*_=app.evaluate(a.tail(260),m,cal,end)
        table=app.fill_missing_report(pd.DataFrame([{'ETF':'1621.T','セクター':'医薬品',**row},{'ETF':'missing','セクター':'欠損','状態':'データ不足・比較対象外'}])); self.assertEqual(len(app.comparable(table)),1); self.assertEqual(len(app.qualified(table)),0)
        self.assertIn('正式なステージ判定は保留',app.narrative(row,'円')); self.assertIn('対象外（ETF自身）',app.report_row(row)); app.matrix_chart(table); app.progression_chart(table); app.rank_chart(table,'30週線4週上昇率(%)','test'); app.flow_matrix(table); app.resistance_chart(row,'円','test')
        app.auto_report(table,pd.DataFrame(),app.indicators(m),app.weekly_bars(m,cal,end),'円',end,end,'日本株')
    def test_no_future_week(self):
        cal,a,m=fixture(); end=cal.index[-3]; w=app.weekly_bars(a.loc[:end],cal,end); self.assertLess(w.index[-1],end); self.assertEqual(w.index[-1],cal.index[-6])

if __name__=='__main__': unittest.main(verbosity=2)
