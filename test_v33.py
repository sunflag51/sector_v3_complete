"""Offline v3.3 regression tests with synthetic surrounding prices.
Only event-day official OHLC is real; these are not live integration tests.
"""
import unittest
import numpy as np
import pandas as pd
from test_v31 import app, fixture, yf


def split_fixture(ticker):
    cal,a,m=fixture()
    # Set smoothly varying synthetic baseline to approximate official scale.
    f=.98
    a=a.copy(); a[app.COLS[:4]]*=app.SPLIT_ANCHORS[ticker]['2026-03-27'][3]/a.loc['2026-03-27','Close']
    for d,v in app.SPLIT_ANCHORS[ticker].items():
        a.loc[d,app.COLS]=v
    raw=a.copy(); raw['Adj Close']=raw.Close*f; raw['Dividends']=0.; raw['Stock Splits']=0.
    raw.loc['2026-04-01','Stock Splits']=app.KNOWN_SPLITS[ticker][1]
    adj=a.copy(); adj[app.COLS[:4]]*=f
    return cal,adj,m,raw


class Tests33(unittest.TestCase):
    def test_both_official_splits_two_discontinuities(self):
        for ticker in app.KNOWN_SPLITS:
            cal,correct,m,raw=split_fixture(ticker); R=app.KNOWN_SPLITS[ticker][1]
            broken=correct.copy(); broken.loc['2026-03-30':'2026-03-31',app.COLS[:4]]/=R
            self.assertEqual(len(app.price_jumps(broken)),2)
            fixed,ok,why=app.normalize_known_split(broken,ticker,raw)
            self.assertTrue(ok,why); self.assertFalse(len(app.price_jumps(fixed)))
            pd.testing.assert_frame_equal(fixed[app.COLS[:4]],correct[app.COLS[:4]],check_dtype=False)
            row,*_=app.evaluate(m,fixed,cal,cal.index[-1]); self.assertEqual(row['RS直近252日有効本数'],252)
            self.assertEqual(app.quality_score(fixed,cal,cal.index[-1])[4],52)
            self.assertAlmostEqual(app.ret(app.rs_ratio(m.Close,fixed.Close),20),row['20日RS(%)'])

    def test_old_regime_normalization_and_volume_unknown(self):
        for ticker in app.KNOWN_SPLITS:
            cal,correct,m,raw=split_fixture(ticker); R=app.KNOWN_SPLITS[ticker][1]
            broken=correct.copy(); broken.loc[broken.index<app.SPLIT_EX_DATE,app.COLS[:4]]*=R
            fixed,ok,why=app.normalize_known_split(broken,ticker,raw)
            self.assertTrue(ok,why); self.assertTrue(fixed.loc[fixed.index<app.SPLIT_EX_DATE,'Volume'].isna().all())
            self.assertTrue(fixed.loc[fixed.index>=app.SPLIT_EX_DATE,'Volume'].notna().all())
            np.testing.assert_allclose(fixed.Close,correct.Close)
            row,*_=app.evaluate(fixed,m,cal,cal.index[-1]); self.assertTrue(np.isfinite(row['200日線'])); self.assertTrue(np.isfinite(row['週足雲上限']))

    def test_already_adjusted_not_adjusted_twice(self):
        for ticker in app.KNOWN_SPLITS:
            cal,correct,m,raw=split_fixture(ticker)
            out,ok,why=app.normalize_known_split(correct,ticker,raw)
            self.assertFalse(ok); self.assertIn('倍率変更不要',why); pd.testing.assert_frame_equal(out,correct)

    def test_refuses_unverified_data(self):
        cal,correct,m,raw=split_fixture('1306.T'); broken=correct.copy(); broken.loc['2026-03-30':'2026-03-31',app.COLS[:4]]/=10
        for other in (None,raw.drop('2026-04-01'),raw.assign(Dividends=1.)):
            out,ok,_=app.normalize_known_split(broken,'1306.T',other); self.assertFalse(ok); pd.testing.assert_frame_equal(out,broken)
        bad=broken.copy(); bad.loc['2026-03-30',app.COLS[:4]]*=2
        self.assertFalse(app.normalize_known_split(bad,'1306.T',raw)[1])
        bad=broken.copy(); bad.loc['2026-03-30','High']*=1.03
        self.assertFalse(app.normalize_known_split(bad,'1306.T',raw)[1])
        bad=broken.copy(); bad.loc[:'2025-10-01',app.COLS[:4]]*=2
        self.assertFalse(app.normalize_known_split(bad,'1306.T',raw)[1])

    def test_new_official_finance_gap(self):
        cal,a,m=fixture(); t=app.JPX_SECOND_DATE; prev=cal.index[cal.index<t][-1]
        a[app.COLS[:4]]*=33370*.97/a.loc[prev,'Close']
        raw=a.drop(t).copy(); raw[app.COLS[:4]]/= .97; raw['Adj Close']=a.drop(t).Close; raw['Dividends']=0.; raw['Stock Splits']=0.
        result,ok,why=app.official_gap_patch(a.drop(t),raw,'1632.T',t,cal)
        self.assertTrue(ok,why); self.assertAlmostEqual(result.loc[t,'Close'],33540*.97); self.assertTrue(np.isnan(result.loc[t,'Volume']))
        row,*_=app.evaluate(app.align(result,cal.index),m,cal,cal.index[-1]); self.assertEqual(row['週足雲計算区間有効本数'],52)
        raw.loc[prev,'Close']*=2; self.assertFalse(app.official_gap_patch(a.drop(t),raw,'1632.T',t,cal)[1])

    def test_download_fallback_without_repair_dependency(self):
        cal,correct,m,raw=split_fixture('1306.T'); broken=correct.copy(); broken.loc['2026-03-30':'2026-03-31',app.COLS[:4]]/=10
        old_download=getattr(yf,'download',None); old_ticker=getattr(yf,'Ticker',None)
        yf.download=lambda *args,**kw:broken
        class Ticker:
            def __init__(self,t): pass
            def history(self,**kw):
                if kw.get('repair'): raise ModuleNotFoundError("No module named 'scipy'")
                z=broken if kw.get('auto_adjust') else raw
                if 'start' in kw: z=z.loc[kw['start']:]
                if 'end' in kw: z=z.loc[z.index<pd.Timestamp(kw['end'])]
                return z
        yf.Ticker=Ticker
        try:
            data,err,diag,native=app.download_prices(('1306.T',),str(cal.index[-1].date()),cal)
            self.assertFalse(err); self.assertIn('照合済み',diag['1306.T']['分割照合・修復結果']); self.assertIn('scipy',diag['1306.T']['取得時の注記'])
            self.assertFalse(len(app.price_jumps(data['1306.T']))); self.assertEqual(diag['1306.T']['分割前後公式照合本数'],4)
            self.assertEqual(app.quality_score(data['1306.T'],cal,cal.index[-1])[4],52)
        finally: yf.download=old_download; yf.Ticker=old_ticker

    def test_rs_common_date_with_partial_coverage(self):
        cal,a,m=fixture(); r=app.rs_ratio(a.Close,m.Close); partial=r.copy(); partial.iloc[:-160]=np.nan
        p,base,omitted=app.rs_panel({'A':r,'B':partial},r.index,252,True)
        self.assertEqual(len(p),160); self.assertEqual(base,r.index[-160]); self.assertFalse(omitted); self.assertEqual(p.A.iloc[0],100); self.assertEqual(p.B.iloc[0],100)
        self.assertAlmostEqual(app.rolling_rs(partial,20).iloc[-1],app.ret(r,20))

if __name__=='__main__': unittest.main()
