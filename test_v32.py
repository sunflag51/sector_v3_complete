"""v3.2 regression tests with synthetic prices; no external requests."""
import unittest
import numpy as np
import pandas as pd
from test_v31 import app, fixture, yf


def with_actions(d,factor=.95):
    raw=d.copy(); raw[app.COLS[:4]]/=factor
    raw['Adj Close']=d.Close; raw['Dividends']=0.; raw['Stock Splits']=0.
    return raw


class QualityAndRSTests(unittest.TestCase):
    def test_targeted_gap_patch(self):
        cal,a,m=fixture(); t=a.index[-300]; base=a.drop(t)
        out,ok,_=app.patch_daily(base,a.loc[t-pd.Timedelta(days=10):t+pd.Timedelta(days=10)],t)
        self.assertTrue(ok); pd.testing.assert_frame_equal(out,a,check_freq=False)
        out,ok,_=app.patch_daily(base,a*2,t); self.assertFalse(ok); self.assertNotIn(t,out.index)

    def test_raw_week_local_verification(self):
        cal,a,m=fixture(); end=cal.index[-1]; full=app.weekly_bars(a,cal,end); target=full.index[-60]
        gap=a.drop(target); raw=with_actions(gap); native=with_actions(full)
        adjusted=full.copy(); adjusted.loc[full.index[-100],app.COLS[:4]]*=1.03  # unrelated remote mismatch
        bundle={'adjusted':adjusted,'raw_daily':raw,'raw_weekly':native}
        row,*_=app.evaluate(app.align(gap,cal.index),m,cal,end,native_week=bundle)
        self.assertEqual(row['直接週足補助本数'],1)
        self.assertEqual(row['週足雲計算区間有効本数'],52)
        self.assertAlmostEqual(row['週足雲上限'],app.last(app.indicators(full)['雲上']))
        self.assertIn('OHLC不一致例',row['直接週足照合'])
        self.assertIn('出来高補完なし',row['直接週足照合'])

    def test_raw_week_refuse_distribution_or_wrong_scale(self):
        cal,a,m=fixture(); end=cal.index[-1]; full=app.weekly_bars(a,cal,end); target=full.index[-60]
        gap=a.drop(target); raw=with_actions(gap); native=with_actions(full)
        for variant in ('dividend','scale','inconsistent_high'):
            weekly=native.copy()
            if variant=='dividend': weekly.loc[target,'Dividends']=1.
            if variant=='scale': weekly.loc[:,app.COLS[:4]]*=2
            if variant=='inconsistent_high': weekly.loc[target,'High']=weekly.loc[target,'Low']
            row,*_=app.evaluate(app.align(gap,cal.index),m,cal,end,native_week={'raw_daily':raw,'raw_weekly':weekly})
            self.assertEqual(row['直接週足補助本数'],0,variant)
            self.assertFalse(np.isfinite(row['週足雲上限']))

    def test_official_reference_all_16(self):
        cal,a,m=fixture(); t=app.JPX_REFERENCE_DATE; prev=cal.index[cal.index<t][-1]
        self.assertEqual(len(app.JPX_REFERENCE),16)
        for ticker,(o,h,l,c,prior) in app.JPX_REFERENCE.items():
            # A simulated provider on the official pre-split scale, with
            # exactly the adjacent previous close and constant adjustment.
            d=a*(prior*.95/a.loc[prev,'Close']); d.Volume=a.Volume
            raw=with_actions(d.drop(t)); base=d.drop(t)
            out,ok,note=app.official_gap_patch(base,raw,ticker,t,cal)
            self.assertTrue(ok,(ticker,note)); self.assertAlmostEqual(out.loc[t,'Close'],c*.95)
            self.assertTrue(np.isnan(out.loc[t,'Volume'])); self.assertAlmostEqual(out.loc[t,'High'],h*.95)
            bad=raw.copy(); bad.loc[prev,'Close']*=2
            self.assertFalse(app.official_gap_patch(base,bad,ticker,t,cal)[1])
            bad=raw.copy(); bad.loc[cal.index[cal.index>t][0],'Adj Close']*=1.02
            self.assertFalse(app.official_gap_patch(base,bad,ticker,t,cal)[1])

    def test_official_gap_recovery_production_download(self):
        cal,a,m=fixture(); t=app.JPX_REFERENCE_DATE; prev=cal.index[cal.index<t][-1]
        d=a*(27595*.95/a.loc[prev,'Close']); d.Volume=a.Volume; gap=d.drop(t); raw=with_actions(gap)
        old_download=getattr(yf,'download',None); old_ticker=getattr(yf,'Ticker',None)
        yf.download=lambda *args,**kwargs:gap
        class Ticker:
            def __init__(self,ticker): pass
            def history(self,**kw):
                source=gap if kw.get('auto_adjust') else raw
                if 'start' in kw: source=source.loc[kw['start']:]
                if 'end' in kw: source=source.loc[source.index<pd.Timestamp(kw['end'])]
                return source
        yf.Ticker=Ticker
        try:
            data,err,diag,native=app.download_prices(('1621.T',),str(cal.index[-1].date()),cal)
            self.assertFalse(err); self.assertEqual(diag['1621.T']['東証公式補助本数'],1); self.assertIn(t,data['1621.T'].index)
            row,*_=app.evaluate(app.align(data['1621.T'],cal.index),m,cal,cal.index[-1])
            self.assertEqual(row['週足雲計算区間有効本数'],52); self.assertTrue(np.isfinite(row['週足雲上限']))
        finally:
            yf.download=old_download; yf.Ticker=old_ticker

    def test_split_discontinuity_both_market_and_asset(self):
        cal,a,m=fixture(); t=a.index[-25]
        broken=m.copy(); broken.loc[:t,app.COLS[:4]]*=10
        row,*_=app.evaluate(a,broken,cal,cal.index[-1]); self.assertTrue(np.isfinite(row['20日RS(%)'])); self.assertTrue(np.isnan(row['60日RS(%)'])); self.assertIn(str(a.index[-24].date()),row['市場価格急変日'])
        broken=a.copy(); broken.loc[:t,app.COLS[:4]]*=500
        row,*_=app.evaluate(broken,m,cal,cal.index[-1]); self.assertTrue(np.isnan(row['週足雲上限'])); self.assertEqual(row['正式ステージ判定'],'保留'); self.assertTrue(np.isnan(row['60日RS(%)']))
        clean=app.safe_prices(broken); self.assertTrue(clean.loc[:a.index[-24],'Close'].isna().all())
        self.assertTrue(np.isfinite(clean.Close.iloc[-1]))

    def test_rs_formula_chart_and_rolling_agree(self):
        cal,a,m=fixture(); ratio=app.rs_ratio(a.Close,m.Close); n=20
        row,*_=app.evaluate(a,m,cal,cal.index[-1])
        check=((1+app.ret(a.Close,n)/100)/(1+app.ret(m.Close,n)/100)-1)*100
        self.assertAlmostEqual(row['20日RS(%)'],check); self.assertAlmostEqual(row['RS20日検算差'],0)
        self.assertAlmostEqual(app.rolling_rs(ratio,n).iloc[-1],check)
        panel,base,omitted=app.rs_panel({'market':ratio,'sector':ratio*2},a.index,120)
        self.assertFalse(omitted); self.assertEqual(base,a.index[-120]); self.assertAlmostEqual(panel.market.iloc[0],100)
        self.assertAlmostEqual(panel.sector.iloc[0],100); self.assertTrue(np.isfinite(panel['market RS50日線'].iloc[0]))
        self.assertAlmostEqual((panel.market.iloc[-1]/panel.market.iloc[-21]-1)*100,check)
        audit=app.rs_audit(a.Close,{'market':m.Close}); self.assertLess(audit['差(pt)'].abs().max(),1e-10)
        fig=app.rs_plot(panel,['market','sector'],'test',base); self.assertEqual(len(fig.data),6)

    def test_rs_gaps_and_baselines(self):
        cal,a,m=fixture(); ratio=app.rs_ratio(a.Close,m.Close); other=ratio.copy(); other.iloc[-120]=np.nan; other.iloc[-10]=np.nan
        panel,base,omitted=app.rs_panel({'a':ratio,'b':other},a.index,120)
        self.assertEqual(omitted,['b']); self.assertAlmostEqual(panel.a.iloc[0],100)
        panel,base,omitted=app.rs_panel({'a':ratio,'b':other},a.index,120,True)
        self.assertFalse(omitted); self.assertEqual(base,a.index[-119]); self.assertAlmostEqual(panel.b.iloc[0],100)
        self.assertTrue(np.isnan(panel.b.iloc[-10])); self.assertTrue(np.isnan(app.rolling_rs(other,20).iloc[-1])); self.assertTrue(np.isnan(app.ret(other,20)))
        self.assertFalse(app.rs_plot(panel,['a','b'],'test',base).data[0].connectgaps)

    def test_ratio_jump_without_individual_40_percent_break(self):
        cal,a,m=fixture(); ac=a.Close.copy(); mc=m.Close.copy(); t=ac.index[-6]
        ac.loc[t:]*=1.25; mc.loc[t:]*=.8
        self.assertEqual(len(app.jump_dates(ac)),0); self.assertEqual(len(app.jump_dates(mc)),0)
        r=app.rs_ratio(ac,mc); self.assertTrue(r.loc[:t].isna().all()); self.assertTrue(np.isnan(app.ret(r,20)))

if __name__=='__main__': unittest.main(verbosity=2)
