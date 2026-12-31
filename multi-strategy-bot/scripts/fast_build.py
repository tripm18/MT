import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from mbot.config import CFG
from mbot.data import load15, resample
from mbot.features import context
from mbot.fast import coin_fast
if __name__ == "__main__":
    S = CFG["symbols"]; ks = {s: load15(s) for s in S}; ctx = context({s: resample(ks[s], 240) for s in S}); m15 = pd.Timedelta("15min")
    C = np.log(pd.DataFrame({s: ks[s].c for s in S})); b = C.BTCUSDT; mk = pd.DataFrame({"btc1": b.diff(), "btc4": b.diff(4), "btc16": b.diff(16), "br4": np.sign(C.diff(4)).mean(axis=1)}); mk.index = mk.index + m15
    with ProcessPoolExecutor(4) as ex: print(sum(ex.map(coin_fast, [(s, tf, ctx[s], mk, None) for tf in (15, 30) for s in S])), "nến")
