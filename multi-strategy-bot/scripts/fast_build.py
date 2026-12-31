import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from mbot.config import CFG
from mbot.data import load15, resample
from mbot.features import context
from mbot.fast import coin_fast, market_block
if __name__ == "__main__":
    TF = [int(x) for x in sys.argv[1:]] or [15, 30]
    S = CFG["symbols"]; ks = {s: load15(s) for s in S}; ctx = context({s: resample(ks[s], 240) for s in S})
    mk = market_block(pd.DataFrame({s: ks[s].c for s in S}))
    with ProcessPoolExecutor(4) as ex: print(sum(ex.map(coin_fast, [(s, tf, ctx[s], mk) for tf in TF for s in S])), "nến")
