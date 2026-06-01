import pandas as pd


tab=pd.read_csv("DownloadStat42/_point_stats_sig0.csv")

print(tab.head())
tab.dropna()
tab=tab[["lon","lat"]]
print(tab)
tab.to_csv("Coord.csv",index=False)