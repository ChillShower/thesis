"""
Start from polar framework object, allow a display + projection on a map

Input: Images to use, specific algorithm to draw pic ()
Output: picture in result


"""


from matplotlib import pyplot as plt
import pandas as pd



import glob
import netCDF4
import numpy as np
from pyproj import Transformer
import re
import xarray as xr
import pygmt
from concurrent.futures import ProcessPoolExecutor
import utide
from tqdm import tqdm
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
import matplotlib.pyplot as plt

""""
bbox=(45.018408, -1.264114,45.707330, -0.552750)


def unix_to_julian_days_since_j2000_array(unix_times):
    # Convert to numpy array if not already
    unix_times = np.array(unix_times)

    # J2000 reference: 2000-01-01 12:00:00 UTC
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    j2000_unix = j2000.timestamp()

    # Compute Julian days since J2000
    return (unix_times - j2000_unix) / 86400.0

"""
def get_utm_zone(filename):
    match = re.search(r'UTM(\d+)([A-Z])', filename)
    if match:
        zone = int(match.group(1))
        hemi = match.group(2)
        return zone, hemi
    else:
        return 60, 'N'"""

nc_files = glob.glob("Download/*.nc")
print(f"Found {len(nc_files)} files")

print("Number of files:", len(nc_files))

test = nc_files[0]
ds = xr.open_dataset(test)
#print(ds)
print(list(ds.data_vars))
#print(ds.wse)
#print(ds.height_cor_xover)


#grid
sh = pygmt.xyz2grd(x=10,y=50,z=10,region=
               str(bbox[0])+'/'+str(bbox[2])+'/'+str(bbox[1])+'/'+str(bbox[3]),spacing=1/500)

#array to save sla and time
MD_sla = np.zeros((len(nc_files), sh.shape[0],sh.shape[1]),dtype='float32')
MD_tim = np.zeros((len(nc_files), sh.shape[0],sh.shape[1]),dtype='float32')
MD_sla[:] = np.nan
MD_tim[:] = np.nan


m = 0
for file in tqdm(nc_files):

    st = xr.open_dataset(file)

    wse = st.wse + st.height_cor_xover #water surface elevation with crossover correction
    wse.data[np.where((st.wse_qual>1)|(st.sig0<=15)|(np.abs(st.wse)>25))] =np.nan #no low quality data, ecc
    #flatten arrays
    lons = np.ravel(st.longitude.data)
    lats = np.ravel(st.latitude.data)
    tims = np.ravel(st.illumination_time.data)
    wse = np.ravel(wse.data)
    #remove nan
    wse = wse[np.where(~np.isnan(lons))]
    lat = lats[np.where(~np.isnan(lats))]
    tim = tims[np.where(~np.isnan(lons))]
    lon = lons[np.where(~np.isnan(lons))]
        
    #inside bounding box
    #indx = np.where((lon>=5)&(lon<=8)&(lat>=60.8)&(lat<=62))[0]
    indx = np.where((lon>=bbox[0])&(lon<=bbox[2])&(lat>=bbox[1])&(lat<=bbox[3]))[0]
    try:
        MD_sla[m] = pygmt.xyz2grd(x=lon[indx],y=lat[indx],z=wse[indx],
                                        region=str(bbox[0])+'/'+str(bbox[2])+'/'+str(bbox[1])+'/'+str(bbox[3]),
                                        spacing=1/500).data
        MD_tim[m] = pygmt.xyz2grd(x=lon[indx],y=lat[indx],z=tim[indx],
                                        region=str(bbox[0])+'/'+str(bbox[2])+'/'+str(bbox[1])+'/'+str(bbox[3]),
                                        spacing=1/500).data    
    except:
        pass
    m+=1

#mask
lnd_mask = pygmt.grdlandmask(region=str(bbox[0])+'/'+str(bbox[2])+'/'+str(bbox[1])+'/'+str(bbox[3]),
                                  spacing=1/500,maskvalues='0/np.nan',resolution='f')

#extract temporal series for every point in the grid
w = 0
data_list = []  # Store data in a list and concatenate at the end

for i in tqdm(range(len(lnd_mask.lat.data))):  
    for j in range(len(lnd_mask.lon.data)):

        # Extract valid indices
        valid_mask = ~np.isnan(MD_sla[:, i, j]) #& (MD_sla[:, i, j] != 0) #rn I filter on real SLA, not on land mask

        if not np.any(valid_mask):  # Skip if no valid values
            continue

        # Apply the mask efficiently
        SLA = MD_sla[:, i, j][valid_mask] #data extracted even is pygmt says land
        TIM = MD_tim[:, i, j][valid_mask]
        is_coastal = np.isnan(lnd_mask.data[i, j]) #True is pygmt is land, I added this
        # Prepare repeated values
        indx = np.full(len(SLA), w)
        LON = np.full(len(SLA), lnd_mask.lon.data[j])
        LAT = np.full(len(SLA), lnd_mask.lat.data[i])

        # Append to list instead of concatenating in loop
        data_list.append(np.column_stack((np.int64(indx), TIM, SLA,LON,LAT)))

        w += 1


#with this, from a 3D grid data (time, lat, lon), I get a table where each row is
#an observation with its time, value, location

has_swot_data = np.any(~np.isnan(MD_sla), axis=0) #where satellite has data
is_pygmt_ocean = (lnd_mask.data == 0) #where pygmt says it's ocean
is_pygmt_land = np.isnan(lnd_mask.data) #where pygmt says it's land
ocean_idx = np.where(has_swot_data & is_pygmt_ocean)
coastal_idx = np.where(has_swot_data & is_pygmt_land) #critical
land_idx = np.where(~has_swot_data & is_pygmt_land)
lon_grid, lat_grid = np.meshgrid(lnd_mask.lon.data, lnd_mask.lat.data)

print("SWOT lon min/max:", np.nanmin(lons), np.nanmax(lons))
print("Grid lon min/max:", lnd_mask.lon.data.min(), lnd_mask.lon.data.max())


plt.figure(figsize=(12, 9))
plt.scatter(lon_grid[land_idx], lat_grid[land_idx], 
            c='lightgrey', s=15, label='Land', alpha=0.4)
plt.scatter(lon_grid[ocean_idx], lat_grid[ocean_idx], 
            c='dodgerblue', s=30, label='Ocean', alpha=0.7)
plt.scatter(lon_grid[coastal_idx], lat_grid[coastal_idx], 
            c='darkblue', s=45, marker='x', label='Coastal SWOT data', zorder=5)

plt.title(f"SWOT vs PyGMT Land Mask\nArea: {bbox}", fontsize=14)
plt.xlabel("Longitudine")
plt.ylabel("Latitudine")
plt.legend(loc='lower left')
plt.grid(True, linestyle=':')

plt.show()


#number of cells
total_cells = lnd_mask.size
print(f"Total grid cells: {total_cells}")
print(f"Ocean cells (PyGMT mask): {np.sum(is_pygmt_ocean)}")
print(f"Cells with SWOT data: {np.sum(has_swot_data)}")
print(f"  - of which confirmed Ocean: {len(ocean_idx[0])}")
print(f"  - of which Coastal/Land (Critical): {len(coastal_idx[0])}") #where pygmt says land
#564-544=20 cells where pygmt says ocean but swot doesn't have data (quality filter above)
#544 pygmt says ocean and swot saw ocean
#564 pygmt says ocean
#309 pygmt says land but swot saw ocean


con = pd.DataFrame(
    np.vstack(data_list), 
    columns=['index', 'time', 'sla','lon', 'lat'])

con = con.reset_index(drop=True)

dw = ['M2', 'S2', 'K2', 'N2', 'O1', 'P1', 'Q1', 'K1']

AMP = []
PHA = []
LON = []
LAT = []
AMP_RES = []
PHA_RES = []
COUN = []

AMP_M2_CI = []
PHA_M2_CI = []
AMP_RES_M2 = []
PHA_RES_M2 = []
AMP_S2 = []
PHA_S2 = []
AMP_RES_S2 = []
PHA_RES_S2 = []
AMP_K2 = []
PHA_K2 = []
AMP_RES_K2 = []
PHA_RES_K2 = []
AMP_N2 = []
PHA_N2 = []
AMP_RES_N2 = []
PHA_RES_N2 = []

AMP_O1 = []
PHA_O1 = []
AMP_RES_O1 = []
PHA_RES_O1 = []
AMP_P1 = []
PHA_P1 = []
AMP_RES_P1 = []
PHA_RES_P1 = []
AMP_K1 = []
PHA_K1 = []
AMP_RES_K1 = []
PHA_RES_K1 = []
AMP_Q1 = []
PHA_Q1 = []
AMP_RES_Q1 = []
PHA_RES_Q1 = []

def process_single_index(idd):
    result = {
        'amps': np.nan * np.zeros((len(dw),)),
        'phas': np.nan * np.zeros((len(dw),)),
        'amps_ci': np.nan * np.zeros((len(dw),)),
        'phas_ci': np.nan * np.zeros((len(dw),)),
        'amps_full': np.nan * np.zeros((len(dw),)),
        'phas_full': np.nan * np.zeros((len(dw),)),
        'count': np.nan,
        'longitude': np.nan,
        'latitude': np.nan,
    }
    try:
        cont = con.iloc[np.where((con['index'] == idd))].reset_index(drop=True)
        
        sla = cont['sla'] - np.nanmean(cont['sla'])

        indx = np.where((sla<np.nanmedian(sla)+(np.std(sla)*3)) & (sla>np.nanmedian(sla)-(np.std(sla)*3)))
        cont = cont.iloc[indx].reset_index(drop=True)
        cont = cont.sort_values(by='time').reset_index(drop=True)
        sla = np.array(cont['sla'])

        if len(cont) > 0:

            unix_timestamps = cont['time']

            jd_array = unix_to_julian_days_since_j2000_array(unix_timestamps)

            tides = utide.solve(t=jd_array,
                        u=np.array(sla),epoch=datetime(2000, 1, 1, 0, 0, 0),
                        lat=64,white=True,constit=dw,order_constit=dw,verbose=False) #changed from 45 to 64
            # tides = utide.solve(t=jd_array,
            #             u=np.array(sla),epoch=datetime(2000, 1, 1, 0, 0, 0),
            #             lat=cont['lat'].iloc[0],white=True,constit=dw,order_constit=dw,verbose=False)
            
            result['amps'] = tides['A']
            result['phas'] = tides['g']
            result['amps_ci'] = tides['A_ci']
            result['phas_ci'] = tides['g_ci']

            result['count'] = len(cont['sla'])
            result['longitude'] = cont['lon'][0]
            result['latitude'] = cont['lat'][0]
    except Exception:
        pass  # Skip if there's an error
    return result

#print('opening file')
#     con =  pd.read_csv(file)
#print('file open')
# con = con.drop(columns=['geoid','d2c','mdt_flag','mdt','mss','mss_flag'])
#print('dropped some variables')
uni_inds = np.unique(con['index'])
mean_lon = con.groupby('index')['lon'].mean().reset_index()
mean_lat = con.groupby('index')['lat'].mean().reset_index()

# Assuming `con` and `uni_inds` are already defined
dw = ['M2'] # ,'O1','Q1','K2','N2','S2','M4','M6','SA','SSA']
amps = np.zeros((len(dw), len(uni_inds)))
phas = np.zeros((len(dw), len(uni_inds)))
amps_full = np.zeros((len(dw), len(uni_inds)))
phas_full = np.zeros((len(dw), len(uni_inds)))
amps_ci = np.zeros((len(dw), len(uni_inds)))
phas_ci = np.zeros((len(dw), len(uni_inds)))
coun = np.zeros((len(uni_inds)))
long = np.zeros((len(uni_inds)))
lati = np.zeros((len(uni_inds)))

amps[:] = np.nan
phas[:] = np.nan
amps_full[:] = np.nan
phas_full[:] = np.nan
amps_ci[:] = np.nan
phas_ci[:] = np.nan
coun[:] = np.nan
long[:] = np.nan
lati[:] = np.nan

#print("Processing sequentially")
#Sequential execution with for loop
results = []
for idd in tqdm(uni_inds):
    results.append(process_single_index(idd))

# Aggregate results
for j, res in enumerate(results):
    amps[:, j] = res['amps']
    phas[:, j] = res['phas']
    amps_ci[:, j] = res['amps_ci']
    phas_ci[:, j] = res['phas_ci']
    coun[j] = res['count']
    long[j] = res['longitude']
    lati[j] = res['latitude']

LON.append(long)
LAT.append(lati)

COUN.append(coun)    
AMP_M2_CI.append(np.ravel(amps_ci[0]))
PHA_M2_CI.append(np.ravel(phas_ci[0]))
AMP_RES_M2.append(np.ravel(amps[0]))
PHA_RES_M2.append(np.ravel(phas[0]))"""



from matplotlib import pyplot as plt
import pandas as pd
import glob
import numpy as np
import xarray as xr
import pygmt
from tqdm import tqdm
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------
# 1️⃣ Bounding box (ALWAYS lon first!)
# --------------------------------------------------

bbox = {
    "lon_min": -1.464114,
    "lon_max": -0.252750,
    "lat_min": 44.018408,
    "lat_max": 46.707330
}

region = f"{bbox['lon_min']}/{bbox['lon_max']}/{bbox['lat_min']}/{bbox['lat_max']}"

# --------------------------------------------------
# 2️⃣ Utility function
# --------------------------------------------------

def unix_to_julian_days_since_j2000_array(unix_times):
    unix_times = np.array(unix_times)
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    j2000_unix = j2000.timestamp()
    return (unix_times - j2000_unix) / 86400.0


# --------------------------------------------------
# 3️⃣ Load files
# --------------------------------------------------

nc_files = glob.glob("Download/*.nc")
print(f"Found {len(nc_files)} files")

# Open one file just to inspect variables
ds = xr.open_dataset(nc_files[0])
print("Variables:", list(ds.data_vars))
for file in nc_files[:1]:
    st = xr.open_dataset(file)
    lon = st.longitude.data
    lat = st.latitude.data
    print(file)
    print("Lon min/max:", np.nanmin(lon), np.nanmax(lon))
    print("Lat min/max:", np.nanmin(lat), np.nanmax(lat))
    print()


# --------------------------------------------------
# 4️⃣ Create empty grid template
# --------------------------------------------------

grid_template = pygmt.xyz2grd(
    x=[bbox['lon_min']],
    y=[bbox['lat_min']],
    z=[0],
    region=region,
    spacing=1/500
)

MD_sla = np.full((20, grid_template.shape[0], grid_template.shape[1]),
                 np.nan, dtype='float32')

MD_tim = np.full_like(MD_sla, np.nan)


# --------------------------------------------------
# 5️⃣ Loop through SWOT files
# --------------------------------------------------

for m, file in enumerate(tqdm(nc_files[:2])):

    st = xr.open_dataset(file)

    # Corrected water surface elevation
    wse = st.wse + st.height_cor_xover

    # Quality filtering
    bad = (st.wse_qual > 1) | (st.sig0 <= 15) | (np.abs(st.wse) > 25)
    wse = wse.where(~bad)

    # Flatten
    lon = np.ravel(st.longitude.data)
    lat = np.ravel(st.latitude.data)
    tim = np.ravel(st.illumination_time.data)
    wse = np.ravel(wse.data)

    # Consistent valid mask
    valid = ~np.isnan(lon) & ~np.isnan(lat) & ~np.isnan(wse)

    lon = lon[valid]
    lat = lat[valid]
    tim = tim[valid]
    wse = wse[valid]

    # Fix longitude convention if needed
    lon = np.where(lon > 180, lon - 360, lon)

    # Bounding box filter
    inside = (
        (lon >= bbox['lon_min']) &
        (lon <= bbox['lon_max']) &
        (lat >= bbox['lat_min']) &
        (lat <= bbox['lat_max'])
    )

    lon = lon[inside]
    lat = lat[inside]
    tim = tim[inside]
    wse = wse[inside]

    if len(lon) == 0:
        print("here")
        continue

    try:
        MD_sla[m] = pygmt.xyz2grd(
            x=lon,
            y=lat,
            z=wse,
            region=region,
            spacing=1/500
        ).data

        MD_tim[m] = pygmt.xyz2grd(
            x=lon,
            y=lat,
            z=tim,
            region=region,
            spacing=1/500
        ).data

    except Exception as e:
        print(f"Grid error in file {file}: {e}")
        continue
    
print(MD_sla[0])

# --------------------------------------------------
# 6️⃣ Land mask
# --------------------------------------------------

lnd_mask = pygmt.grdlandmask(
    region=region,
    spacing=1/500,
    maskvalues="0/NaN",
    resolution="f"
)


# --------------------------------------------------
# 7️⃣ Build table from 3D grid
# --------------------------------------------------

data_list = []
w = 0

for i in tqdm(range(len(lnd_mask.lat.data))):
    for j in range(len(lnd_mask.lon.data)):

        valid_mask = ~np.isnan(MD_sla[:, i, j])

        if not np.any(valid_mask):
            continue

        SLA = MD_sla[:, i, j][valid_mask]
        TIM = MD_tim[:, i, j][valid_mask]

        indx = np.full(len(SLA), w)
        LON = np.full(len(SLA), lnd_mask.lon.data[j])
        LAT = np.full(len(SLA), lnd_mask.lat.data[i])

        data_list.append(
            np.column_stack((indx.astype(np.int64), TIM, SLA, LON, LAT))
        )

        w += 1


# --------------------------------------------------
# 8️⃣ SWOT vs PyGMT classification
# --------------------------------------------------

has_swot_data = np.any(~np.isnan(MD_sla), axis=0)
is_pygmt_ocean = (lnd_mask.data == 0)
is_pygmt_land = np.isnan(lnd_mask.data)

ocean_idx = np.where(has_swot_data & is_pygmt_ocean)
coastal_idx = np.where(has_swot_data & is_pygmt_land)
land_idx = np.where(~has_swot_data & is_pygmt_land)

lon_grid, lat_grid = np.meshgrid(
    lnd_mask.lon.data,
    lnd_mask.lat.data
)

print(lon_grid)

# --------------------------------------------------
# 9️⃣ Plot comparison
# --------------------------------------------------

plt.figure(figsize=(12, 9))

plt.scatter(lon_grid[land_idx], lat_grid[land_idx],
            c='lightgrey', s=15, label='Land', alpha=0.4)

plt.scatter(lon_grid[ocean_idx], lat_grid[ocean_idx],
            c='dodgerblue', s=30, label='Ocean', alpha=0.7)

plt.scatter(lon_grid[coastal_idx], lat_grid[coastal_idx],
            c='darkblue', s=45, marker='x',
            label='Coastal SWOT data', zorder=5)

plt.title("SWOT vs PyGMT Land Mask", fontsize=14)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend(loc='lower left')
plt.grid(True, linestyle=':')

plt.show()

con = pd.DataFrame(
    np.vstack(data_list), 
    columns=['index', 'time', 'sla','lon', 'lat'])

con = con.reset_index(drop=True)

dw = ['M2', 'S2', 'K2', 'N2', 'O1', 'P1', 'Q1', 'K1']

AMP = []
PHA = []
LON = []
LAT = []
AMP_RES = []
PHA_RES = []
COUN = []

AMP_M2_CI = []
PHA_M2_CI = []
AMP_RES_M2 = []
PHA_RES_M2 = []
AMP_S2 = []
PHA_S2 = []
AMP_RES_S2 = []
PHA_RES_S2 = []
AMP_K2 = []
PHA_K2 = []
AMP_RES_K2 = []
PHA_RES_K2 = []
AMP_N2 = []
PHA_N2 = []
AMP_RES_N2 = []
PHA_RES_N2 = []

AMP_O1 = []
PHA_O1 = []
AMP_RES_O1 = []
PHA_RES_O1 = []
AMP_P1 = []
PHA_P1 = []
AMP_RES_P1 = []
PHA_RES_P1 = []
AMP_K1 = []
PHA_K1 = []
AMP_RES_K1 = []
PHA_RES_K1 = []
AMP_Q1 = []
PHA_Q1 = []
AMP_RES_Q1 = []
PHA_RES_Q1 = []

def process_single_index(idd):
    result = {
        'amps': np.nan * np.zeros((len(dw),)),
        'phas': np.nan * np.zeros((len(dw),)),
        'amps_ci': np.nan * np.zeros((len(dw),)),
        'phas_ci': np.nan * np.zeros((len(dw),)),
        'amps_full': np.nan * np.zeros((len(dw),)),
        'phas_full': np.nan * np.zeros((len(dw),)),
        'count': np.nan,
        'longitude': np.nan,
        'latitude': np.nan,
    }
    try:
        cont = con.iloc[np.where((con['index'] == idd))].reset_index(drop=True)
        
        sla = cont['sla'] - np.nanmean(cont['sla'])

        indx = np.where((sla<np.nanmedian(sla)+(np.std(sla)*3)) & (sla>np.nanmedian(sla)-(np.std(sla)*3)))
        cont = cont.iloc[indx].reset_index(drop=True)
        cont = cont.sort_values(by='time').reset_index(drop=True)
        sla = np.array(cont['sla'])

        if len(cont) > 0:

            unix_timestamps = cont['time']

            jd_array = unix_to_julian_days_since_j2000_array(unix_timestamps)

            tides = utide.solve(t=jd_array,
                        u=np.array(sla),epoch=datetime(2000, 1, 1, 0, 0, 0),
                        lat=64,white=True,constit=dw,order_constit=dw,verbose=False) #changed from 45 to 64
            # tides = utide.solve(t=jd_array,
            #             u=np.array(sla),epoch=datetime(2000, 1, 1, 0, 0, 0),
            #             lat=cont['lat'].iloc[0],white=True,constit=dw,order_constit=dw,verbose=False)
            
            result['amps'] = tides['A']
            result['phas'] = tides['g']
            result['amps_ci'] = tides['A_ci']
            result['phas_ci'] = tides['g_ci']

            result['count'] = len(cont['sla'])
            result['longitude'] = cont['lon'][0]
            result['latitude'] = cont['lat'][0]
    except Exception:
        pass  # Skip if there's an error
    return result

#print('opening file')
#     con =  pd.read_csv(file)
#print('file open')
# con = con.drop(columns=['geoid','d2c','mdt_flag','mdt','mss','mss_flag'])
#print('dropped some variables')
uni_inds = np.unique(con['index'])
mean_lon = con.groupby('index')['lon'].mean().reset_index()
mean_lat = con.groupby('index')['lat'].mean().reset_index()

# Assuming `con` and `uni_inds` are already defined
dw = ['M2'] # ,'O1','Q1','K2','N2','S2','M4','M6','SA','SSA']
amps = np.zeros((len(dw), len(uni_inds)))
phas = np.zeros((len(dw), len(uni_inds)))
amps_full = np.zeros((len(dw), len(uni_inds)))
phas_full = np.zeros((len(dw), len(uni_inds)))
amps_ci = np.zeros((len(dw), len(uni_inds)))
phas_ci = np.zeros((len(dw), len(uni_inds)))
coun = np.zeros((len(uni_inds)))
long = np.zeros((len(uni_inds)))
lati = np.zeros((len(uni_inds)))

amps[:] = np.nan
phas[:] = np.nan
amps_full[:] = np.nan
phas_full[:] = np.nan
amps_ci[:] = np.nan
phas_ci[:] = np.nan
coun[:] = np.nan
long[:] = np.nan
lati[:] = np.nan

#print("Processing sequentially")
#Sequential execution with for loop
results = []
for idd in tqdm(uni_inds):
    results.append(process_single_index(idd))

# Aggregate results
for j, res in enumerate(results):
    amps[:, j] = res['amps']
    phas[:, j] = res['phas']
    amps_ci[:, j] = res['amps_ci']
    phas_ci[:, j] = res['phas_ci']
    coun[j] = res['count']
    long[j] = res['longitude']
    lati[j] = res['latitude']

LON.append(long)
LAT.append(lati)

COUN.append(coun)    
AMP_M2_CI.append(np.ravel(amps_ci[0]))
PHA_M2_CI.append(np.ravel(phas_ci[0]))
AMP_RES_M2.append(np.ravel(amps[0]))
PHA_RES_M2.append(np.ravel(phas[0]))

lons_plot = np.concatenate(LON)
lats_plot = np.concatenate(LAT)
amp_plot = np.concatenate(AMP_RES_M2)
pha_plot = np.concatenate(PHA_RES_M2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
sc1 = ax1.scatter(lons_plot, lats_plot, c=amp_plot, s=40, cmap='viridis', marker='s',vmin=1.0, vmax=1.8)
plt.colorbar(sc1, ax=ax1, label='Amplitude [m]')
ax1.set_title('M2 Amplitude', fontsize=14)
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
ax1.grid(alpha=0.3)

sc2 = ax2.scatter(lons_plot, lats_plot, c=pha_plot, s=40, cmap='twilight', marker='s')
plt.colorbar(sc2, ax=ax2, label='Phase [degrees]')
ax2.set_title('M2 Phase', fontsize=14)
ax2.set_xlabel('Longitude')
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()