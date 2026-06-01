"""
Load data from downloaded file, spew a class with important value

Input: filtering on the initial csv (date, location),

Output: a class of all sub class, a sub class is one image from the satelite,additional parameter are date and lcoation
Number of loaded images

Error handling: out of memory, error loading,


DON'T FORGET UNIX DATE CONVERSION

"""

from matplotlib import pyplot as plt
import pandas as pd
import netCDF4
import glob
import numpy as np

#### OBJECTIF: LOAD ALL OF HTE DATA WANTED AND THAT's it, mayeb try to handle over memory problems,
### Maybe make it polar

import os
import xarray as xr
import datetime

import pygmt
import time as tm


# DownloadDir = os.path.abspath(os.path.join("./", "Download"))
DownloadDir = os.path.abspath(os.path.join("./", "DownloadTestStat"))
bbox = {
    "lon_min": -1.464114,
    "lon_max": -0.252750,
    "lat_min": 44.018408,
    "lat_max": 46.707330,
}

res = "250m"
ver = "D"


def newBoundLon(coordlist):
    flat_list = [x for xs in coordlist for x in xs]

    lon = [
        min(flat_list),
        max(flat_list),
        max(flat_list),
        min(flat_list),
        min(flat_list),
    ]
    return lon


def newBoundLat(coordlist):
    flat_list = [x for xs in coordlist for x in xs]
    lon = [
        min(flat_list),
        min(flat_list),
        max(flat_list),
        max(flat_list),
        min(flat_list),
    ]

    return lon


class Loader:
    """
    take a download folder, a date min, date max, bbox, , variables, and that's it, then we will see for display
        def __init__(self,bbox=bbox,datemin=datetime.date(2026,1,10),datemax=datetime.date(2026,2,27),folder=DownloadDir,resolution=res,version=ver,passes=[],passesExc=[]):

    """

    def __init__(
        self,
        bbox=bbox,
        datemin=datetime.date(2020, 1, 10),
        datemax=datetime.date(2027, 2, 27),
        folder=DownloadDir,
        resolution=res,
        version=ver,
        passes=[],
        passesExc=[],
    ):
        self.bbox = bbox
        self.datemin = datemin
        self.datemax = datemax
        self.folder = folder
        self.resolution = resolution
        self.listFile = []
        self.version = version
        self.csvData = None
        self.passes = passes
        self.passesExc = passesExc

    def dateSelectFilesandRes(self):
        availableDataset = pd.read_csv(self.folder + "/DownloadList.csv")
        # print(availableDataset.columns)
        availableDataset["date"] = pd.to_datetime(
            availableDataset["date"]
        ).dt.date  ## to put in the same date format

        availableDataset = availableDataset[
            (availableDataset["date"] >= self.datemin)
            & (availableDataset["date"] <= self.datemax)
            & (availableDataset["resolution"] == self.resolution)
            & (availableDataset["download_status"] == "success")
            & (availableDataset["version"] == self.version)
            & ((not self.passes) or (availableDataset["pass"].isin(self.passes)))
            & ((not self.passesExc) or (~availableDataset["pass"].isin(self.passesExc)))
        ]
        selectedFiles = availableDataset["name"]
        print(availableDataset)
        print(selectedFiles)
        self.listFile = selectedFiles
        self.csvData = availableDataset
        return 1

    def inspect(self):
        # Inspect allows to check 3 things: number of files, name of the head, first files variables
        # nc_files = glob.glob("Download/*.nc")
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        print(f"Found {len(nc_files)} files")

        # Open one file just to inspect variables
        ds = xr.open_dataset(nc_files[0])
        print("Variables:", list(ds.data_vars))

        # DUmb way that work keeping it in case
        for file in nc_files[:0]:
            st = xr.open_dataset(file)
            lon = st.longitude.data
            lat = st.latitude.data
            print(file)
            print("Lon min/max:", np.nanmin(lon), np.nanmax(lon))
            print("Lat min/max:", np.nanmin(lat), np.nanmax(lat))

            print("longitude format", np.shape(lon))

            print("lat format", np.shape(lat))

            print("wse format", np.shape(st.wse.data))
            print("x format", np.shape(st.x.data))
            print(type(lat[0][0]))
            print(lat[0][0])
            print(np.count_nonzero(~np.isnan(lat)))
            print(np.count_nonzero(~np.isnan(st.wse.data)))

            wse = st.wse.data

            mask = ~np.isnan(wse)
            print(lon[mask])

            lon_shifted = (lon + 360) % 360
            plt.figure(figsize=(8, 6))
            plt.scatter(lon_shifted[mask], lat[mask], c=wse[mask], s=5)
            plt.colorbar(label="WSE")
            plt.xlabel("Longitude")
            plt.ylabel("Latitude")
            plt.title("WSE at valid lat/lon positions")
            plt.show()

    def loadFiles(self):
        # idea the files will be loaded on demand using dask for performance. xr and dask exactly. Then they will be ploted together
        # no additional element, just load what was selected before, maybe check the coordonate

        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        """ ds = xr.open_mfdataset(
        nc_files,
        combine="nested",
        concat_dim="x",
        chunks="auto"
        )
        """
        ds_list = [xr.open_dataset(f) for f in nc_files[:2]]

        ds = xr.combine_by_coords(ds_list)
        # shift longitude if needed
        lon = ((ds.longitude + 360) % 360).compute()
        lat = ds.latitude.compute()
        wse = ds.wse.compute()

        mask = ~np.isnan(wse)

        plt.figure(figsize=(8, 6))
        plt.scatter(lon.values[mask], lat.values[mask], c=wse.values[mask], s=5)
        plt.colorbar(label="WSE")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.show()

    def plot_all_files_on_map(self):
        """
        Plot all selected SWOT .nc files on a PyGMT map with coastlines.
        """
        # Prepare figure

        fig = pygmt.Figure()
        region = [
            bbox["lon_min"] - 2,
            bbox["lon_max"] + 2,
            bbox["lat_min"],
            bbox["lat_max"] + 2,
        ]

        """        fig.coast(
            region=region,
            projection="M10c",  # map width 10 cm
            shorelines=True,     # draw coastlines
            land="lightgray",    # fill land
            water="lightblue",   # fill ocean
            frame=True           # add axes
        )
        """
        fig.basemap(region=region, projection="M10c", frame=True)
        # Loop through files
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        all_lon = []
        all_lat = []
        all_wse = []

        for f in nc_files:
            ds = xr.open_dataset(f)
            lon = ds.longitude.values
            lat = ds.latitude.values
            wse = ds.wse.values
            mask = ~np.isnan(wse)
            all_lon.append(lon[mask].ravel())
            all_lat.append(lat[mask].ravel())
            all_wse.append(wse[mask].ravel())

        # Combine all files
        all_lon = np.concatenate(all_lon)
        all_lat = np.concatenate(all_lat)
        all_wse = np.concatenate(all_wse)
        print(len(all_lon))
        # Create a grid (e.g., 500x500 or adjust)
        grid = pygmt.xyz2grd(
            x=all_lon, y=all_lat, z=all_wse, region=region, spacing=(1 / 500)
        )

        # Plot WSE as raster
        fig.grdimage(
            grid,
            cmap="viridis",
        )
        fig.coast(shorelines=True, water="lightblue", land="grey", transparency=80)
        # Add colorbar
        fig.colorbar(frame=["x+lWSE [m]"])
        print("why2")
        fig.show()

    def plot_all_files_on_map_exclusion_once(self, listIdx=[]):
        """
        Plot all selected SWOT .nc files on a PyGMT map with coastlines.
        """
        # Prepare figure

        fig = pygmt.Figure()
        region = [
            bbox["lon_min"] - 2,
            bbox["lon_max"] + 2,
            bbox["lat_min"],
            bbox["lat_max"] + 2,
        ]

        """        fig.coast(
            region=region,
            projection="M10c",  # map width 10 cm
            shorelines=True,     # draw coastlines
            land="lightgray",    # fill land
            water="lightblue",   # fill ocean
            frame=True           # add axes
        )
        """
        fig.basemap(region=region, projection="M10c", frame=True)
        # Loop through files
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        all_lon = []
        all_lat = []
        all_wse = []
        dicBanPlot = {}
        for idx, f in enumerate(nc_files, 1):
            key = tuple(
                self.csvData["tiles"].iloc[
                    self.csvData["name"] == f.split("/")[-1].split(".")[0]
                ]
            )
            if idx in listIdx:
                dicBanPlot[key] = [idx]
            elif key in dicBanPlot:
                dicBanPlot[key].append(idx)

            else:
                ds = xr.open_dataset(f)
                lon = ds.longitude.values
                lat = ds.latitude.values
                wse = ds.wse.values
                mask = ~np.isnan(wse)
                all_lon.append(lon[mask].ravel())
                all_lat.append(lat[mask].ravel())
                all_wse.append(wse[mask].ravel())
                dicBanPlot[key] = []

        # Combine all files
        all_lon = np.concatenate(all_lon)
        all_lat = np.concatenate(all_lat)
        all_wse = np.concatenate(all_wse)
        print(len(all_lon))
        # Create a grid (e.g., 500x500 or adjust)
        grid = pygmt.xyz2grd(
            x=all_lon, y=all_lat, z=all_wse, region=region, spacing=(1 / 1000)
        )

        # Plot WSE as raster
        pygmt.makecpt(cmap="viridis", series=[0, 50])  # min, max

        fig.grdimage(
            grid,
            cmap=True,
        )
        fig.coast(shorelines=True, water="lightblue", land="grey", transparency=89)
        # Add colorbar
        fig.colorbar(frame=["x+lWSE [m]"])

        print("why2")

        fig.show()

    def plotAnimationTest(self):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import xarray as xr

        from matplotlib.animation import FuncAnimation

        files = sorted(
            [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        )  # already same pass, different dates

        # ---- Define projection
        proj = ccrs.PlateCarree()

        fig = plt.figure(figsize=(7, 7))
        ax = plt.axes(projection=proj)

        # ---- Map background (drawn ONCE)
        ax.set_extent([-2.6, -0.4, 45.2, 46.7], crs=proj)
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=":")

        def update(frame):
            scatter = None

            if scatter:
                scatter.remove()

            ds = xr.open_dataset(files[frame])

            lon = ds.longitude.values
            lat = ds.latitude.values
            wse = ds.wse.values

            mask = ~np.isnan(wse)

            scatter = ax.scatter(
                lon[mask],
                lat[mask],
                c=wse[mask],
                s=3,
                cmap="viridis",
                transform=proj,
                vmin=-20,  # FIX THESE FOR CONSISTENT COLOR SCALE
                vmax=150,
            )

            ax.set_title(str(ds.time.values) if "time" in ds else f"Frame {frame}")

        ani = FuncAnimation(fig, update, frames=len(files))
        ani.save("wse_evolution.gif", writer="pillow", fps=2)

    def testMap(self):

        # Bounding box (for the figure region)
        bbox = self.bbox

        region = [
            bbox["lon_min"] - 2,
            bbox["lon_max"] + 2,
            bbox["lat_min"] - 2,
            bbox["lat_max"] + 2,
        ]

        # All netCDF files
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        fig = pygmt.Figure()

        # Draw coastlines + land
        dicSetOfCoordinate = {}
        fig.coast(
            region=region,
            projection="M12c",
            shorelines=True,
            land="lightgray",
            water="white",
            frame=True,
        )

        for idx, file in enumerate(nc_files, 1):  # start numbering at 1
            ds = xr.open_dataset(file)
            print("here")

            # Flatten arrays
            lon = ds.longitude.values.ravel()
            lat = ds.latitude.values.ravel()
            time = ds.illumination_time.values.ravel()  # or wse
            print("ore there?")
            # Mask invalid
            valid = ~np.isnan(time)
            if not np.any(valid):
                print(idx)
                ds.close()
                continue
            lon = np.where(lon > 180, lon - 360, lon)

            lon_valid = lon[valid]
            lat_valid = lat[valid]
            # print(lon_valid)
            # Bounding box for valid points
            lon_min, lon_max = lon_valid.min(), lon_valid.max()
            lat_min, lat_max = lat_valid.min(), lat_valid.max()

            # Handle -180/180 wrap
            """lon_min = (lon_min+180) if lon_min<0 else (-lon_min+180)      
            lon_max = (lon_max+180) if lon_max<0 else (-lon_max+180)     
            """
            # Corners of rectangle
            print(file)
            lon_boundary = [lon_min, lon_max, lon_max, lon_min, lon_min]
            lat_boundary = [lat_min, lat_min, lat_max, lat_max, lat_min]
            key = tuple(
                self.csvData["tiles"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
            )
            print(key)
            # print(lat_boundary)
            print(lon_boundary, "id: ", idx)
            if key not in dicSetOfCoordinate:
                dicSetOfCoordinate[key] = [(idx, lon_boundary, lat_boundary)]
                lon_boundary = np.array(lon_boundary)
                if np.any(lon_boundary > 180):
                    print(f"id: {idx} uses 0-360")
                else:
                    print(f"id: {idx} uses -180 to 180")
                # Plot rectangle
                """

                print("maybe")
                fig.plot(x=lon_boundary, y=lat_boundary, pen="2p,red")
                print("I crash before the plot")
                # Annotate rectangle with file index
                fig.text(
                    x=(lon_min + lon_max)/2,
                    y=(lat_min + lat_max)/2,
                    text=str(idx),
                    font="14p,Helvetica-Bold,black",
                    justify="CM"  # Center horizontally and vertically
                )
                """

            else:
                dicSetOfCoordinate[key].append((idx, lon_boundary, lat_boundary))
                ds.close()
        for elt in dicSetOfCoordinate:
            print(
                [
                    dicSetOfCoordinate[elt][i]
                    for i in range(len(dicSetOfCoordinate[elt]))
                ]
            )
            lon = newBoundLon(
                [
                    dicSetOfCoordinate[elt][i][1]
                    for i in range(len(dicSetOfCoordinate[elt]))
                ]
            )
            lat = newBoundLat(
                [
                    dicSetOfCoordinate[elt][i][2]
                    for i in range(len(dicSetOfCoordinate[elt]))
                ]
            )
            print(lon)
            fig.plot(x=lon, y=lat, pen="2p,red")
            print("I crash before the plot")
            # Annotate rectangle with file index
            print(max(lon))
            print(lon)
            fig.text(
                x=(min(lon) + max(lon)) / 2,
                y=(min(lat) + max(lat)) / 2,
                text=str(dicSetOfCoordinate[elt][0][0]),
                font="14p,Helvetica-Bold,black",
                justify="CM",  # Center horizontally and vertically
            )
        print(dicSetOfCoordinate)

        fig.savefig("MAP_TEST.pdf")
        fig.close()

    def maxReach(self):
        dicDate = {}
        nc_files = sorted([self.folder + "/" + elt + ".nc" for elt in self.listFile])
        for idx, file in enumerate(nc_files, 1):
            key = tuple(
                self.csvData["tiles"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
            )
            ds = xr.open_dataset(file)
            lon = ds.longitude.values.ravel()
            lat = ds.latitude.values.ravel()
            time = ds.illumination_time.values.ravel()  # or wse
            print(idx)
            # Mask invalid
            valid = ~np.isnan(time)
            if not np.any(valid):
                print(idx)
                ds.close()
                continue
            lon = np.where(lon > 180, lon - 360, lon)

            lon_valid = lon[valid]
            lat_valid = lat[valid]
            # print(lon_valid)
            # Bounding box for valid points
            lon_min, lon_max = lon_valid.min(), lon_valid.max()
            lat_min, lat_max = lat_valid.min(), lat_valid.max()
            surface = abs((lat_max - lat_min)) * abs((lon_max - lon_min))
            print(surface)
            if key in dicDate:
                if dicDate[key][1] < surface:
                    name = self.csvData["name"].iloc[
                        self.csvData["name"] == file.split("/")[-1].split(".")[0]
                    ]
                    print(name)
                    date = self.csvData["date"].iloc[
                        self.csvData["name"] == file.split("/")[-1].split(".")[0]
                    ]
                    coord = (lon_min, lon_max, lat_min, lat_max)
                    dicDate[key] = (idx, surface, name, date, coord)
            else:
                name = self.csvData["name"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                date = self.csvData["date"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                coord = (lon_min, lon_max, lat_min, lat_max)
                dicDate[key] = (idx, surface, name, date, coord)

        return dicDate

    def CompReach(self):
        dicDate = {}
        nc_files = sorted([self.folder + "/" + elt + ".nc" for elt in self.listFile])
        for idx, file in enumerate(nc_files, 1):
            key = tuple(
                self.csvData["tiles"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
            )
            ds = xr.open_dataset(file)
            lon = ds.longitude.values.ravel()
            lat = ds.latitude.values.ravel()
            time = ds.illumination_time.values.ravel()  # or wse
            print(idx)
            # Mask invalid
            valid = ~np.isnan(time)
            if not np.any(valid):
                print(idx)
                ds.close()
                continue
            lon = np.where(lon > 180, lon - 360, lon)

            lon_valid = lon[valid]
            lat_valid = lat[valid]
            # print(lon_valid)
            # Bounding box for valid points
            lon_min, lon_max = lon_valid.min(), lon_valid.max()
            lat_min, lat_max = lat_valid.min(), lat_valid.max()
            surface = abs((lat_max - lat_min)) * abs((lon_max - lon_min))
            print(surface)
            if key in dicDate:
                name = self.csvData["name"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                print(name)
                date = self.csvData["date"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                coord = (lon_min, lon_max, lat_min, lat_max)
                dicDate[key].append((surface, name, date))
            else:
                name = self.csvData["name"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                date = self.csvData["date"].iloc[
                    self.csvData["name"] == file.split("/")[-1].split(".")[0]
                ]
                coord = (lon_min, lon_max, lat_min, lat_max)
                dicDate[key] = [(surface, name, date)]
        return dicDate

    def plotAnimation3(self, date=True, passe=False, vlim=np.inf):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import xarray as xr

        from matplotlib.animation import FuncAnimation

        # files = sorted([self.folder+'/'+elt+'.nc' for elt in self.listFile])  # already same pass, different dates

        if date & (not passe):
            filteredcsv = (
                self.csvData.iloc[self.csvData["name"] == self.listFile]
                .sort_values(by=["date"])
                .groupby(by=["date"])
                .groups
            )
        elif date & passe:
            filteredcsv = (
                self.csvData.iloc[self.csvData["name"] == self.listFile]
                .sort_values(by=["pass", "date"])
                .groupby(by=["pass", "date"])
                .groups
            )

        else:
            filteredcsv = self.csvData.iloc[self.csvData["name"] == self.listFile]
        listName = []
        for elt in filteredcsv:
            print(elt)
            print(filteredcsv[elt])
            print(self.csvData["date"].loc[filteredcsv[elt]])
            # print(self.csvData['name','date','pass'].loc[filteredcsv[elt]])
            # print(self.csvData['zipped'].loc[filteredcsv[elt]])
            rows = filteredcsv[elt]

            tuples = list(
                self.csvData.loc[rows, ["name", "date", "pass"]].itertuples(
                    index=False, name=None
                )
            )

            listName.append(tuples)
        print(listName)

        proj = ccrs.PlateCarree()
        # ---- Define projection
        fig = plt.figure(figsize=(7, 7))
        ax = plt.axes(projection=proj)

        filesNames = [
            [(self.folder + "/" + name[0] + ".nc", name[1], name[2]) for name in elt]
            for elt in listName
        ]

        vmin, vmax = np.inf, 150

        for frame_files in filesNames:
            for f in frame_files:
                ds = xr.open_dataset(f[0])
                wse = ds.wse.values
                # valid = wse[~np.isnan(wse)]

                # q_low = np.nanpercentile(valid, 2.5)
                # q_high = np.nanpercentile(valid, 97.5)
                mask = (~np.isnan(wse)) & wse < 150
                # mask = ~np.isnan(wse)
                if np.any(mask):
                    vmin = min(vmin, np.nanmin(wse[mask]))
                    vmax = max(vmax, np.nanmax(wse[mask]))

        def update(frame):
            scatter = None
            ax.clear()
            # ---- Map background (drawn each frame)
            ax.set_extent(
                [
                    bbox["lon_min"] - 2,
                    bbox["lon_max"] + 2,
                    bbox["lat_min"],
                    bbox["lat_max"] + 2,
                ],
                crs=proj,
            )

            ax.add_feature(cfeature.LAND, facecolor="lightgray")
            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(cfeature.BORDERS, linestyle=":")

            if scatter:
                scatter.remove()

            print(frame)

            for f in filesNames[frame]:

                ds = xr.open_dataset(f[0])
                lon = ds.longitude.values
                lat = ds.latitude.values
                wse = ds.wse.values
                valid = wse[~np.isnan(wse)]
                # mask = ~np.isnan(wse)
                # q_low = np.nanpercentile(valid, 2.5)
                # q_high = np.nanpercentile(valid, 97.5)
                mask = ~np.isnan(wse)
                # mask = ~np.isnan(wse)

                scatter = ax.scatter(
                    lon[mask],
                    lat[mask],
                    c=wse[mask],
                    s=3,
                    cmap="turbo",
                    vmin=vmin,  # fixed lower limit
                    vmax=vmax,  # fixed upper limit
                    transform=proj,
                )

            ax.set_title(
                "date: "
                + str(filesNames[frame][0][1])
                + "; pass: "
                + str(filesNames[frame][0][2])
            )

        # after creating your fig and ax
        sm = plt.cm.ScalarMappable(
            cmap="turbo", norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])  # required for ScalarMappable
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("sig0")
        ani = FuncAnimation(fig, update, frames=len(listName))
        ani.save("Stat/wse_evolutionStat.gif", writer="pillow", fps=2)

    def plotAnimationExcludingMiddle(self, date=True, passe=False, vlim=np.inf):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import xarray as xr

        from matplotlib.animation import FuncAnimation

        # files = sorted([self.folder+'/'+elt+'.nc' for elt in self.listFile])  # already same pass, different dates

        if date & (not passe):
            filteredcsv = (
                self.csvData.iloc[self.csvData["name"] == self.listFile]
                .sort_values(by=["date"])
                .groupby(by=["date"])
                .groups
            )
        elif date & passe:
            filteredcsv = (
                self.csvData.iloc[self.csvData["name"] == self.listFile]
                .sort_values(by=["pass", "date"])
                .groupby(by=["pass", "date"])
                .groups
            )

        else:
            filteredcsv = self.csvData.iloc[self.csvData["name"] == self.listFile]
        listName = []
        for elt in filteredcsv:
            print(elt)
            print(filteredcsv[elt])
            print(self.csvData["date"].loc[filteredcsv[elt]])
            # print(self.csvData['name','date','pass'].loc[filteredcsv[elt]])
            # print(self.csvData['zipped'].loc[filteredcsv[elt]])
            rows = filteredcsv[elt]

            tuples = list(
                self.csvData.loc[rows, ["name", "date", "pass"]].itertuples(
                    index=False, name=None
                )
            )

            listName.append(tuples)
        print(listName)

        proj = ccrs.PlateCarree()
        # ---- Define projection
        fig = plt.figure(figsize=(7, 7))
        ax = plt.axes(projection=proj)

        filesNames = [
            [(self.folder + "/" + name[0] + ".nc", name[1], name[2]) for name in elt]
            for elt in listName
        ]

        vmin, vmax = np.inf, -np.inf

        for frame_files in filesNames:
            for f in frame_files:
                ds = xr.open_dataset(f[0])
                wse = ds.wse.values
                # valid = wse[~np.isnan(wse)]

                # q_low = np.nanpercentile(valid, 2.5)
                # q_high = np.nanpercentile(valid, 97.5)
                mask = (~np.isnan(wse)) & wse < 150
                # mask = ~np.isnan(wse)
                if np.any(mask):
                    vmin = min(vmin, np.nanmin(wse[mask]))
                    vmax = max(vmax, np.nanmax(wse[mask]))

        def update(frame):
            scatter = None
            ax.clear()
            # ---- Map background (drawn each frame)
            ax.set_extent(
                [
                    bbox["lon_min"] - 2,
                    bbox["lon_max"] + 2,
                    bbox["lat_min"],
                    bbox["lat_max"] + 2,
                ],
                crs=proj,
            )

            ax.add_feature(cfeature.LAND, facecolor="lightgray")
            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(cfeature.BORDERS, linestyle=":")

            if scatter:
                scatter.remove()

            print(frame)

            for f in filesNames[frame]:

                ds = xr.open_dataset(f[0])
                lon = ds.longitude.values
                lat = ds.latitude.values
                wse = ds.wse.values
                # valid = wse[~np.isnan(wse)]
                # mask = ~np.isnan(wse)
                # q_low = np.nanpercentile(valid, 2.5)
                # q_high = np.nanpercentile(valid, 97.5)
                mask = (~np.isnan(wse)) & wse < 150
                # mask = ~np.isnan(wse)

                scatter = ax.scatter(
                    lon[mask],
                    lat[mask],
                    c=wse[mask],
                    s=3,
                    cmap="turbo",
                    vmin=vmin,  # fixed lower limit
                    vmax=vmax,  # fixed upper limit
                    transform=proj,
                )

            ax.set_title(
                "date: "
                + str(filesNames[frame][0][1])
                + "; pass: "
                + str(filesNames[frame][0][2])
            )

        # after creating your fig and ax
        sm = plt.cm.ScalarMappable(
            cmap="turbo", norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])  # required for ScalarMappable
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("sig0")
        ani = FuncAnimation(fig, update, frames=len(listName))
        ani.save("Stat/wse_evolutionStat.gif", writer="pillow", fps=2)

    def getInfo(self, category):
        import seaborn as sns

        ## give info on one of the data parameter value
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        print(f"Found {len(nc_files)} files")

        # Open one file just to inspect variables
        ds = xr.open_dataset(nc_files[0])
        print("Variables:", list(ds.data_vars))

        # DUmb way that work keeping it in case
        for file in nc_files[:1]:
            st = xr.open_dataset(file)
            lon = st.longitude.data
            lat = st.latitude.data
            cat = st[category].data
            print(file)
            print("Lon min/max:", np.nanmin(lon), np.nanmax(lon))
            print("Lat min/max:", np.nanmin(lat), np.nanmax(lat))

            print("longitude format", np.shape(lon))

            print("lat format", np.shape(lat))

            print(category + " format ", np.shape(cat))

            print(category + " min/max ", np.nanmin(cat), np.nanmax(cat))

            print(category + " mean ", np.mean(cat))

            print("non Zero data ", np.count_nonzero(~np.isnan(st[category].data)))
            print(len(np.unique(cat)))
            plt.figure(figsize=(10, 6))
            sns.histplot(cat.flatten())
            plt.xlabel(category, fontsize=13)
            plt.ylabel("Count", fontsize=13)
            plt.show()

    def animateWSE(self, date=True, passe=True):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import xarray as xr
        from matplotlib.animation import FuncAnimation

        bbox = self.bbox

        if date & (not passe):
            filteredcsv = self.csvData.sort_values(by=["date"]).groupby("date").groups
        elif date & passe:
            filteredcsv = (
                self.csvData.sort_values(by=["pass", "date"])
                .groupby(["pass", "date"])
                .groups
            )
        else:
            filteredcsv = self.csvData

        listName = []
        for elt in filteredcsv:
            rows = filteredcsv[elt]
            tuples = list(
                self.csvData.loc[rows, ["name", "date", "pass"]].itertuples(
                    index=False, name=None
                )
            )
            listName.append(tuples)

        proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=(7, 7))
        ax = plt.axes(projection=proj)

        filesNames = [
            [(self.folder + "/" + name[0] + ".nc", name[1], name[2]) for name in elt]
            for elt in listName
        ]

        # ---- Compute global vmin/vmax with nadir mask ----
        vmin, vmax = np.inf, -np.inf
        for frame_files in filesNames:
            for f in frame_files:
                ds = xr.open_dataset(f[0])
                wse = ds.wse.values
                mask = _validMask(ds)  # <-- uses helper below
                if np.any(mask):
                    vmin = min(vmin, np.nanmin(wse[mask]))
                    vmax = max(vmax, np.nanmax(wse[mask]))
                ds.close()

        def update(frame):
            ax.clear()
            ax.set_extent(
                [
                    bbox["lon_min"] - 2,
                    bbox["lon_max"] + 2,
                    bbox["lat_min"],
                    bbox["lat_max"] + 2,
                ],
                crs=proj,
            )
            ax.add_feature(cfeature.LAND, facecolor="lightgray")
            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(cfeature.BORDERS, linestyle=":")

            for f in filesNames[frame]:
                print("plotting " + f[0])
                ds = xr.open_dataset(f[0])
                lon = ds.longitude.values
                lat = ds.latitude.values
                wse = ds.wse.values
                mask = _validMask(ds)  # <-- same mask

                ax.scatter(
                    lon[mask],
                    lat[mask],
                    c=wse[mask],
                    s=3,
                    cmap="turbo",
                    vmin=vmin,
                    vmax=vmax,
                    transform=proj,
                )
                ds.close()

            ax.set_title(
                f"date: {filesNames[frame][0][1]} ; pass: {filesNames[frame][0][2]}"
            )

        sm = plt.cm.ScalarMappable(
            cmap="turbo", norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("WSE (m)")

        ani = FuncAnimation(fig, update, frames=len(listName))
        ani.save("Plot/wse_evolutionGlob.gif", writer="pillow", fps=2)

    def checkOverlap(self):
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # Store valid points per file as sets of rounded (lon, lat) tuples
        file_points = {}

        for file in nc_files:
            ds = xr.open_dataset(file)
            lon = ds.longitude.values.ravel()
            lat = ds.latitude.values.ravel()
            wse = ds.wse.values.ravel()

            # Normalize longitude
            lon = np.where(lon > 180, lon - 360, lon)

            # Only keep valid (non-nan) points
            mask = ~np.isnan(wse)
            lon_valid = lon[mask]
            lat_valid = lat[mask]

            # Round to avoid float precision issues (adjust decimals as needed)
            points = set(zip(np.round(lon_valid, 4), np.round(lat_valid, 4)))
            file_points[file] = points

            print(f"{file.split('/')[-1]}: {len(points)} valid points")
            ds.close()

        # Compare every file against the first one
        first_file = list(file_points.keys())[0]
        first_points = file_points[first_file]
        print(f"\nReference file: {first_file.split('/')[-1]}")

        for file, points in file_points.items():
            if file == first_file:
                continue
            overlap = first_points & points  # set intersection
            print(
                f"  Overlap with {file.split('/')[-1]}: {len(overlap)} points "
                f"({100*len(overlap)/len(first_points):.1f}% of reference)"
            )

        return file_points

    def checkOverlapReloaded(self):
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── Load reference file once and save to CSV ──
        first_file = nc_files[0]
        ds = xr.open_dataset(first_file)
        lon = ds.longitude.values.ravel()
        lat = ds.latitude.values.ravel()
        wse = ds.wse.values.ravel()
        ds.close()  # ← free immediately after reading

        lon = np.where(lon > 180, lon - 360, lon)
        mask = ~np.isnan(wse)

        # Save reference points to CSV instead of keeping in memory
        ref_df = pd.DataFrame(
            {"lon": np.round(lon[mask], 4), "lat": np.round(lat[mask], 4)}
        )
        ref_csv = self.folder + "/_ref_points.csv"
        ref_df.to_csv(ref_csv, index=False)
        ref_points = set(zip(ref_df["lon"], ref_df["lat"]))
        n_ref = len(ref_points)
        del ref_df, lon, lat, wse, mask  # ← explicit cleanup

        print(f"Reference file: {first_file.split('/')[-1]}: {n_ref} valid points")

        # ── Compare each file one at a time, never keeping two in memory ──
        overlap_results = []
        for file in nc_files[1:]:
            ds = xr.open_dataset(file)
            lon = ds.longitude.values.ravel()
            lat = ds.latitude.values.ravel()
            wse = ds.wse.values.ravel()
            ds.close()  # ← free immediately

            lon = np.where(lon > 180, lon - 360, lon)
            mask = ~np.isnan(wse)
            points = set(zip(np.round(lon[mask], 4), np.round(lat[mask], 4)))
            del lon, lat, wse, mask  # ← free arrays before next iteration

            overlap = ref_points & points
            n_overlap = len(overlap)
            del points, overlap  # ← free before next iteration

            result = {
                "file": file.split("/")[-1],
                "n_overlap": n_overlap,
                "pct_of_reference": round(100 * n_overlap / n_ref, 1),
            }
            overlap_results.append(result)
            print(
                f"  Overlap with {result['file']}: {n_overlap} points "
                f"({result['pct_of_reference']}% of reference)"
            )

        # ── Save results + cleanup temp CSV ──
        results_df = pd.DataFrame(overlap_results)
        results_df.to_csv(self.folder + "/_overlap_results.csv", index=False)
        os.remove(ref_csv)  # remove temp file

        return results_df

    def checkOverlapFreq(self):
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        from collections import Counter

        point_counter = Counter()
        overlap_results = []

        # Load reference file
        first_file = nc_files[0]
        ds = xr.open_dataset(first_file)
        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        wse = ds.wse.values.ravel()
        ds.close()

        mask = ~np.isnan(wse)
        ref_points = set(zip(np.round(lon[mask], 4), np.round(lat[mask], 4)))
        point_counter.update(ref_points)
        n_ref = len(ref_points)
        del lon, lat, wse, mask
        print(f"Reference: {first_file.split('/')[-1]}: {n_ref} valid points")

        # Process remaining files
        for file in nc_files[1:]:
            ds = xr.open_dataset(file)
            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            wse = ds.wse.values.ravel()
            ds.close()

            mask = ~np.isnan(wse)
            points = set(zip(np.round(lon[mask], 4), np.round(lat[mask], 4)))
            point_counter.update(points)  # ← increment frequency per point
            del lon, lat, wse, mask

            overlap = ref_points & points
            overlap_results.append(
                {
                    "file": file.split("/")[-1],
                    "n_overlap": len(overlap),
                    "pct_of_reference": round(100 * len(overlap) / n_ref, 1),
                }
            )
            del points, overlap
            print(
                f"  {overlap_results[-1]['file']}: {overlap_results[-1]['n_overlap']} overlap points"
            )

        # Save frequency map to CSV
        freq_df = pd.DataFrame(
            [(lon, lat, count) for (lon, lat), count in point_counter.items()],
            columns=["lon", "lat", "frequency"],
        )
        freq_df["frequency_pct"] = (freq_df["frequency"] / len(nc_files) * 100).round(1)
        freq_df.to_csv(self.folder + "/_point_frequencies.csv", index=False)

        results_df = pd.DataFrame(overlap_results)
        results_df.to_csv(self.folder + "/_overlap_results.csv", index=False)

        return results_df, freq_df

    def plot_frequency_map(self, freq_df, title=None):
        import matplotlib.pyplot as plt

        n_files = len(self.listFile)

        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        scatter_kwargs = dict(
            c=freq_df["frequency_pct"],
            cmap="YlOrRd",
            s=4,
            vmin=0,
            vmax=100,
            alpha=0.8,
            linewidths=0,
        )
        if transform:
            sc = ax.scatter(
                freq_df["lon"], freq_df["lat"], transform=transform, **scatter_kwargs
            )
        else:
            sc = ax.scatter(freq_df["lon"], freq_df["lat"], **scatter_kwargs)

        # ← use fig.colorbar with ax= instead of make_axes_locatable
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("% of files with valid data", fontsize=10)
        cb.set_ticks([0, 25, 50, 75, 100])
        cb.set_ticklabels(
            [f"{t}%  ({round(t/100*n_files)} files)" for t in [0, 25, 50, 75, 100]]
        )

        ax.set_title(title or f"Point frequency across {n_files} files", fontsize=13)
        plt.tight_layout()
        plt.savefig(self.folder + "/_frequency_map.png", dpi=150, bbox_inches="tight")
        plt.show()

    def computePointStats(self):
        """
        For each unique (lon, lat) point, compute across all files:
        - how many files contain it (frequency)
        - mean and std of wse values
        - all individual wse values stored as a list
        """
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        from collections import defaultdict

        point_wse = defaultdict(list)  # (lon, lat) -> [wse values across files]

        for file in nc_files:
            ds = xr.open_dataset(file)
            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            wse = ds.wse.values.ravel()
            ds.close()

            mask = ~np.isnan(wse)
            for lo, la, w in zip(
                np.round(lon[mask], 4), np.round(lat[mask], 4), wse[mask]
            ):
                point_wse[(lo, la)].append(float(w))
            del lon, lat, wse, mask
            print(f"  Loaded {file.split('/')[-1]}")

        # Build stats dataframe
        rows = []
        for (lo, la), values in point_wse.items():
            arr = np.array(values)
            rows.append(
                {
                    "lon": lo,
                    "lat": la,
                    "frequency": len(values),
                    "frequency_pct": round(100 * len(values) / len(nc_files), 1),
                    "mean_wse": round(float(np.mean(arr)), 4),
                    "std_wse": round(float(np.std(arr)), 4),
                    "min_wse": round(float(np.min(arr)), 4),
                    "max_wse": round(float(np.max(arr)), 4),
                    "values": values,  # stored as list, becomes JSON-like string in CSV
                }
            )
        del point_wse

        stats_df = pd.DataFrame(rows)
        stats_df.to_csv(self.folder + "/_point_stats.csv", index=False)
        print(f"Saved stats for {len(stats_df)} unique points")
        return stats_df

    def plot_mean_map(self, stats_df, title=None):
        """Map of mean WSE per point, coloured by mean value."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        scatter_kwargs = dict(
            c=stats_df["mean_wse"],
            cmap="RdYlBu",
            s=4,
            alpha=0.8,
            linewidths=0,
        )
        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            **(dict(transform=transform) if transform else {}),
            **scatter_kwargs,
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Mean WSE (m)", fontsize=10)

        ax.set_title(
            title or f"Mean WSE across {len(self.listFile)} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(self.folder + "/_mean_wse_map.png", dpi=150, bbox_inches="tight")
        plt.show()

    def plot_std_map(self, stats_df, title=None):
        """Map of WSE std per point — highlights unstable/variable locations."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        # Cap colorscale at 95th percentile so outliers don't wash out the map
        vmax = float(np.percentile(stats_df["std_wse"], 95))

        scatter_kwargs = dict(
            c=stats_df["std_wse"],
            cmap="hot_r",
            s=4,
            vmin=0,
            vmax=vmax,
            alpha=0.8,
            linewidths=0,
        )
        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            **(dict(transform=transform) if transform else {}),
            **scatter_kwargs,
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Std WSE (m)", fontsize=10)
        cb.ax.text(
            0.5,
            1.02,
            f"(capped at 95th pct: {vmax:.2f}m)",
            transform=cb.ax.transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            color="gray",
        )

        ax.set_title(
            title or f"WSE variability (std) across {len(self.listFile)} files",
            fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(self.folder + "/_std_wse_map.png", dpi=150, bbox_inches="tight")
        plt.show()

    def computePointStatsGen(self, param="wse", quality_filter=True, qual_threshold=1):
        """
        Compute per-point statistics across all files for any variable.

        Parameters
        ----------
        param : str
            Variable to analyse. Must exist in the nc files.
            e.g. 'wse', 'sig0', 'water_area', 'water_frac', ...
        quality_filter : bool
            If True, only keep points where the corresponding qual variable
            is <= qual_threshold (if a qual variable exists for this param).
        qual_threshold : int
            Maximum quality flag value considered valid (default 1).
            SWOT convention: 0=good, 1=suspect, 2=degraded, 3=bad
        """
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        from collections import defaultdict

        # ── Infer quality variable name if it exists ──
        # Covers patterns: wse -> wse_qual, sig0 -> sig0_qual, etc.
        qual_var = f"{param}_qual"

        point_data = defaultdict(list)

        for file in nc_files:
            ds = xr.open_dataset(file)

            # Check param exists
            if param not in ds:
                print(
                    f"  WARNING: '{param}' not found in {file.split('/')[-1]}, skipping"
                )
                ds.close()
                continue

            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            # ── Build validity mask ──
            mask = ~np.isnan(data)  # always remove NaNs
            if "cross_track" in ds:
                ct = ds.cross_track.values.ravel()
                # nadir gap is where |cross_track| is small
                mask &= np.abs(ct) > 10000  # default: exclude within 10km of nadir

            if quality_filter and qual_var in ds:
                qual = ds[qual_var].values.ravel()
                mask = mask & (qual <= qual_threshold)
                print(
                    f"  {file.split('/')[-1]}: {mask.sum()} valid points "
                    f"(qual filter on '{qual_var}' <= {qual_threshold})"
                )
            else:
                if quality_filter and qual_var not in ds:
                    print(
                        f"  {file.split('/')[-1]}: no '{qual_var}' found, "
                        f"using NaN mask only — {mask.sum()} points"
                    )
                else:
                    print(
                        f"  {file.split('/')[-1]}: {mask.sum()} points (no quality filter)"
                    )

            ds.close()

            for lo, la, val in zip(
                np.round(lon[mask], 4), np.round(lat[mask], 4), data[mask]
            ):
                point_data[(lo, la)].append(float(val))

            del lon, lat, data, mask

        # ── Build stats dataframe ──
        rows = []
        for (lo, la), values in point_data.items():
            arr = np.array(values)
            rows.append(
                {
                    "lon": lo,
                    "lat": la,
                    "param": param,
                    "frequency": len(values),
                    "frequency_pct": round(100 * len(values) / len(nc_files), 1),
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                    "values": values,
                }
            )
        del point_data

        stats_df = pd.DataFrame(rows)
        out_path = self.folder + f"/_point_stats_{param}.csv"
        stats_df.to_csv(out_path, index=False)
        print(f"Saved stats for {len(stats_df)} unique points → {out_path}")
        return stats_df

    def computePointStatsGenFunc(
        self,
        param="wse",
        quality_filter=True,
        qual_threshold=1,
        func=np.log1p,
        funcname="log",
    ):
        """
        Compute per-point statistics across all files for any variable.

        Parameters
        ----------
        param : str
            Variable to analyse. Must exist in the nc files.
            e.g. 'wse', 'sig0', 'water_area', 'water_frac', ...
        quality_filter : bool
            If True, only keep points where the corresponding qual variable
            is <= qual_threshold (if a qual variable exists for this param).
        qual_threshold : int
            Maximum quality flag value considered valid (default 1).
            SWOT convention: 0=good, 1=suspect, 2=degraded, 3=bad
        """
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        from collections import defaultdict

        # ── Infer quality variable name if it exists ──
        # Covers patterns: wse -> wse_qual, sig0 -> sig0_qual, etc.
        qual_var = f"{param}_qual"

        point_data = defaultdict(list)

        for file in nc_files:
            ds = xr.open_dataset(file)

            # Check param exists
            if param not in ds:
                print(
                    f"  WARNING: '{param}' not found in {file.split('/')[-1]}, skipping"
                )
                ds.close()
                continue

            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            # ── Build validity mask ──
            mask = ~np.isnan(data)  # always remove NaNs
            if "cross_track" in ds:
                ct = ds.cross_track.values.ravel()
                # nadir gap is where |cross_track| is small
                mask &= np.abs(ct) > 10000  # default: exclude within 10km of nadir

            if quality_filter and qual_var in ds:
                qual = ds[qual_var].values.ravel()
                mask = mask & (qual <= qual_threshold)
                print(
                    f"  {file.split('/')[-1]}: {mask.sum()} valid points "
                    f"(qual filter on '{qual_var}' <= {qual_threshold})"
                )
            else:
                if quality_filter and qual_var not in ds:
                    print(
                        f"  {file.split('/')[-1]}: no '{qual_var}' found, "
                        f"using NaN mask only — {mask.sum()} points"
                    )
                else:
                    print(
                        f"  {file.split('/')[-1]}: {mask.sum()} points (no quality filter)"
                    )

            ds.close()

            for lo, la, val in zip(
                np.round(lon[mask], 4), np.round(lat[mask], 4), func(data[mask])
            ):
                point_data[(lo, la)].append(float(val))

            del lon, lat, data, mask

        # ── Build stats dataframe ──
        rows = []
        for (lo, la), values in point_data.items():
            arr = np.array(values)
            rows.append(
                {
                    "lon": lo,
                    "lat": la,
                    "param": param + "_" + funcname,
                    "frequency": len(values),
                    "frequency_pct": round(100 * len(values) / len(nc_files), 1),
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                    "values": values,
                }
            )
        del point_data

        stats_df = pd.DataFrame(rows)
        out_path = self.folder + f"/_point_stats_log_{param}.csv"
        stats_df.to_csv(out_path, index=False)
        print(f"Saved stats for {len(stats_df)} unique points → {out_path}")
        return stats_df

    def plot_mean_mapGen(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"

        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=stats_df["mean"],
            cmap="RdYlBu",
            s=4,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Mean {param}", fontsize=10)
        ax.set_title(
            title or f"Mean {param} across {len(self.listFile)} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_mean_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_std_mapGen(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        vmax = float(np.percentile(stats_df["std"], 95))
        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=stats_df["std"],
            cmap="hot_r",
            s=4,
            vmin=0,
            vmax=vmax,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Std {param}", fontsize=10)
        cb.ax.text(
            0.5,
            1.02,
            f"(capped at 95th pct: {vmax:.2f})",
            transform=cb.ax.transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            color="gray",
        )

        ax.set_title(
            title or f"{param} variability (std) across {len(self.listFile)} files",
            fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_std_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_frequency_mapGen(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        n_files = len(self.listFile)
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=stats_df["frequency_pct"],
            cmap="YlOrRd",
            s=4,
            vmin=0,
            vmax=100,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"% of files with valid {param}", fontsize=10)
        cb.set_ticks([0, 25, 50, 75, 100])
        cb.set_ticklabels(
            [f"{t}%  ({round(t/100*n_files)} files)" for t in [0, 25, 50, 75, 100]]
        )

        ax.set_title(
            title or f"{param} point frequency across {n_files} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_frequency_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_mean_mapGenMask(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=stats_df["mean"],
            cmap="RdYlBu",
            s=4,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Mean {param}", fontsize=10)
        ax.set_title(
            title or f"Mean {param} across {len(self.listFile)} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_mean_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_std_mapGenMask(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=stats_df["std"],
            cmap="RdYlBu",
            s=4,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Std {param}", fontsize=10)
        ax.set_title(
            title or f"Std {param} across {len(self.listFile)} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_std_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_std_mapGenMaskStd(
        self,
        stats_df,
        mask=None,
        std_threshold=None,
        std_percentile=75,
        show="std",
        title=None,
    ):
        """
        Plot mean or std, with points above std threshold shown in a distinct colour.

        Parameters
        ----------
        mask           : optional boolean Series pre-filtering rows (e.g. water_frac range)
        std_threshold  : absolute std cutoff. If None, uses std_percentile.
        std_percentile : percentile of std distribution used as threshold if no absolute given.
        show           : 'std' or 'mean' — which value to colour the KEPT points by
        """
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"

        # ── Apply user mask ──
        df = stats_df[mask].copy() if mask is not None else stats_df.copy()
        print(f"Points after user mask:    {len(df)}")

        # ── Compute std threshold ──
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual):    {std_threshold:.4f}")

        low_std = df["std"] <= std_threshold  # signal — shown with colormap
        high_std = df["std"] > std_threshold  # noise  — shown in gray

        print(f"Low  std (kept):           {low_std.sum()}")
        print(f"High std (masked/gray):    {high_std.sum()}")

        # ── Plot ──
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # ── Gray layer: high-std points (noise) ──
        if high_std.sum() > 0:
            ax.scatter(
                df.loc[high_std, "lon"],
                df.loc[high_std, "lat"],
                c="darkblue",
                s=3,
                alpha=0.5,
                linewidths=0,
                zorder=2,
                **kw,
            )

        # ── Coloured layer: low-std points (signal) ──
        col_data = df.loc[low_std, show]  # 'std' or 'mean'
        vmax = float(np.percentile(col_data.abs() if show == "mean" else col_data, 95))
        vmin = -vmax if show == "mean" else 0
        cmap = "RdYlBu" if show == "mean" else "hot_r"

        sc = ax.scatter(
            df.loc[low_std, "lon"],
            df.loc[low_std, "lat"],
            c=col_data,
            cmap=cmap,
            s=4,
            vmin=vmin,
            vmax=vmax,
            alpha=0.9,
            linewidths=0,
            zorder=3,
            **kw,
        )

        # ── Colorbar ──
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f'{"Mean" if show == "mean" else "Std"} {param}', fontsize=10)
        if show == "std":
            cb.ax.text(
                0.5,
                1.02,
                f"capped at p95: {vmax:.4f}",
                transform=cb.ax.transAxes,
                fontsize=8,
                ha="center",
                va="bottom",
                color="gray",
            )

        # ── Legend ──
        legend = [
            mpatches.Patch(
                facecolor="lightgray",
                label=f"High std (>{std_threshold:.4f}) — {high_std.sum()} pts",
            ),
            mpatches.Patch(
                facecolor="steelblue",
                label=f"Low  std (≤{std_threshold:.4f}) — {low_std.sum()} pts",
            ),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=8)

        # ── Annotation ──
        info = (
            f"std threshold: {std_threshold:.4f}\n"
            f"showing: {show}   |   total pts: {len(df)}"
        )
        ax.text(
            0.01,
            0.06,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

        ax.set_title(title or f"{param} — {show} map with high-std masked", fontsize=13)
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_stdmasked_{show}_{param}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

    def plot_std_mapGenMaskStdOnly(
        self,
        stats_df,
        mask=None,
        std_threshold=None,
        std_percentile=75,
        show="std",
        title=None,
    ):
        """
        Plot mean or std, with points above std threshold shown in a distinct colour.

        Parameters
        ----------
        mask           : optional boolean Series pre-filtering rows (e.g. water_frac range)
        std_threshold  : absolute std cutoff. If None, uses std_percentile.
        std_percentile : percentile of std distribution used as threshold if no absolute given.
        show           : 'std' or 'mean' — which value to colour the KEPT points by
        """
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"

        # ── Apply user mask ──
        df = stats_df[mask].copy() if mask is not None else stats_df.copy()
        print(f"Points after user mask:    {len(df)}")

        # ── Compute std threshold ──
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual):    {std_threshold:.4f}")

        low_std = df["std"] <= std_threshold  # signal — shown with colormap
        high_std = df["std"] > std_threshold  # noise  — shown in gray

        print(f"Low  std (kept):           {low_std.sum()}")
        print(f"High std (masked/gray):    {high_std.sum()}")

        # ── Plot ──
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # ── Gray layer: high-std points (noise) ──
        if high_std.sum() > 0:
            ax.scatter(
                df.loc[high_std, "lon"],
                df.loc[high_std, "lat"],
                c="darkblue",
                s=3,
                alpha=0.5,
                linewidths=0,
                zorder=2,
                **kw,
            )

        # ── Legend ──
        legend = [
            mpatches.Patch(
                facecolor="darkblue",
                label=f"High std (>{std_threshold:.4f}) — {high_std.sum()} pts",
            ),
            # mpatches.Patch(facecolor='steelblue', label=f'High  std (>{std_threshold:.4f}) — {low_std.sum()} pts'),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=8)

        # ── Annotation ──
        info = (
            f"std threshold: {std_threshold:.4f}\n"
            f"showing: {show}   |   total pts: {len(df)}"
        )
        ax.text(
            0.01,
            0.06,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

        ax.set_title(title or f"{param} — {show} map with high-std masked", fontsize=13)
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_stdmasked_{show}_{param}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

    def plot_difmean_mapGenMask(self, stats_df, title=None):
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        ds = xr.open_dataset(nc_files[0])
        if param not in ds:
            print(f"  WARNING: '{param}' not found in {file.split('/')[-1]}, skipping")
            ds.close()

        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()
        print(data)
        plotData = data - stats_df["mean"]
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            stats_df["lon"],
            stats_df["lat"],
            c=plotData,
            cmap="RdYlBu",
            s=4,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Mean {param}", fontsize=10)
        ax.set_title(
            title or f"Mean {param} across {len(self.listFile)} files", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_mean_{param}_map.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    def plot_difmean_mapGenMask2(
        self,
        stats_df,
        file_idx=0,
        mask=None,
        title=None,
        quality_filter=True,
        qual_threshold=1,
    ):
        """
        Plot difference between one file's values and the cross-file mean.

        Parameters
        ----------
        stats_df    : output of computePointStats
        file_idx    : which file to compare against the mean (default 0)
        mask        : optional boolean Series/array aligned to stats_df rows
                    e.g. mask = stats_df['mean'].between(0.7, 1.2)
        quality_filter : apply qual filter when reading the file
        qual_threshold : max qual flag value considered valid
        """
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── Apply mask to stats_df first ──
        df = stats_df[mask].copy() if mask is not None else stats_df.copy()
        print(f"Points after mask: {len(df)}")

        # ── Load the target file ──
        ds = xr.open_dataset(nc_files[file_idx])
        if param not in ds:
            print(
                f"WARNING: '{param}' not found in {nc_files[file_idx].split('/')[-1]}"
            )
            ds.close()
            return

        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        # ── Quality + NaN mask on the file ──
        qual_var = f"{param}_qual"
        file_mask = ~np.isnan(data)
        if quality_filter and qual_var in ds:
            file_mask = file_mask & (ds[qual_var].values.ravel() <= qual_threshold)
        ds.close()

        # ── Build a lookup dict from the file: (lon, lat) -> value ──
        file_lookup = {
            (round(lo, 4), round(la, 4)): val
            for lo, la, val, valid in zip(lon, lat, data, file_mask)
            if valid
        }
        del lon, lat, data, file_mask

        # ── Match file values to stats_df rows by (lon, lat) ──
        file_vals = df.apply(
            lambda row: file_lookup.get(
                (round(row["lon"], 4), round(row["lat"], 4)), np.nan
            ),
            axis=1,
        )

        diff = file_vals.values - df["mean"].values

        # ── Drop points where file had no valid data ──
        valid = ~np.isnan(diff)
        plot_lon = df["lon"].values[valid]
        plot_lat = df["lat"].values[valid]
        plot_diff = diff[valid]
        print(f"Points with valid diff: {valid.sum()}")

        # ── Symmetric colorscale around 0 ──
        vmax = float(np.percentile(np.abs(plot_diff), 95))

        # ── Plot ──
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            plot_lon,
            plot_lat,
            c=plot_diff,
            cmap="RdYlBu",
            s=4,
            vmin=-vmax,
            vmax=vmax,  # ← symmetric around 0
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"{param} (file - mean)", fontsize=10)
        cb.ax.text(
            0.5,
            1.02,
            f"95th pct range: ±{vmax:.3f}",
            transform=cb.ax.transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            color="gray",
        )

        fname = nc_files[file_idx].split("/")[-1]
        ax.set_title(title or f"{param} deviation from mean — {fname}", fontsize=13)
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_difmean_{param}_{file_idx}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

    def plot_difmean_mapGenMaskStd(
        self,
        stats_df,
        file_idx=0,
        mask=None,
        std_threshold=None,
        std_percentile=70,
        title=None,
        quality_filter=True,
        qual_threshold=1,
    ):
        """
        Same as plot_difmean_mapGenMask but removes high-std points
        that are likely noise rather than real signal.

        Parameters
        ----------
        std_threshold  : float, optional
                        Absolute std cutoff. Points with std > this are removed.
                        If None, uses std_percentile instead.
        std_percentile : float (0-100)
                        If std_threshold is None, compute threshold as this
                        percentile of the std distribution (default 75).
                        e.g. 75 keeps only the bottom 75% most stable points.
        """
        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else "value"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── Apply user mask first ──
        df = stats_df[mask].copy() if mask is not None else stats_df.copy()
        print(f"Points after user mask:   {len(df)}")

        # ── Apply std filter ──
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual):   {std_threshold:.4f}")

        std_mask = df["std"] <= std_threshold
        n_removed = (~std_mask).sum()
        df = df[std_mask].copy()
        print(f"Points removed (high std): {n_removed}")
        print(f"Points remaining:          {len(df)}")

        # ── Load the target file ──
        ds = xr.open_dataset(nc_files[file_idx])
        if param not in ds:
            print(
                f"WARNING: '{param}' not found in {nc_files[file_idx].split('/')[-1]}"
            )
            ds.close()
            return

        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        qual_var = f"{param}_qual"
        file_mask = ~np.isnan(data)
        if quality_filter and qual_var in ds:
            file_mask = file_mask & (ds[qual_var].values.ravel() <= qual_threshold)
        ds.close()

        file_lookup = {
            (round(lo, 4), round(la, 4)): val
            for lo, la, val, valid in zip(lon, lat, data, file_mask)
            if valid
        }
        del lon, lat, data, file_mask

        # ── Match by (lon, lat) and compute diff ──
        file_vals = df.apply(
            lambda row: file_lookup.get(
                (round(row["lon"], 4), round(row["lat"], 4)), np.nan
            ),
            axis=1,
        )
        diff = file_vals.values - df["mean"].values
        valid = ~np.isnan(diff)

        plot_lon = df["lon"].values[valid]
        plot_lat = df["lat"].values[valid]
        plot_diff = diff[valid]
        plot_std = df["std"].values[valid]  # kept for potential future use
        print(f"Points with valid diff:    {valid.sum()}")

        vmax = float(np.percentile(np.abs(plot_diff), 95))

        # ── Plot ──
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            plot_lon,
            plot_lat,
            c=plot_diff,
            cmap="RdYlBu",
            s=4,
            vmin=-vmax,
            vmax=vmax,
            alpha=0.8,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"{param} (file - mean)", fontsize=10)
        cb.ax.text(
            0.5,
            1.02,
            f"95th pct range: ±{vmax:.3f}",
            transform=cb.ax.transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            color="gray",
        )

        # ── Annotation box summarising the filtering ──
        fname = nc_files[file_idx].split("/")[-1]
        info = (
            f"std threshold: {std_threshold:.4f}  "
            f"(p{std_percentile if std_threshold is None else '—'})\n"
            f"removed: {n_removed} pts   kept: {len(df)} pts"
        )
        ax.text(
            0.01,
            0.01,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

        ax.set_title(
            title or f"{param} deviation from mean (low-noise only) — {fname}",
            fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_difmean_std_filtered_{param}_{file_idx}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

    def plot_outlier_map(
        self, stats_df, n_std=2, param_col="mean", std_col="std", title=None
    ):
        """
        Identify and map outlier points based on global mean ± n*std threshold.

        Parameters
        ----------
        stats_df  : DataFrame with columns [lat, lon, param_col, std_col]
        n_std     : number of standard deviations to use as threshold (default 2)
        param_col : column name for the mean values (default 'mean')
        std_col   : column name for the std values   (default 'std')
        title     : optional plot title
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np

        # ── 1. Compute global statistics ────────────────────────────────────────
        global_mean = stats_df[param_col].mean()
        global_std = stats_df[param_col].std()

        lower = global_mean - n_std * global_std
        upper = global_mean + n_std * global_std

        # ── 2. Flag outliers ────────────────────────────────────────────────────
        stats_df = stats_df.copy()
        stats_df["is_outlier"] = (stats_df[param_col] < lower) | (
            stats_df[param_col] > upper
        )

        normal = stats_df[~stats_df["is_outlier"]]
        outliers = stats_df[stats_df["is_outlier"]]

        param = stats_df["param"].iloc[0] if "param" in stats_df.columns else param_col

        print(f"Global mean : {global_mean:.4f}")
        print(f"Global std  : {global_std:.4f}")
        print(f"Threshold   : [{lower:.4f}, {upper:.4f}]  (±{n_std}σ)")
        print(
            f"Outliers    : {len(outliers)} / {len(stats_df)} points "
            f"({100 * len(outliers) / len(stats_df):.1f} %)"
        )

        # ── 3. Build figure ──────────────────────────────────────────────────────
        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # Normal points – coloured by value
        sc = ax.scatter(
            normal["lon"],
            normal["lat"],
            c=normal[param_col],
            cmap="RdYlBu",
            s=4,
            alpha=0.7,
            linewidths=0,
            vmin=lower,
            vmax=upper,
            **kw,
        )

        # Outliers – bright markers so they stand out
        ax.scatter(
            outliers["lon"],
            outliers["lat"],
            c="red",
            marker="x",
            s=25,
            linewidths=0.8,
            label=f"Outliers (±{n_std}σ)",
            **kw,
        )

        # ── 4. Colorbar & legend ────────────────────────────────────────────────
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Mean {param}", fontsize=10)

        outlier_patch = mpatches.Patch(
            color="red", label=f"Outliers  n={len(outliers)}"
        )
        normal_patch = mpatches.Patch(
            color="steelblue", label=f"Normal  n={len(normal)}"
        )
        ax.legend(handles=[normal_patch, outlier_patch], loc="lower left", fontsize=9)

        ax.set_title(
            title
            or f"Outlier map – {param}  |  threshold ±{n_std}σ  "
            f"([{lower:.2f}, {upper:.2f}])",
            fontsize=12,
        )

        plt.tight_layout()
        out_path = self.folder + f"/_outlier_{param}_map.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()

        # ── 5. Return outlier rows for further inspection ───────────────────────
        return outliers

    def computeWaterProbability(
        self,
        threshold=5.0,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
        grid_spacing=1 / 500,
        save_csv=True,
    ):
        """
        For each grid cell, compute the probability that the point is water
        based on backscatter (sig0) values. Low sig0 = water (specular reflection),
        high sig0 = land/vegetation.

        For each file:
        1. Apply log1p transform to sig0
        2. Grid the data
        3. Mark cell as water if log1p(sig0) < threshold
        4. Accumulate hits and counts

        At the end: probability = water_hits / n_files_with_data

        Parameters
        ----------
        threshold       : log1p(sig0) threshold BELOW which a point is water
        param           : variable to use (default 'sig0')
        quality_filter  : apply qual flag filter
        qual_threshold  : max qual flag (0=good, 1=suspect, 2=degraded, 3=bad)
        grid_spacing    : grid resolution in degrees (default 1/500)
        save_csv        : save result to CSV
        """
        import xarray as xr
        from collections import defaultdict

        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        qual_var = f"{param}_qual"

        region = [
            self.bbox["lon_min"],
            self.bbox["lon_max"],
            self.bbox["lat_min"],
            self.bbox["lat_max"],
        ]

        # Build grid axes
        lon_edges = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
        lat_edges = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
        lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
        lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2

        n_lon = len(lon_centers)
        n_lat = len(lat_centers)

        # Accumulators
        water_hits = np.zeros((n_lat, n_lon), dtype=np.float32)
        total_obs = np.zeros((n_lat, n_lon), dtype=np.float32)

        for file in nc_files:
            fname = file.split("/")[-1]
            ds = xr.open_dataset(file)

            if param not in ds:
                print(f"  WARNING: '{param}' not in {fname}, skipping")
                ds.close()
                continue

            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            # Validity mask
            mask = ~np.isnan(data)
            if "cross_track" in ds:
                ct = ds.cross_track.values.ravel()
                mask &= np.abs(ct) > 10000
            if quality_filter and qual_var in ds:
                qual = ds[qual_var].values.ravel()
                mask &= qual <= qual_threshold

            ds.close()

            lon_m = lon[mask]
            lat_m = lat[mask]
            data_m = np.log1p(
                np.clip(data[mask], 0, None)
            )  # log1p, clip negatives to 0

            # Bin into grid
            lon_idx = np.searchsorted(lon_edges, lon_m, side="right") - 1
            lat_idx = np.searchsorted(lat_edges, lat_m, side="right") - 1

            # Keep only points inside the grid
            in_bounds = (
                (lon_idx >= 0) & (lon_idx < n_lon) & (lat_idx >= 0) & (lat_idx < n_lat)
            )
            lon_idx = lon_idx[in_bounds]
            lat_idx = lat_idx[in_bounds]
            data_m = data_m[in_bounds]

            is_water = data_m < threshold

            # Accumulate — loop-free via np.add.at
            np.add.at(total_obs, (lat_idx, lon_idx), 1)
            np.add.at(water_hits, (lat_idx, lon_idx), is_water.astype(np.float32))

            n_water = is_water.sum()
            print(
                f"  {fname}: {mask.sum()} valid pts  |  "
                f"{n_water} water ({100*n_water/max(mask.sum(),1):.1f}%)"
            )

            del lon, lat, data, mask, lon_m, lat_m, data_m

        # Probability map — only where we have observations
        with np.errstate(invalid="ignore"):
            prob = np.where(total_obs > 0, water_hits / total_obs, np.nan)

        # ── Build result DataFrame ────────────────────────────────────────────────
        lons_grid, lats_grid = np.meshgrid(lon_centers, lat_centers)
        valid = total_obs > 0

        result_df = pd.DataFrame(
            {
                "lon": lons_grid[valid],
                "lat": lats_grid[valid],
                "water_prob": 1 - prob[valid],
                "water_hits": water_hits[valid].astype(int),
                "total_obs": total_obs[valid].astype(int),
            }
        )

        if save_csv:
            out_path = self.folder + f"/_water_probability_{param}.csv"
            result_df.to_csv(out_path, index=False)
            print(f"\nSaved water probability map → {out_path}")
            print(f"Grid cells with data: {len(result_df)}")

        # ── Plot ─────────────────────────────────────────────────────────────────
        self._plot_water_probability(result_df, threshold, param)

        return result_df

    def _plot_water_probability(self, result_df, threshold, param="sig0"):
        """Plot the water probability map."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            result_df["lon"],
            result_df["lat"],
            c=result_df["water_prob"],
            cmap="Blues",
            s=4,
            vmin=0,
            vmax=1,
            alpha=0.85,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Water probability", fontsize=10)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

        n_files = len(self.listFile)
        n_pts = len(result_df)
        n_water = (result_df["water_prob"] >= 0.5).sum()

        info = (
            f"param: log1p({param})  |  threshold: {threshold}\n"
            f"files: {n_files}  |  grid cells: {n_pts}  |  "
            f">50% water: {n_water} ({100*n_water/max(n_pts,1):.1f}%)"
        )
        ax.text(
            0.01,
            0.02,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            f"Water probability map — log1p({param}) < {threshold}  "
            f"({n_files} files)",
            fontsize=13,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_water_probability_{param}_map.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved map → {out_path}")

    def plot_water_probability_filtered(
        self, result_df, max_prob=0.5, param="sig0", threshold=None, min_prob=0.2
    ):
        """
        Plot only grid cells with water probability BELOW max_prob.
        Useful to visualise areas that are consistently NOT water.

        Parameters
        ----------
        result_df  : output of computeWaterProbability()
        max_prob   : upper bound — only show points with water_prob <= this value
        param      : variable name (used for title/save path only)
        threshold  : log1p threshold used during detection (for annotation only)
        """
        import matplotlib.pyplot as plt

        df = result_df[result_df["water_prob"] <= max_prob].copy()
        print(f"Points with water_prob <= {max_prob:.0%}: {len(df)} / {len(result_df)}")

        if df.empty:
            print("No points to plot.")
            return df

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        sc = ax.scatter(
            df["lon"],
            df["lat"],
            c=df["water_prob"],
            cmap="YlOrRd_r",
            s=4,
            vmin=min_prob,
            vmax=max_prob,
            alpha=0.85,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Water probability", fontsize=10)

        info = (
            f"showing: water_prob ≤ {max_prob:.0%}  |  "
            f"{len(df)} pts shown / {len(result_df)} total"
            + (f"\nlog1p({param}) threshold: {threshold}" if threshold else "")
        )
        ax.text(
            0.01,
            0.02,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(f"Low water probability (≤ {max_prob:.0%}) — {param}", fontsize=13)
        plt.tight_layout()

        out_path = (
            self.folder + f"/_water_prob_below{int(max_prob*100)}pct_{param}_map.png"
        )
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

        return df

    def detect_temporal_outliers(self, stats_df, file_idx, n_std=2, param="sig0"):
        """
        For a single file/timestep, flag points whose value at that time
        deviates from their own temporal mean by more than n*std.

        Uses the 'values' list already stored in stats_df — no file reload needed.

        Parameters
        ----------
        stats_df : DataFrame from computePointStatsGen(), must have
                [lat, lon, mean, std, values, param]
        file_idx : index into self.listFile identifying the timestep
        n_std    : threshold multiplier (default 2)
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np

        df = stats_df.copy()

        # ── 1. Extract this timestep's value for each point ──────────────────────
        # 'values' is a list of observations in file order, but only for files
        # where the point was valid — length may be < len(listFile).
        # We use the index relative to how many times this point was observed.
        # → safer: reload just lon/lat/wse for this one file to get the snapshot,
        #   then merge on rounded coordinates (same approach as computePointStatsGen)

        import xarray as xr

        qual_var = f"{param}_qual"
        file_path = self.folder + "/" + self.listFile[file_idx] + ".nc"

        ds = xr.open_dataset(file_path)

        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        val = ds[param].values.ravel()

        # Apply same nadir + nan mask as computePointStatsGen
        mask = ~np.isnan(val)
        if "cross_track" in ds:
            ct = ds.cross_track.values.ravel()
            mask &= np.abs(ct) > 10000
        if qual_var in ds:
            qual = ds[qual_var].values.ravel()
            mask &= qual <= 1

        ds.close()

        snapshot = pd.DataFrame(
            {
                "lon_r": np.round(lon[mask], 4),
                "lat_r": np.round(lat[mask], 4),
                "value_at_t": val[mask].astype(float),
            }
        )

        # ── 2. Merge on rounded coordinates (same rounding as computePointStatsGen)
        df["lon_r"] = np.round(df["lon"], 4)
        df["lat_r"] = np.round(df["lat"], 4)

        df = df.merge(snapshot, on=["lon_r", "lat_r"], how="inner")
        df.drop(columns=["lon_r", "lat_r"], inplace=True)

        print(f"File            : {self.listFile[file_idx]}")
        print(f"Matched points  : {len(df)} / {len(snapshot)} in snapshot")

        # ── 3. Flag outliers: |value_at_t - point_mean| > n * point_std ──────────
        df["deviation"] = df["value_at_t"] - df["mean"]
        df["is_outlier"] = df["deviation"].abs() > n_std * df["std"]

        normal = df[~df["is_outlier"]]
        outliers = df[df["is_outlier"]]

        print(
            f"Outliers        : {len(outliers)} / {len(df)} "
            f"({100 * len(outliers) / len(df):.1f} %)  threshold ±{n_std}σ"
        )

        # ── 4. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(12, 8))

        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # Symmetric colour scale so 0 deviation is white/neutral
        max_dev = normal["deviation"].abs().quantile(0.99)

        sc = ax.scatter(
            normal["lon"],
            normal["lat"],
            c=normal["deviation"],
            cmap="RdYlBu_r",
            s=4,
            alpha=0.7,
            linewidths=0,
            vmin=-max_dev,
            vmax=max_dev,
            **kw,
        )
        ax.scatter(
            outliers["lon"],
            outliers["lat"],
            c="red",
            marker="x",
            s=30,
            linewidths=0.9,
            zorder=5,
            **kw,
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"{param} deviation from temporal mean (m)", fontsize=10)

        normal_patch = mpatches.Patch(
            color="steelblue", label=f"Normal  n={len(normal)}"
        )
        outlier_patch = mpatches.Patch(
            color="red", label=f"Outliers  n={len(outliers)}"
        )
        ax.legend(handles=[normal_patch, outlier_patch], loc="lower left", fontsize=9)

        fname = self.listFile[file_idx]
        ax.set_title(
            f"Temporal outliers — {fname}  |  ±{n_std}σ per point", fontsize=12
        )

        plt.tight_layout()
        plt.savefig(
            self.folder + f"/_outliers_{param}_{fname}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

        return outliers[
            ["lat", "lon", "mean", "std", "value_at_t", "deviation"]
        ].sort_values("deviation", key=abs, ascending=False)

    def _load_file(self, rank):
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        return xr.open_dataset(nc_files[rank])

    def plot_high_std_sig0(
        self, stats_df, std_percentile=75, std_threshold=None, param="sig0"
    ):
        """
        Plot points with HIGH std of log1p(sig0) — these are temporally unstable
        points, likely at the water/land boundary or affected by noise.

        Parameters
        ----------
        stats_df       : output of computePointStatsGen() with param='sig0'
        std_percentile : show points ABOVE this percentile of std (default 75)
        std_threshold  : absolute threshold — overrides std_percentile if given
        param          : variable name for labels/save path
        """
        import matplotlib.pyplot as plt

        df = stats_df.copy()

        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        high_std = df[df["std"] > std_threshold]
        print(
            f"High std points: {len(high_std)} / {len(df)} "
            f"({100*len(high_std)/len(df):.1f}%)"
        )

        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        vmax = float(np.percentile(high_std["std"], 95))

        sc = ax.scatter(
            high_std["lon"],
            high_std["lat"],
            c=high_std["std"],
            cmap="hot_r",
            s=4,
            vmin=std_threshold,
            vmax=vmax,
            alpha=0.85,
            linewidths=0,
            **(dict(transform=transform) if transform else {}),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label(f"Std of log1p({param})", fontsize=10)

        info = (
            f"std > {std_threshold:.4f}  |  "
            f"{len(high_std)} pts  ({100*len(high_std)/len(df):.1f}% of total)"
        )
        ax.text(
            0.01,
            0.02,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            f"High temporal std — log1p({param})  |  "
            f"threshold: {std_threshold:.4f}",
            fontsize=13,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_high_std_{param}_map.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

        return high_std

    def plot_water_city_map(
        self,
        stats_df,
        std_percentile=75,
        std_threshold=None,
        freq_threshold=60,
        title=None,
    ):
        """
        Two-class map:
        - WATER     : high std (> std_percentile) — temporally unstable points
        - CITY/ROAD : low std AND high frequency (>= freq_threshold%)

        Parameters
        ----------
        stats_df       : output of computePointStatsGen(param='sig0')
        std_percentile : points ABOVE this std percentile are water (default 75)
        std_threshold  : override std_percentile with an absolute value
        freq_threshold : min frequency_pct for city/road among stable points (default 60)
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        df = stats_df.copy()

        # ── 1. Std split ─────────────────────────────────────────────────────────
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_pts = df[df["std"] > std_threshold]
        stable_pts = df[df["std"] <= std_threshold]
        print(f"Water (high std):        {len(water_pts)} / {len(df)}")
        print(f"Stable (low std):        {len(stable_pts)}")

        # ── 2. Among stable: keep only high frequency → city/road ────────────────
        city_road_pts = stable_pts[stable_pts["frequency_pct"] >= freq_threshold]
        print(f"City/road (freq ≥ {freq_threshold}%): {len(city_road_pts)}")

        # ── 3. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        if len(water_pts) > 0:
            ax.scatter(
                water_pts["lon"],
                water_pts["lat"],
                c="steelblue",
                s=4,
                alpha=0.8,
                linewidths=0,
                zorder=3,
                **kw,
            )

        if len(city_road_pts) > 0:
            ax.scatter(
                city_road_pts["lon"],
                city_road_pts["lat"],
                c="red",
                s=4,
                alpha=0.8,
                linewidths=0,
                zorder=4,
                **kw,
            )

        # ── 4. Legend + annotation ────────────────────────────────────────────────
        legend = [
            mpatches.Patch(
                color="steelblue", label=f"Water (high std) — {len(water_pts)} pts"
            ),
            mpatches.Patch(
                color="red",
                label=f"City/Road (low std + freq ≥ {freq_threshold}%) — {len(city_road_pts)} pts",
            ),
            mpatches.Patch(color="lightgray", label="Unclassified"),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=9)

        info = (
            f"std threshold: {std_threshold:.4f} (p{std_percentile})  |  "
            f"freq threshold: {freq_threshold}%"
        )
        ax.text(
            0.01,
            0.06,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            title or "Land cover classification — Water / City & Road", fontsize=13
        )
        plt.tight_layout()

        out_path = self.folder + "/_water_city_map.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

        return water_pts, city_road_pts

    def plot_water_prob_masked(
        self,
        water_prob_df,
        stats_df,
        std_percentile=75,
        std_threshold=None,
        title=None,
        param="sig0",
    ):
        """
        Water probability map with high-std (water) points overlaid in blue.
        The probability map itself is shown in red.

        Parameters
        ----------
        water_prob_df  : output of computeWaterProbability()
        stats_df       : output of computePointStatsGen(param='sig0')
        std_percentile : points ABOVE this std percentile are masked blue (default 75)
        std_threshold  : override std_percentile with an absolute value
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        # ── 1. Std mask ───────────────────────────────────────────────────────────
        df = stats_df.copy()
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_std_pts = df[df["std"] > std_threshold]
        print(f"High std (water) points: {len(water_std_pts)}")

        # ── 2. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # Red layer: water probability map
        sc = ax.scatter(
            water_prob_df["lon"],
            water_prob_df["lat"],
            c=water_prob_df["water_prob"],
            cmap="Reds",
            s=4,
            vmin=0,
            vmax=1,
            alpha=0.85,
            linewidths=0,
            zorder=2,
            **kw,
        )

        # Blue layer: high std water mask on top
        ax.scatter(
            water_std_pts["lon"],
            water_std_pts["lat"],
            c="steelblue",
            s=4,
            alpha=0.85,
            linewidths=0,
            zorder=3,
            **kw,
        )

        # ── 3. Colorbar + legend ──────────────────────────────────────────────────
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Water probability", fontsize=10)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

        legend = [
            mpatches.Patch(
                color="steelblue",
                label=f"High std water mask — {len(water_std_pts)} pts",
            ),
            mpatches.Patch(color="salmon", label="Water probability (red scale)"),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=9)

        info = (
            f"std threshold: {std_threshold:.4f} (p{std_percentile})  |  "
            f"prob pts: {len(water_prob_df)}  |  std mask pts: {len(water_std_pts)}"
        )
        ax.text(
            0.01,
            0.06,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            title or f"Water probability (red) + high-std mask (blue) — {param}",
            fontsize=13,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_water_prob_masked_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

    def plot_water_prob_masked_filtered(
        self,
        water_prob_df,
        stats_df,
        std_percentile=75,
        std_threshold=None,
        land_prob_limit=0.80,
        title=None,
        param="sig0",
    ):
        """
        Same as plot_water_prob_masked but hides points with land probability
        above land_prob_limit (i.e. water_prob < 1 - land_prob_limit).

        Parameters
        ----------
        water_prob_df  : output of computeWaterProbability()
        stats_df       : output of computePointStatsGen(param='sig0')
        std_percentile : points ABOVE this std percentile are masked blue (default 75)
        std_threshold  : override std_percentile with an absolute value
        land_prob_limit: hide red points where land probability > this (default 0.80)
                        i.e. only show red points where water_prob >= 1 - land_prob_limit
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        # ── 1. Std mask ───────────────────────────────────────────────────────────
        df = stats_df.copy()
        if std_threshold is None:
            std_threshold = float(np.percentile(df["std"].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_std_pts = df[df["std"] > std_threshold]
        print(f"High std (water) points: {len(water_std_pts)}")

        # ── 2. Filter prob map: drop points with land_prob > land_prob_limit ──────
        # water_prob is actually land_prob, so we keep water_prob <= land_prob_limit
        prob_filtered = water_prob_df[
            water_prob_df["water_prob"] <= land_prob_limit
        ].copy()
        n_dropped = len(water_prob_df) - len(prob_filtered)
        print(
            f"Prob points shown:  {len(prob_filtered)} / {len(water_prob_df)} "
            f"({n_dropped} dropped with land prob > {land_prob_limit:.0%})"
        )

        # ── 3. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(12, 8))
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            transform = ccrs.PlateCarree()
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            transform = None

        kw = dict(transform=transform) if transform else {}

        # Red layer: filtered probability map
        sc = ax.scatter(
            prob_filtered["lon"],
            prob_filtered["lat"],
            c=prob_filtered["water_prob"],
            cmap="Reds",
            s=4,
            vmin=0,
            vmax=1,
            alpha=0.85,
            linewidths=0,
            zorder=2,
            **kw,
        )

        # Blue layer: high std water mask
        ax.scatter(
            water_std_pts["lon"],
            water_std_pts["lat"],
            c="steelblue",
            s=4,
            alpha=0.85,
            linewidths=0,
            zorder=3,
            **kw,
        )

        # ── 4. Colorbar + legend ──────────────────────────────────────────────────
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("Land probability", fontsize=10)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

        legend = [
            mpatches.Patch(
                color="steelblue", label=f"Water (high std) — {len(water_std_pts)} pts"
            ),
            mpatches.Patch(
                color="salmon",
                label=f"Land probability ≤ {land_prob_limit:.0%} — {len(prob_filtered)} pts",
            ),
            mpatches.Patch(
                color="lightgray",
                label=f"Hidden (land prob > {land_prob_limit:.0%}) — {n_dropped} pts",
            ),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=9)

        info = (
            f"std threshold: {std_threshold:.4f} (p{std_percentile})  |  "
            f"land prob limit: {land_prob_limit:.0%}"
        )
        ax.text(
            0.01,
            0.06,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            title
            or f"Land probability (red, ≤{land_prob_limit:.0%}) "
            f"+ water mask (blue) — {param}",
            fontsize=13,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_water_prob_masked_filtered_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

    def debug_coord_match(
        self,
        stats_df,
        std_threshold=7.9839,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
    ):
        import xarray as xr

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]
        file = nc_files[0]

        ds = xr.open_dataset(file)
        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        mask = ~np.isnan(data)
        if "cross_track" in ds:
            mask &= np.abs(ds.cross_track.values.ravel()) > 10000
        if quality_filter and qual_var in ds:
            mask &= ds[qual_var].values.ravel() <= qual_threshold
        ds.close()

        lon_r = np.round(lon[mask], 4)
        lat_r = np.round(lat[mask], 4)

        print("=== FILE sample coords (first 5) ===")
        for lo, la in zip(lon_r[:5], lat_r[:5]):
            print(f"  ({lo}, {la})")

        print("\n=== STATS_DF sample coords (first 5 water) ===")
        water_df = stats_df[stats_df["std"] > std_threshold]
        for _, row in water_df.head(5).iterrows():
            print(f"  ({round(row['lon'], 4)}, {round(row['lat'], 4)})")

        print("\n=== Decimal place check ===")
        print(
            "File lon decimals:     ", [len(str(x).split(".")[-1]) for x in lon_r[:5]]
        )
        print(
            "Stats_df lon decimals: ",
            [len(str(round(x, 4)).split(".")[-1]) for x in water_df["lon"].values[:5]],
        )

        print("\n=== Raw value ranges ===")
        print(f"File lon range:      [{lon_r.min():.4f}, {lon_r.max():.4f}]")
        print(
            f"Stats lon range:     [{stats_df['lon'].min():.4f}, {stats_df['lon'].max():.4f}]"
        )
        print(f"File lat range:      [{lat_r.min():.4f}, {lat_r.max():.4f}]")
        print(
            f"Stats lat range:     [{stats_df['lat'].min():.4f}, {stats_df['lat'].max():.4f}]"
        )

    def plot_sig0_distributions(
        self,
        stats_df,
        std_threshold=7.9839,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
    ):
        import matplotlib.pyplot as plt
        import xarray as xr

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── 1. Build water / non-water coordinate sets ────────────────────────────
        water_coords = set(
            zip(
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lon"], 4),
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lat"], 4),
            )
        )
        nonwater_coords = set(
            zip(
                np.round(stats_df.loc[stats_df["std"] <= std_threshold, "lon"], 4),
                np.round(stats_df.loc[stats_df["std"] <= std_threshold, "lat"], 4),
            )
        )
        print(f"Water coords:     {len(water_coords)}")
        print(f"Non-water coords: {len(nonwater_coords)}")

        # ── 2. Pick 3 files ───────────────────────────────────────────────────────
        indices = [0, len(nc_files) // 2, len(nc_files) - 3]
        labels = ["First file", "Middle file", "Last file"]
        selected = [(nc_files[i], labels[j]) for j, i in enumerate(indices)]

        # ── 3. Plot: 2 rows (water / non-water) x 3 cols (files) ─────────────────
        fig, axes = plt.subplots(2, 3, figsize=(18, 8), sharey=False)

        for col, (file, label) in enumerate(selected):
            fname = file.split("/")[-1]
            print(f"\nLoading {fname}")

            ds = xr.open_dataset(file)
            if param not in ds:
                print(f"  WARNING: '{param}' not found, skipping")
                ds.close()
                continue

            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            mask = ~np.isnan(data)
            if "cross_track" in ds:
                ct = ds.cross_track.values.ravel()
                mask &= np.abs(ct) > 10000
            if quality_filter and qual_var in ds:
                qual = ds[qual_var].values.ravel()
                mask &= qual <= qual_threshold
            ds.close()

            lon_r = np.round(lon[mask], 4)
            lat_r = np.round(lat[mask], 4)
            sig0 = data[mask]

            is_water = np.array(
                [(lo, la) in water_coords for lo, la in zip(lon_r, lat_r)]
            )
            is_nonwater = np.array(
                [(lo, la) in nonwater_coords for lo, la in zip(lon_r, lat_r)]
            )

            water_vals = sig0[is_water]
            nonwater_vals = sig0[is_nonwater]
            print(f"  Water pts:     {len(water_vals)}")
            print(f"  Non-water pts: {len(nonwater_vals)}")

            p1, p99 = np.nanpercentile(sig0, [1, 99])

            # ── top row: water ────────────────────────────────────────────────────
            axes[0, col].hist(
                water_vals,
                bins=80,
                range=(p1, p99),
                color="steelblue",
                alpha=0.8,
                density=True,
            )
            axes[0, col].set_title(f"{label}\n{fname[:40]}", fontsize=9)
            axes[0, col].set_xlabel(f"{param} (raw)", fontsize=10)
            axes[0, col].set_ylabel("Density", fontsize=10)
            axes[0, col].text(
                0.97,
                0.95,
                f"n={len(water_vals)}",
                transform=axes[0, col].transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.6),
            )

            # ── bottom row: non-water ─────────────────────────────────────────────
            axes[1, col].hist(
                nonwater_vals,
                bins=80,
                range=(p1, p99),
                color="red",
                alpha=0.8,
                density=True,
            )
            axes[1, col].set_xlabel(f"{param} (raw)", fontsize=10)
            axes[1, col].set_ylabel("Density", fontsize=10)
            axes[1, col].text(
                0.97,
                0.95,
                f"n={len(nonwater_vals)}",
                transform=axes[1, col].transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.6),
            )

        # row labels on the left
        axes[0, 0].set_ylabel("Water\nDensity", fontsize=11, labelpad=10)
        axes[1, 0].set_ylabel("Non-water\nDensity", fontsize=11, labelpad=10)

        fig.suptitle(
            f"Raw {param} distribution — water (blue) vs non-water (red)  "
            f"[std threshold: {std_threshold}]",
            fontsize=13,
            y=1.02,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_sig0_distributions_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"\nSaved → {out_path}")
    
    def plot_sig0_distributions_all(
        self,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
    ):
        import matplotlib.pyplot as plt
        import xarray as xr

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        indices = [0, len(nc_files) // 2, len(nc_files) - 3]
        labels  = ["First file", "Middle file", "Last file"]
        selected = [(nc_files[i], labels[j]) for j, i in enumerate(indices)]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)

        for col, (file, label) in enumerate(selected):
            fname = file.split("/")[-1]
            print(f"\nLoading {fname}")

            ds = xr.open_dataset(file)
            if param not in ds:
                print(f"  WARNING: '{param}' not found, skipping")
                ds.close()
                continue

            data = np.log1p(ds[param].values.ravel())
            mask = ~np.isnan(data)
            if "cross_track" in ds:
                ct    = ds.cross_track.values.ravel()
                mask &= np.abs(ct) > 10000
            if quality_filter and qual_var in ds:
                qual  = ds[qual_var].values.ravel()
                mask &= qual <= qual_threshold
            ds.close()

            sig0 = data[mask]
            print(f"  Valid pts: {len(sig0)}")

            p1, p99 = np.nanpercentile(sig0, [1, 99])

            axes[col].hist(sig0, bins=80, range=(p1, p99),
                           color="steelblue", alpha=0.85, density=True)
            axes[col].set_title(f"{label}\n{fname[:40]}", fontsize=9)
            axes[col].set_xlabel(f"{param} (raw)", fontsize=10)
            axes[col].set_ylabel("Density", fontsize=10)
            axes[col].text(0.97, 0.95, f"n={len(sig0):,}",
                           transform=axes[col].transAxes,
                           ha="right", va="top", fontsize=9,
                           bbox=dict(facecolor="white", alpha=0.6))

        fig.suptitle(f"Raw {param} distribution — all valid points",
                     fontsize=13)
        plt.tight_layout()

        out_path = self.folder + f"/_sig0_distributions_all_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"\nSaved → {out_path}")

    """    def plot_sig0_spike_map(self, stats_df, std_threshold=None, std_percentile=75,
                         param='sig0', quality_filter=True, qual_threshold=1,
                         n_bins=80):
        '''
        For the first file, split non-water points into two populations
        based on the first local minima between the two spikes in the sig0 histogram.

        - Spike 1 (low  sig0) → likely dark surfaces, shadows, calm water edges
        - Spike 2 (high sig0) → likely urban/vegetation/dry land

        Parameters
        ----------
        stats_df       : output of computePointStatsGen(param='sig0')
        std_threshold  : absolute std cutoff for water mask
        std_percentile : used if std_threshold is None
        n_bins         : number of bins (match what you used in distributions plot)
        '''
        import matplotlib.pyplot as plt
        from scipy.signal import argrelmin
        import xarray as xr

        qual_var = f'{param}_qual'
        nc_files = [self.folder + '/' + elt + '.nc' for elt in self.listFile]

        # ── 1. Std threshold ──────────────────────────────────────────────────────
        if std_threshold is None:
            std_threshold = float(np.percentile(stats_df['std'].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_coords    = set(zip(
            np.round(stats_df.loc[stats_df['std'] >  std_threshold, 'lon'], 4),
            np.round(stats_df.loc[stats_df['std'] >  std_threshold, 'lat'], 4)
        ))
        nonwater_coords = set(zip(
            np.round(stats_df.loc[stats_df['std'] <= std_threshold, 'lon'], 4),
            np.round(stats_df.loc[stats_df['std'] <= std_threshold, 'lat'], 4)
        ))

        # ── 2. Load first file ────────────────────────────────────────────────────
        file  = nc_files[0]
        fname = file.split('/')[-1]
        print(f"\nLoading {fname}")

        ds   = xr.open_dataset(file)
        lon  = np.where(ds.longitude.values.ravel() > 180,
                        ds.longitude.values.ravel() - 360,
                        ds.longitude.values.ravel())
        lat  = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        mask = ~np.isnan(data)
        if 'cross_track' in ds:
            mask &= np.abs(ds.cross_track.values.ravel()) > 10000
        if quality_filter and qual_var in ds:
            mask &= ds[qual_var].values.ravel() <= qual_threshold
        ds.close()

        lon_r = np.round(lon[mask], 4)
        lat_r = np.round(lat[mask], 4)
        sig0  = data[mask]

        is_nonwater = np.array([(lo, la) in nonwater_coords
                                for lo, la in zip(lon_r, lat_r)])
        is_water    = np.array([(lo, la) in water_coords
                                for lo, la in zip(lon_r, lat_r)])

        nonwater_sig0 = sig0[is_nonwater]
        nonwater_lon  = lon_r[is_nonwater]
        nonwater_lat  = lat_r[is_nonwater]

        # ── 3. Bin non-water sig0 and find first local minima ─────────────────────
        p1, p99 = np.nanpercentile(nonwater_sig0, [1, 99])
        counts, bin_edges = np.histogram(nonwater_sig0, bins=n_bins, range=(p1, p99))
        bin_centers       = (bin_edges[:-1] + bin_edges[1:]) / 2

        # local minima — order=5 looks 5 bins each side, adjust if needed
        local_min_idx = argrelmin(counts, order=5)[0]

        if len(local_min_idx) == 0:
            print("No local minima found — try adjusting n_bins or order.")
            return

        # first local minima separates the two spikes
        split_idx   = local_min_idx[0]
        split_value = bin_centers[split_idx]
        print(f"First local minima at sig0 = {split_value:.4f}  (bin {split_idx})")

        spike1 = nonwater_sig0 <= split_value   # low sig0
        spike2 = nonwater_sig0 >  split_value   # high sig0

        spike1_lon = nonwater_lon[spike1];  spike1_lat = nonwater_lat[spike1]
        spike2_lon = nonwater_lon[spike2];  spike2_lat = nonwater_lat[spike2]
        water_lon  = lon_r[is_water];       water_lat  = lat_r[is_water]

        print(f"Spike 1 (sig0 ≤ {split_value:.2f}): {spike1.sum()} pts")
        print(f"Spike 2 (sig0 >  {split_value:.2f}): {spike2.sum()} pts")
        print(f"Water:                               {is_water.sum()} pts")

        # ── 4. Plot histogram with split line ─────────────────────────────────────
        fig, axes = plt.subplots(1, 3, figsize=(20, 5),
                                gridspec_kw={'width_ratios': [1, 1.5, 1.5]})

        axes[0].bar(bin_centers, counts, width=(bin_edges[1]-bin_edges[0]),
                    color='red', alpha=0.7)
        axes[0].axvline(split_value, color='black', linestyle='--', lw=1.5,
                        label=f'split = {split_value:.2f}')
        for m in local_min_idx:
            axes[0].axvline(bin_centers[m], color='gray', linestyle=':', lw=1)
        axes[0].set_xlabel(f'{param} (raw)', fontsize=11)
        axes[0].set_ylabel('Count',          fontsize=11)
        axes[0].set_title('Non-water histogram\nwith detected split', fontsize=10)
        axes[0].legend(fontsize=9)

        # ── 5. Map: spike 1 ───────────────────────────────────────────────────────
        for ax, s_lon, s_lat, color, spike_label in [
            (axes[1], spike1_lon, spike1_lat, 'orange',    f'Spike 1 (sig0 ≤ {split_value:.2f})'),
            (axes[2], spike2_lon, spike2_lat, 'darkgreen', f'Spike 2 (sig0 > {split_value:.2f})'),
        ]:
            try:
                import cartopy.crs as ccrs
                import cartopy.feature as cfeature
                from mpl_toolkits.axes_grid1 import make_axes_locatable
                # re-create as cartopy axis
                pos = ax.get_position()
                ax.remove()
                idx = list(axes).index(ax) if ax in axes else 1
            except Exception:
                pass

            try:
                import cartopy.crs as ccrs
                import cartopy.feature as cfeature
            except ImportError:
                pass

        # rebuild the two map axes properly with cartopy
        fig.clear()
        fig, axes = plt.subplots(1, 3, figsize=(20, 6),
                                gridspec_kw={'width_ratios': [1, 1.5, 1.5]})

        # histogram again
        axes[0].bar(bin_centers, counts, width=(bin_edges[1]-bin_edges[0]),
                    color='red', alpha=0.7)
        axes[0].axvline(split_value, color='black', linestyle='--', lw=1.5,
                        label=f'split = {split_value:.2f}')
        axes[0].set_xlabel(f'{param} (raw)', fontsize=11)
        axes[0].set_ylabel('Count',          fontsize=11)
        axes[0].set_title('Non-water histogram\nwith detected split', fontsize=10)
        axes[0].legend(fontsize=9)

        for ax_idx, (s_lon, s_lat, w_lon, w_lat, color, spike_label) in enumerate([
            (spike1_lon, spike1_lat, water_lon, water_lat, 'orange',    f'Spike 1 ≤{split_value:.2f}'),
            (spike2_lon, spike2_lat, water_lon, water_lat, 'darkgreen', f'Spike 2 >{split_value:.2f}'),
        ], start=1):
            ax = axes[ax_idx]
            try:
                import cartopy.crs as ccrs
                import cartopy.feature as cfeature
                from cartopy.mpl.geoaxes import GeoAxes
                pos = ax.get_position()
                axes[ax_idx].remove()
                new_ax = fig.add_axes(pos, projection=ccrs.PlateCarree())
                new_ax.add_feature(cfeature.COASTLINE, lw=0.5)
                new_ax.add_feature(cfeature.BORDERS,   lw=0.3, linestyle=':')
                new_ax.add_feature(cfeature.LAND,      facecolor='lightgray', alpha=0.4)
                kw = dict(transform=ccrs.PlateCarree())
                ax = new_ax
            except Exception:
                kw = {}

            ax.scatter(w_lon,  w_lat,  c='steelblue', s=3, alpha=0.5,
                    linewidths=0, zorder=2, label='Water', **kw)
            ax.scatter(s_lon,  s_lat,  c=color,       s=3, alpha=0.8,
                    linewidths=0, zorder=3, label=spike_label, **kw)
            ax.set_title(f'{spike_label}\n{fname[:35]}', fontsize=9)
            ax.legend(fontsize=8, loc='lower left')

        fig.suptitle(f'sig0 spike decomposition — non-water pts  '
                    f'[std threshold: {std_threshold:.4f}]',
                    fontsize=13, y=1.01)
        plt.tight_layout()

        out_path = self.folder + f'/_sig0_spikes_{param}.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"\nSaved → {out_path}")

        return split_value"""

    def plot_sig0_spike_map(
        self,
        stats_df,
        std_threshold=None,
        std_percentile=75,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
        n_bins=80,
        grid_spacing=1 / 500,
    ):
        import matplotlib.pyplot as plt
        from scipy.signal import argrelmin
        import xarray as xr
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── 1. Std threshold ──────────────────────────────────────────────────────
        if std_threshold is None:
            std_threshold = float(
                np.percentile(stats_df["std"].dropna(), std_percentile)
            )
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_coords = set(
            zip(
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lon"], 4),
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lat"], 4),
            )
        )
        nonwater_coords = set(
            zip(
                np.round(stats_df.loc[stats_df["std"] <= std_threshold, "lon"], 4),
                np.round(stats_df.loc[stats_df["std"] <= std_threshold, "lat"], 4),
            )
        )

        # ── 2. Load first file ────────────────────────────────────────────────────
        file = nc_files[-3]
        fname = file.split("/")[-1]
        print(f"\nLoading {fname}")

        ds = xr.open_dataset(file)
        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        mask = ~np.isnan(data)
        if "cross_track" in ds:
            mask &= np.abs(ds.cross_track.values.ravel()) > 10000
        if quality_filter and qual_var in ds:
            mask &= ds[qual_var].values.ravel() <= qual_threshold
        ds.close()

        lon_r = np.round(lon[mask], 4)
        lat_r = np.round(lat[mask], 4)
        sig0 = data[mask]

        is_nonwater = np.array(
            [(lo, la) in nonwater_coords for lo, la in zip(lon_r, lat_r)]
        )
        is_water = np.array([(lo, la) in water_coords for lo, la in zip(lon_r, lat_r)])

        nonwater_sig0 = sig0[is_nonwater]
        nonwater_lon = lon_r[is_nonwater]
        nonwater_lat = lat_r[is_nonwater]
        water_lon = lon_r[is_water]
        water_lat = lat_r[is_water]

        # ── 3. Detect split ───────────────────────────────────────────────────────
        p1, p99 = np.nanpercentile(nonwater_sig0, [1, 99])
        counts, bin_edges = np.histogram(nonwater_sig0, bins=n_bins, range=(p1, p99))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        local_min_idx = argrelmin(counts, order=5)[0]
        if len(local_min_idx) == 0:
            print("No local minima found — try adjusting n_bins.")
            return

        split_value = bin_centers[local_min_idx[0]]
        print(f"Split at sig0 = {split_value:.4f}")

        spike1_mask = nonwater_sig0 <= split_value
        spike2_mask = nonwater_sig0 > split_value

        # ── 4. Grid helper ────────────────────────────────────────────────────────
        region = [
            self.bbox["lon_min"],
            self.bbox["lon_max"],
            self.bbox["lat_min"],
            self.bbox["lat_max"],
        ]

        lon_edges = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
        lat_edges = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
        lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
        lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
        n_lon, n_lat = len(lon_centers), len(lat_centers)

        def to_grid(lons, lats):
            """Return grid center coordinates for each input point."""
            li = np.clip(
                np.searchsorted(lon_edges, lons, side="right") - 1, 0, n_lon - 1
            )
            la = np.clip(
                np.searchsorted(lat_edges, lats, side="right") - 1, 0, n_lat - 1
            )
            # unique cells only
            cells = np.unique(np.stack([li, la], axis=1), axis=0)
            return lon_centers[cells[:, 0]], lat_centers[cells[:, 1]]

        g_water_lon, g_water_lat = to_grid(water_lon, water_lat)
        g_spike1_lon, g_spike1_lat = to_grid(
            nonwater_lon[spike1_mask], nonwater_lat[spike1_mask]
        )
        g_spike2_lon, g_spike2_lat = to_grid(
            nonwater_lon[spike2_mask], nonwater_lat[spike2_mask]
        )

        print(
            f"Gridded — Water: {len(g_water_lon)}  "
            f"Spike1: {len(g_spike1_lon)}  Spike2: {len(g_spike2_lon)}"
        )

        # ── 5. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(20, 6))

        # histogram
        ax0 = fig.add_subplot(1, 3, 1)
        ax0.bar(
            bin_centers,
            counts,
            width=(bin_edges[1] - bin_edges[0]),
            color="red",
            alpha=0.7,
        )
        ax0.axvline(
            split_value,
            color="black",
            linestyle="--",
            lw=1.5,
            label=f"split = {split_value:.2f}",
        )
        for m in local_min_idx:
            ax0.axvline(bin_centers[m], color="gray", linestyle=":", lw=1)
        ax0.set_xlabel(f"{param} (raw)", fontsize=11)
        ax0.set_ylabel("Count", fontsize=11)
        ax0.set_title("Non-water histogram", fontsize=10)
        ax0.legend(fontsize=9)

        # two map subplots
        for col, (g_lon, g_lat, color, spike_label) in enumerate(
            [
                (
                    g_spike1_lon,
                    g_spike1_lat,
                    "orange",
                    f"Spike 1  sig0 ≤ {split_value:.2f}",
                ),
                (
                    g_spike2_lon,
                    g_spike2_lat,
                    "darkgreen",
                    f"Spike 2  sig0 >  {split_value:.2f}",
                ),
            ],
            start=2,
        ):
            ax = fig.add_subplot(1, 3, col, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            kw = dict(transform=ccrs.PlateCarree())

            ax.scatter(
                g_water_lon,
                g_water_lat,
                c="steelblue",
                s=3,
                alpha=0.5,
                linewidths=0,
                zorder=2,
                label="Water",
                **kw,
            )
            ax.scatter(
                g_lon,
                g_lat,
                c=color,
                s=3,
                alpha=0.8,
                linewidths=0,
                zorder=3,
                label=spike_label,
                **kw,
            )

            ax.set_title(f"{spike_label}\n{fname[:35]}", fontsize=9)
            ax.legend(fontsize=8, loc="lower left")

        fig.suptitle(
            f"sig0 spike decomposition  [std threshold: {std_threshold:.4f}]",
            fontsize=13,
            y=1.01,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_sig0_spikes_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

        return split_value

    def plot_sig0_spike_mapRework(
        self,
        stats_df,
        water_prob,
        prob_thresh=0.6,
        std_percentile=75,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
        n_bins=80,
        grid_spacing=1 / 500,
    ):
        import matplotlib.pyplot as plt
        from scipy.signal import argrelmin
        import xarray as xr
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── 1. Std threshold ──────────────────────────────────────────────────────
        """if std_threshold is None:
            std_threshold = float(np.percentile(stats_df['std'].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")"""

        water_coords = set(
            zip(
                np.round(
                    water_prob.loc[water_prob["water_prob"] < prob_thresh, "lon"], 4
                ),
                np.round(
                    water_prob.loc[water_prob["water_prob"] < prob_thresh, "lat"], 4
                ),
            )
        )
        nonwater_coords = set(
            zip(
                np.round(
                    water_prob.loc[water_prob["water_prob"] >= prob_thresh, "lon"], 4
                ),
                np.round(
                    water_prob.loc[water_prob["water_prob"] >= prob_thresh, "lat"], 4
                ),
            )
        )

        # ── 2. Load first file ────────────────────────────────────────────────────
        file = nc_files[-3]
        fname = file.split("/")[-1]
        print(f"\nLoading {fname}")

        ds = xr.open_dataset(file)
        lon = np.where(
            ds.longitude.values.ravel() > 180,
            ds.longitude.values.ravel() - 360,
            ds.longitude.values.ravel(),
        )
        lat = ds.latitude.values.ravel()
        data = ds[param].values.ravel()

        mask = ~np.isnan(data)
        if "cross_track" in ds:
            mask &= np.abs(ds.cross_track.values.ravel()) > 10000
        if quality_filter and qual_var in ds:
            mask &= ds[qual_var].values.ravel() <= qual_threshold
        ds.close()

        lon_r = np.round(lon[mask], 4)
        lat_r = np.round(lat[mask], 4)
        sig0 = data[mask]

        is_nonwater = np.array(
            [(lo, la) in nonwater_coords for lo, la in zip(lon_r, lat_r)]
        )
        is_water = np.array([(lo, la) in water_coords for lo, la in zip(lon_r, lat_r)])

        nonwater_sig0 = sig0[is_nonwater]
        nonwater_lon = lon_r[is_nonwater]
        nonwater_lat = lat_r[is_nonwater]
        water_lon = lon_r[is_water]
        water_lat = lat_r[is_water]

        # ── 3. Detect split ───────────────────────────────────────────────────────
        p1, p99 = np.nanpercentile(nonwater_sig0, [1, 99])
        counts, bin_edges = np.histogram(nonwater_sig0, bins=n_bins, range=(p1, p99))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        local_min_idx = argrelmin(counts, order=5)[0]
        if len(local_min_idx) == 0:
            print("No local minima found — try adjusting n_bins.")
            return

        split_value = bin_centers[local_min_idx[0]]
        print(f"Split at sig0 = {split_value:.4f}")

        spike1_mask = nonwater_sig0 <= split_value
        spike2_mask = nonwater_sig0 > split_value

        # ── 4. Grid helper ────────────────────────────────────────────────────────
        region = [
            self.bbox["lon_min"],
            self.bbox["lon_max"],
            self.bbox["lat_min"],
            self.bbox["lat_max"],
        ]

        lon_edges = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
        lat_edges = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
        lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
        lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
        n_lon, n_lat = len(lon_centers), len(lat_centers)

        def to_grid(lons, lats):
            """Return grid center coordinates for each input point."""
            li = np.clip(
                np.searchsorted(lon_edges, lons, side="right") - 1, 0, n_lon - 1
            )
            la = np.clip(
                np.searchsorted(lat_edges, lats, side="right") - 1, 0, n_lat - 1
            )
            # unique cells only
            cells = np.unique(np.stack([li, la], axis=1), axis=0)
            return lon_centers[cells[:, 0]], lat_centers[cells[:, 1]]

        g_water_lon, g_water_lat = to_grid(water_lon, water_lat)
        g_spike1_lon, g_spike1_lat = to_grid(
            nonwater_lon[spike1_mask], nonwater_lat[spike1_mask]
        )
        g_spike2_lon, g_spike2_lat = to_grid(
            nonwater_lon[spike2_mask], nonwater_lat[spike2_mask]
        )

        print(
            f"Gridded — Water: {len(g_water_lon)}  "
            f"Spike1: {len(g_spike1_lon)}  Spike2: {len(g_spike2_lon)}"
        )

        # ── 5. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(20, 6))

        # histogram
        ax0 = fig.add_subplot(1, 3, 1)
        ax0.bar(
            bin_centers,
            counts,
            width=(bin_edges[1] - bin_edges[0]),
            color="red",
            alpha=0.7,
        )
        ax0.axvline(
            split_value,
            color="black",
            linestyle="--",
            lw=1.5,
            label=f"split = {split_value:.2f}",
        )
        for m in local_min_idx:
            ax0.axvline(bin_centers[m], color="gray", linestyle=":", lw=1)
        ax0.set_xlabel(f"{param} (raw)", fontsize=11)
        ax0.set_ylabel("Count", fontsize=11)
        ax0.set_title("Non-water histogram", fontsize=10)
        ax0.legend(fontsize=9)

        # two map subplots
        for col, (g_lon, g_lat, color, spike_label) in enumerate(
            [
                (
                    g_spike1_lon,
                    g_spike1_lat,
                    "orange",
                    f"Spike 1  sig0 ≤ {split_value:.2f}",
                ),
                (
                    g_spike2_lon,
                    g_spike2_lat,
                    "darkgreen",
                    f"Spike 2  sig0 >  {split_value:.2f}",
                ),
            ],
            start=2,
        ):
            ax = fig.add_subplot(1, 3, col, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
            ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)
            kw = dict(transform=ccrs.PlateCarree())

            ax.scatter(
                g_water_lon,
                g_water_lat,
                c="steelblue",
                s=3,
                alpha=0.5,
                linewidths=0,
                zorder=2,
                label="Water",
                **kw,
            )
            ax.scatter(
                g_lon,
                g_lat,
                c=color,
                s=3,
                alpha=0.8,
                linewidths=0,
                zorder=3,
                label=spike_label,
                **kw,
            )

            ax.set_title(f"{spike_label}\n{fname[:35]}", fontsize=9)
            ax.legend(fontsize=8, loc="lower left")

        fig.suptitle(
            f"sig0 spike decomposition  [waterProb: {water_prob:.4f}]",
            fontsize=13,
            y=1.01,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_sig0_spikes_{param}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved → {out_path}")

        return split_value

    """   def plot_sig0_spike_map(self, stats_df, std_threshold=None, std_percentile=80,
                         param='sig0', quality_filter=True, qual_threshold=1,
                         n_bins=80, grid_spacing=1/500):
        import matplotlib.pyplot as plt
        from scipy.signal import argrelmin
        import xarray as xr
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        qual_var = f'{param}_qual'
        nc_files = [self.folder + '/' + elt + '.nc' for elt in self.listFile]

        # ── 1. Std threshold ──────────────────────────────────────────────────────
        if std_threshold is None:
            std_threshold = float(np.percentile(stats_df['std'].dropna(), std_percentile))
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_coords    = set(zip(
            np.round(stats_df.loc[stats_df['std'] >  std_threshold, 'lon'], 4),
            np.round(stats_df.loc[stats_df['std'] >  std_threshold, 'lat'], 4)
        ))

        result= water_coords*0

        # ── 2. Load first file ────────────────────────────────────────────────────
        
        for file in nc_files:
            fname = file.split('/')[-1]
            print(f"\nLoading {fname}")

            ds   = xr.open_dataset(file)
            lon  = np.where(ds.longitude.values.ravel() > 180,
                            ds.longitude.values.ravel() - 360,
                            ds.longitude.values.ravel())
            lat  = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            mask = ~np.isnan(data)
            if 'cross_track' in ds:
                mask &= np.abs(ds.cross_track.values.ravel()) > 10000
            if quality_filter and qual_var in ds:
                mask &= ds[qual_var].values.ravel() <= qual_threshold
            ds.close()

            lon_r = np.round(lon[mask], 4)
            lat_r = np.round(lat[mask], 4)
            sig0  = data[mask]

            is_water    = np.array([(lo, la) in water_coords    for lo, la in zip(lon_r, lat_r)])

            water_sig0 = sig0[is_water]

            water_lon     = lon_r[is_water]
            water_lat     = lat_r[is_water]

            # ── 3. Detect split ───────────────────────────────────────────────────────
            p1, p99 = np.nanpercentile(water_sig0, [1, 99])
            counts, bin_edges = np.histogram(water_sig0, bins=n_bins, range=(p1, p99))
            bin_centers       = (bin_edges[:-1] + bin_edges[1:]) / 2

            local_min_idx = argrelmin(counts, order=5)[0]
            if len(local_min_idx) == 0:
                print("No local minima found — try adjusting n_bins.")
                return

            split_value = bin_centers[local_min_idx[0]]
            print(f"Split at sig0 = {split_value:.4f}")

            spike1_mask = water_sig0 <= split_value
            spike2_mask = water_sig0 >  split_value

            # ── 4. Grid helper ────────────────────────────────────────────────────────
            region = [self.bbox['lon_min'], self.bbox['lon_max'],
                    self.bbox['lat_min'], self.bbox['lat_max']]

            lon_edges  = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
            lat_edges  = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
            lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
            lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
            n_lon, n_lat = len(lon_centers), len(lat_centers)

        def to_grid(lons, lats):
            '''Return grid center coordinates for each input point.'''
            li = np.clip(np.searchsorted(lon_edges, lons, side='right') - 1, 0, n_lon - 1)
            la = np.clip(np.searchsorted(lat_edges, lats, side='right') - 1, 0, n_lat - 1)
            # unique cells only
            cells = np.unique(np.stack([li, la], axis=1), axis=0)
            return lon_centers[cells[:, 0]], lat_centers[cells[:, 1]]

        g_water_lon,  g_water_lat  = to_grid(water_lon,                water_lat)
        g_spike1_lon, g_spike1_lat = to_grid(nonwater_lon[spike1_mask], nonwater_lat[spike1_mask])
        g_spike2_lon, g_spike2_lat = to_grid(nonwater_lon[spike2_mask], nonwater_lat[spike2_mask])

        print(f"Gridded — Water: {len(g_water_lon)}  "
            f"Spike1: {len(g_spike1_lon)}  Spike2: {len(g_spike2_lon)}")

        # ── 5. Plot ───────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(20, 6))

        # histogram
        ax0 = fig.add_subplot(1, 3, 1)
        ax0.bar(bin_centers, counts, width=(bin_edges[1] - bin_edges[0]),
                color='red', alpha=0.7)
        ax0.axvline(split_value, color='black', linestyle='--', lw=1.5,
                    label=f'split = {split_value:.2f}')
        for m in local_min_idx:
            ax0.axvline(bin_centers[m], color='gray', linestyle=':', lw=1)
        ax0.set_xlabel(f'{param} (raw)', fontsize=11)
        ax0.set_ylabel('Count',          fontsize=11)
        ax0.set_title('Non-water histogram', fontsize=10)
        ax0.legend(fontsize=9)

        # two map subplots
        for col, (g_lon, g_lat, color, spike_label) in enumerate([
            (g_spike1_lon, g_spike1_lat, 'orange',    f'Spike 1  sig0 ≤ {split_value:.2f}'),
            (g_spike2_lon, g_spike2_lat, 'darkgreen', f'Spike 2  sig0 >  {split_value:.2f}'),
        ], start=2):
            ax = fig.add_subplot(1, 3, col, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, lw=0.5)
            ax.add_feature(cfeature.BORDERS,   lw=0.3, linestyle=':')
            ax.add_feature(cfeature.LAND,      facecolor='lightgray', alpha=0.4)
            kw = dict(transform=ccrs.PlateCarree())

            ax.scatter(g_water_lon, g_water_lat,
                    c='steelblue', s=3, alpha=0.5, linewidths=0,
                    zorder=2, label='Water', **kw)
            ax.scatter(g_lon, g_lat,
                    c=color, s=3, alpha=0.8, linewidths=0,
                    zorder=3, label=spike_label, **kw)

            ax.set_title(f'{spike_label}\n{fname[:35]}', fontsize=9)
            ax.legend(fontsize=8, loc='lower left')

        fig.suptitle(f'sig0 spike decomposition  [std threshold: {std_threshold:.4f}]',
                    fontsize=13, y=1.01)
        plt.tight_layout()

        out_path = self.folder + f'/_sig0_spikes_{param}.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved → {out_path}")

        return split_value"""

    def compute_water_spike_probability(
        self,
        stats_df,
        std_threshold=None,
        std_percentile=75,
        param="sig0",
        quality_filter=True,
        qual_threshold=1,
        n_bins=80,
        grid_spacing=1 / 500,
        vmin=0,
    ):
        """
        For each water point (high std), compute the probability that its sig0
        is above the split value (spike 2) across all files.

        If no local minima is found for a file, all water points count as spike 2.

        Parameters
        ----------
        stats_df       : output of computePointStatsGen(param='sig0')
        std_threshold  : absolute std cutoff for water mask
        std_percentile : used if std_threshold is None
        n_bins         : bins for histogram split detection
        grid_spacing   : grid resolution in degrees
        """
        from scipy.signal import argrelmin
        import xarray as xr

        qual_var = f"{param}_qual"
        nc_files = [self.folder + "/" + elt + ".nc" for elt in self.listFile]

        # ── 1. Std threshold ──────────────────────────────────────────────────────
        if std_threshold is None:
            std_threshold = float(
                np.percentile(stats_df["std"].dropna(), std_percentile)
            )
            print(f"Std threshold (p{std_percentile}): {std_threshold:.4f}")
        else:
            print(f"Std threshold (manual): {std_threshold:.4f}")

        water_coords = set(
            zip(
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lon"], 4),
                np.round(stats_df.loc[stats_df["std"] > std_threshold, "lat"], 4),
            )
        )
        print(f"Water coords: {len(water_coords)}")

        # ── 2. Accumulators keyed by (lon, lat) ───────────────────────────────────
        spike2_hits = {}  # (lon, lat) -> n times above split
        total_seen = {}  # (lon, lat) -> n times point was present

        # ── 3. Loop all files ─────────────────────────────────────────────────────
        for file in nc_files:
            fname = file.split("/")[-1]

            ds = xr.open_dataset(file)
            if param not in ds:
                print(f"  WARNING: '{param}' not in {fname}, skipping")
                ds.close()
                continue

            lon = np.where(
                ds.longitude.values.ravel() > 180,
                ds.longitude.values.ravel() - 360,
                ds.longitude.values.ravel(),
            )
            lat = ds.latitude.values.ravel()
            data = ds[param].values.ravel()

            mask = ~np.isnan(data)
            if "cross_track" in ds:
                mask &= np.abs(ds.cross_track.values.ravel()) > 10000
            if quality_filter and qual_var in ds:
                mask &= ds[qual_var].values.ravel() <= qual_threshold
            ds.close()

            lon_r = np.round(lon[mask], 4)
            lat_r = np.round(lat[mask], 4)
            sig0 = data[mask]

            # keep only water points
            is_water = np.array(
                [(lo, la) in water_coords for lo, la in zip(lon_r, lat_r)], dtype=bool
            )
            water_sig0 = sig0[is_water]
            water_lon = lon_r[is_water]
            water_lat = lat_r[is_water]

            if len(water_sig0) == 0:
                print(f"  {fname}: no water points found, skipping")
                continue

            # ── detect split ──────────────────────────────────────────────────────
            p1, p99 = np.nanpercentile(water_sig0, [1, 99])
            counts, bin_edges = np.histogram(water_sig0, bins=n_bins, range=(p1, p99))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            local_min_idx = argrelmin(counts, order=5)[0]

            if len(local_min_idx) == 0:
                # no split — count everything as spike 2
                split_value = -np.inf
                print(f"  {fname}: no split found, all water counted as spike 2")
            else:
                split_value = bin_centers[local_min_idx[0]]
                print(f"  {fname}: split at {split_value:.4f}")

            is_spike2 = water_sig0 > split_value

            # ── accumulate ────────────────────────────────────────────────────────
            for lo, la, above in zip(water_lon, water_lat, is_spike2):
                key = (lo, la)
                total_seen[key] = total_seen.get(key, 0) + 1
                spike2_hits[key] = spike2_hits.get(key, 0) + int(above)

        # ── 4. Build result dataframe ─────────────────────────────────────────────
        rows = []
        for key in total_seen:
            lo, la = key
            total = total_seen[key]
            hits = spike2_hits[key]
            rows.append(
                {
                    "lon": lo,
                    "lat": la,
                    "spike2_prob": hits / total,
                    "spike2_hits": hits,
                    "total_seen": total,
                }
            )

        result_df = pd.DataFrame(rows)
        out_path = self.folder + f"/_water_spike2_probability_{param}.csv"
        result_df.to_csv(out_path, index=False)
        print(f"\nSaved → {out_path}  ({len(result_df)} water points)")

        # ── 5. Plot ───────────────────────────────────────────────────────────────
        self._plot_water_spike_probability(
            result_df, std_threshold, param, grid_spacing, vmin=vmin
        )

        return result_df

    def _plot_water_spike_probability(
        self, result_df, std_threshold, param="sig0", grid_spacing=1 / 500, vmin=0
    ):
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        # grid the points
        region = [
            self.bbox["lon_min"],
            self.bbox["lon_max"],
            self.bbox["lat_min"],
            self.bbox["lat_max"],
        ]
        lon_edges = np.arange(region[0], region[1] + grid_spacing, grid_spacing)
        lat_edges = np.arange(region[2], region[3] + grid_spacing, grid_spacing)
        lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
        lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
        n_lon, n_lat = len(lon_centers), len(lat_centers)

        li = np.clip(
            np.searchsorted(lon_edges, result_df["lon"].values, side="right") - 1,
            0,
            n_lon - 1,
        )
        la = np.clip(
            np.searchsorted(lat_edges, result_df["lat"].values, side="right") - 1,
            0,
            n_lat - 1,
        )

        # average probability per cellcond
        prob_grid = np.full((n_lat, n_lon), np.nan)
        count_grid = np.zeros((n_lat, n_lon))
        sum_grid = np.zeros((n_lat, n_lon))
        np.add.at(sum_grid, (la, li), result_df["spike2_prob"].values)
        np.add.at(count_grid, (la, li), 1)
        valid = count_grid > 0
        prob_grid[valid] = sum_grid[valid] / count_grid[valid]

        lons_g, lats_g = np.meshgrid(lon_centers, lat_centers)
        plot_lon = lons_g[valid]
        plot_lat = lats_g[valid]
        plot_prob = prob_grid[valid]

        mask = plot_prob >= vmin

        plot_prob = plot_prob[mask]
        plot_lon = plot_lon[mask]
        plot_lat = plot_lat[mask]

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=":")
        ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.4)

        sc = ax.scatter(
            plot_lon,
            plot_lat,
            c=plot_prob,
            cmap="RdYlBu",
            s=4,
            vmin=vmin,
            vmax=1,
            alpha=0.85,
            linewidths=0,
            transform=ccrs.PlateCarree(),
        )

        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label("P(spike 2 | water)", fontsize=10)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

        info = (
            f"std threshold: {std_threshold:.4f}  |  "
            f"water pts: {len(result_df)}  |  "
            f"files: {len(self.listFile)}"
        )
        ax.text(
            0.01,
            0.02,
            info,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
        )

        ax.set_title(
            f"Probability of high sig0 (spike 2) over water points — {param}",
            fontsize=13,
        )
        plt.tight_layout()

        out_path = self.folder + f"/_water_spike2_probability_{param}_map.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved map → {out_path}")
    def plot_sig0_map(self, file_index=0, quality_filter=True, qual_threshold=1):
        import xarray as xr
        import matplotlib.pyplot as plt

        fname = self.listFile[file_index]
        fpath = self.folder + '/' + fname + '.nc'

        ds = xr.open_dataset(fpath)
        lon  = np.where(ds.longitude.values.ravel() > 180,
                        ds.longitude.values.ravel() - 360,
                        ds.longitude.values.ravel())
        lat  = ds.latitude.values.ravel()
        sig0 = np.log1p(ds['sig0'].values.ravel().astype(np.float32))

        mask = ~np.isnan(sig0)
        mask &= (lon >= self.bbox['lon_min']) & (lon <= self.bbox['lon_max'])
        mask &= (lat >= self.bbox['lat_min']) & (lat <= self.bbox['lat_max'])
        if 'cross_track' in ds:
            mask &= np.abs(ds.cross_track.values.ravel()) > 10000
        if quality_filter and 'sig0_qual' in ds:
            mask &= ds['sig0_qual'].values.ravel() <= qual_threshold
        ds.close()

        log_sig0 = np.log1p(np.clip(sig0[mask], 0, None))

        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(lon[mask], lat[mask], c=log_sig0,
                        cmap='RdYlBu', s=5, linewidths=0, alpha=0.9)
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cb.set_label('log1p(sig0)', fontsize=10)
        ax.set_title(f'log1p(sig0)  —  {fname[:60]}', fontsize=10)
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        plt.tight_layout()
        plt.savefig(self.folder + f'/_sig0_log_map_idx{file_index}.png',
                    dpi=150, bbox_inches='tight')
        plt.show()

def _validMask(ds, cross_track_min=10000):
    """
    Returns a boolean mask of valid pixels, excluding:
      - NaN WSE values
      - Nadir gap (cross_track distance below threshold, in meters)
      - Optionally: poor quality flags
    """
    wse = ds.wse.values
    mask = ~np.isnan(wse)

    # -- Nadir gap mask via cross_track distance --
    if "cross_track" in ds:
        ct = ds.cross_track.values
        # nadir gap is where |cross_track| is small
        mask &= np.abs(ct) > cross_track_min  # default: exclude within 10km of nadir

    # -- Optional: quality flag mask --
    if "wse_qual" in ds:
        qual = ds.wse_qual.values
        mask &= qual <= 1  # 0=good, 1=suspect, 2=degraded, 3=bad

    return mask


if __name__ == "__main__":
    LoaderTest = Loader()
    LoaderTest.dateSelectFilesandRes()
    print(LoaderTest.listFile)
    LoaderTest.inspect()
    # print(LoaderTest.CompReach())
    # LoaderTest.testMap()
    # LoaderTest.plot_all_files_on_map_exclusion_once(
    # listIdx=[4,1,21]
    #   )
    # LoaderTest.plotAnimation()
    # LoaderTest.getInfo('wse_uncert')
    """
    bboxSahara = {
    "lon_min": -11.524902,
    "lon_max": -6.954102,
    "lat_min": 21.959285,
    "lat_max": 26.423934
    }

    bbox=    LoaderSahara=Loader(bbox=bboxSahara,datemin=datetime.date(2025,1,1),datemax=datetime.date(2025,4,20))
    LoaderSahara.dateSelectFilesandRes()

    """
    folder = "Stat"

    # /home/alinux2/Desktop/thesis/codeCleaned/Download/SWOT_L2_HR_Raster_250m_UTM30T_N_x_x_x_044_348_038F_20260115T193639_20260115T193700_PID0_01.nc
    # LoaderTest.checkOverlapReloaded()
    # results_df, freq_df = LoaderTest.checkOverlapFreq()
    # LoaderTest.plot_frequency_map(freq_df)

    # Or load from CSV if you already ran checkOverlap:
    # freq_df = pd.read_csv(folder + '/_point_frequencies.csv')
    # LoaderTest.plot_frequency_map(freq_df)
    # LoaderTest.animateWSE()

    """stats_df = LoaderTest.computePointStats()

    LoaderTest.plot_mean_map(stats_df)
    LoaderTest.plot_std_map(stats_df)

    # Or reload from CSV later (note: 'values' column comes back as strings)
    import ast
    stats_df = pd.read_csv(folder + '/_point_stats.csv')
    stats_df['values'] = stats_df['values'].apply(ast.literal_eval)"""

    # WSE with quality filter (default)
    """stats_wse = LoaderTest.computePointStatsGen(param='wse', quality_filter=True, qual_threshold=1)
    LoaderTest.plot_mean_mapGen(stats_wse)
    LoaderTest.plot_std_mapGen(stats_wse)
    LoaderTest.plot_frequency_mapGen(stats_wse)"""

    # sig0 without quality filter
    # stats_sig0 = LoaderTest.computePointStatsGen(param='sig0', quality_filter=True)
    # LoaderTest.plot_mean_mapGen(stats_sig0)
    # LoaderTest.plot_std_mapGenFunc(stats_sig0)
    # LoaderTest.plot_frequency_mapGen(stats_sig0)
    """
    # water_frac, stricter quality (good only)
    stats_frac = LoaderTest.computePointStatsGen(param='water_frac', quality_filter=True, qual_threshold=0)
    LoaderTest.plot_mean_mapGen(stats_frac)
    LoaderTest.plot_std_mapGen(stats_frac)
    LoaderTest.plot_frequency_mapGen(stats_frac)
    


    stats_waterarea = LoaderTest.computePointStatsGen(param='water_area', quality_filter=True, qual_threshold=1)
    LoaderTest.plot_mean_mapGen(stats_waterarea)
    LoaderTest.plot_std_mapGen(stats_waterarea)
    LoaderTest.plot_frequency_mapGen(stats_waterarea)"""
    """stats_waterarea=pd.read_csv('DownloadTestStat/FinalStatPlot/' + '/_point_stats_water_frac.csv')
    print(stats_waterarea.head())
    mask = (
        stats_waterarea['mean'].notna() &
        (stats_waterarea['mean'] < 1.2)  & (stats_waterarea['mean'] > 0.7)
    )    
    stats_waterarea=stats_waterarea[mask]
    LoaderTest.plot_mean_mapGenMask(stats_waterarea)"""

    stats_waterarea = pd.read_csv("DownloadTestStat/" + "_point_stats_sig0.csv")
    mask = stats_waterarea["std"].notna()

    # LoaderTest.plot_std_mapGen(stats_waterarea[mask])

    # Show std of kept points, gray out noisy ones — threshold at 75th percentile
    LoaderTest.plot_std_mapGenMaskStdOnly(
        stats_waterarea, mask=mask, std_percentile=90, show="std"
    )

    # Show mean of kept points instead
    # LoaderTest.plot_std_mapGenMaskStd(stats_waterarea, mask=mask, std_percentile=70, show='mean')
    # Default: flag points beyond ±2σ
    # outliers = LoaderTest.plot_outlier_map(stats_waterarea, n_std=2)

    # Stricter: ±3σ, custom column names

    # outliers = LoaderTest.detect_temporal_outliers(
    #   stats_waterarea,file_idx=15, n_std=3,param='wse')

    # result_df = LoaderTest.computeWaterProbability(threshold=3.0)

    # Or reload later and just replot:
    """result_df = pd.read_csv('DownloadTestStat/_water_probability_sig0.csv')
    #LoaderTest._plot_water_probability(result_df, threshold=3.0)

    # Show everything below 30% water probability
    df_low = LoaderTest.plot_water_probability_filtered(result_df, max_prob=0.5)

    # Or stricter — basically never water
    df_dry = LoaderTest.plot_water_probability_filtered(result_df, max_prob=0.5, threshold=3.0)"""
    """import pandas as pd

    stats_df = pd.read_csv('DownloadTestStat/_point_stats_sig0.csv')

    # Top 25% most variable points
    high_std_df = LoaderTest.plot_high_std_sig0(stats_df, std_percentile=90)

    # Or with a manual threshold
    high_std_df = LoaderTest.plot_high_std_sig0(stats_df, std_threshold=0.7)"""

    stats_df = pd.read_csv("DownloadTestStat/_point_stats_sig0.csv")
    water_prob_df = pd.read_csv("DownloadTestStat/_water_probability_sig0.csv")

    """water_pts, city_road_pts = LoaderTest.plot_water_city_map(
        stats_df      = stats_df,
        std_percentile = 75,
        freq_threshold = 100,
    )"""
    water_prob_df = pd.read_csv("DownloadTestStat/_water_probability_sig0.csv")
    stats_df = pd.read_csv("DownloadTestStat/_point_stats_sig0.csv")

    """LoaderTest.plot_water_prob_masked(
        water_prob_df = water_prob_df,
        stats_df      = stats_df,
        std_percentile = 95,
    )"""
    """LoaderTest.plot_water_prob_masked_filtered(
    water_prob_df  = water_prob_df,
    stats_df       = stats_df,
    std_percentile = 95,
    land_prob_limit = 0.50,   # hide anything with land prob > 80%
    )"""
    stats_df = pd.read_csv("DownloadTestStat/_point_stats_sig0.csv")
    """std_threshold = stats_df['std'].quantile(0.75)
    print(f"Correct threshold for raw sig0: {std_threshold}")
    LoaderTest.debug_coord_match(stats_df)
    LoaderTest.plot_sig0_distributions(stats_df, std_threshold=7.9839)"""
    stats_df = pd.read_csv("DownloadTestStat/_point_stats_sig0.csv")
    # LoaderTest.plot_sig0_distributions(stats_df, std_threshold=.4526)
    """split_value = LoaderTest.plot_sig0_spike_map(
        stats_df,
        #std_threshold=7.9839,   # or leave None to use 
        std_percentile=0.95,
        n_bins=80
    )"""
    # stats_df  = pd.read_csv('DownloadTestStat/_point_stats_sig0.csv')

    result_df = LoaderTest.compute_water_spike_probability(
        stats_df, std_threshold=0.5090, n_bins=80, vmin=0.75
    )

"""

    def plotAnimation2(self,date=True,passe=False,vlim=np.inf):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import xarray as xr


        from matplotlib.animation import FuncAnimation

        #files = sorted([self.folder+'/'+elt+'.nc' for elt in self.listFile])  # already same pass, different dates

        if date & (not passe):
            filteredcsv=self.csvData.iloc[self.csvData['name']==self.listFile].sort_values(by=['date']).groupby(by=['date']).groups
            print(filteredcsv)
            print(self.csvData.shape)
            listName=[]
            for elt in filteredcsv:
                print(elt)
                print(filteredcsv[elt])
                print(self.csvData['name'].loc[filteredcsv[elt]])
                listName.append(self.csvData['name'].loc[filteredcsv[elt]].values)
            print(listName)

            proj = ccrs.PlateCarree()
            # ---- Define projection
            fig = plt.figure(figsize=(7, 7))
            ax = plt.axes(projection=proj)
            
           
            filesNames=[[self.folder+'/'+name+'.nc' for name in elt]for elt in listName]
            

                
            def update(frame):
                scatter = None
                ax.clear()
                # ---- Map background (drawn each frame)
                ax.set_extent([bbox['lon_min']-2, bbox['lon_max']+2,
                bbox['lat_min'], bbox['lat_max']+2], crs=proj)

                ax.add_feature(cfeature.LAND, facecolor="lightgray")
                ax.add_feature(cfeature.COASTLINE)
                ax.add_feature(cfeature.BORDERS, linestyle=":")
                if scatter:
                    scatter.remove()

                print(frame)

                for f in filesNames[frame]:
                    
                    ds = xr.open_dataset(f)
                    lon = ds.longitude.values
                    lat = ds.latitude.values
                    wse = ds.wse.values
                    mask = ~np.isnan(wse)

                    mask = ~np.isnan(wse)

                    scatter = ax.scatter(
                        lon[mask],
                        lat[mask],
                        c=wse[mask],
                        s=3,
                        cmap="viridis",
                        transform=proj,
                        vmin=-20,   # FIX THESE FOR CONSISTENT COLOR SCALE
                        vmax=40
                    )

                ax.set_title(str(ds.time.values) if "time" in ds else f"Frame {frame}")

            ani = FuncAnimation(fig, update, frames=len(listName))
            ani.save("wse_evolutionTEST.gif", writer="pillow", fps=2)
        elif date & passe:
            filteredcsv=self.csvData.iloc[self.csvData['name']==self.listFile].sort_values(by=['pass','date']).groupby(by=['pass','date']).groups
            print(filteredcsv)
            print(self.csvData.shape)
            #self.csvData['zipped']=list(zip(self.csvData['name'], self.csvData['date'],self.csvData['pass']))
            listName=[]
            for elt in filteredcsv:
                print(elt)
                print(filteredcsv[elt])
                print(self.csvData['date'].loc[filteredcsv[elt]])
                #print(self.csvData['name','date','pass'].loc[filteredcsv[elt]])
                #print(self.csvData['zipped'].loc[filteredcsv[elt]])
                rows = filteredcsv[elt]

                tuples = list(self.csvData.loc[rows, ['name','date','pass']]
                            .itertuples(index=False, name=None))

                listName.append(tuples)
            print(listName)

            proj = ccrs.PlateCarree()
            # ---- Define projection
            fig = plt.figure(figsize=(7, 7))
            ax = plt.axes(projection=proj)
            

            #cbar = plt.colorbar(scatter, ax=ax)
            #cbar.set_label("WSE")
            
           
            filesNames=[[(self.folder+'/'+name[0]+'.nc',name[1],name[2]) for name in elt] for elt in listName]
            
            print(filesNames)
            vmin, vmax = np.inf, -np.inf

            for frame_files in filesNames:
                for f in frame_files:
                    ds = xr.open_dataset(f[0])
                    wse = ds.n_water_area_pix.values
                    mask = ~np.isnan(wse) & (wse > 100) &(wse<200)
                    if np.any(mask):
                        vmin = min(vmin, np.nanmin(wse[mask]))
                        vmax = max(vmax, np.nanmax(wse[mask]))


                
            def update(frame):
                scatter = None
                ax.clear()
                # ---- Map background (drawn each frame)
                ax.set_extent([bbox['lon_min']-2, bbox['lon_max']+2,
                bbox['lat_min'], bbox['lat_max']+2], crs=proj)

                ax.add_feature(cfeature.LAND, facecolor="lightgray")
                ax.add_feature(cfeature.COASTLINE)
                ax.add_feature(cfeature.BORDERS, linestyle=":")
                
                if scatter:
                    scatter.remove()

                print(frame)

                for f in filesNames[frame]:
                    
                    ds = xr.open_dataset(f[0])
                    lon = ds.longitude.values
                    lat = ds.latitude.values
                    wse = ds.n_water_area_pix.values
                    mask = ~np.isnan(wse)

                    mask = ~np.isnan(wse) & (wse>100) &(wse<200)

                    scatter = ax.scatter(
                        lon[mask],
                        lat[mask],
                        c=wse[mask],
                        s=3,
                        cmap="viridis",
                        vmin=vmin,  # fixed lower limit
                        vmax=vmax,  # fixed upper limit
                        transform=proj,

                    )
                    

                ax.set_title('date: '+str(filesNames[frame][0][1])+ '; pass: '+ str(filesNames[frame][0][2]) )
            # after creating your fig and ax
            sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])  # required for ScalarMappable
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label("Water Surface Elevation (WSE)")
            ani = FuncAnimation(fig, update, frames=len(listName))
            ani.save("wse_evolutionTEST3.gif", writer="pillow", fps=2)


        else:
            files = sorted([self.folder+'/'+elt+'.nc' for elt in self.listFile])  # already same pass, different dates

            # ---- Define projection
            proj = ccrs.PlateCarree()

            fig = plt.figure(figsize=(7, 7))
            ax = plt.axes(projection=proj)

            # ---- Map background (drawn ONCE)
            ax.set_extent([-2.6, -0.4, 45.2, 46.7], crs=proj)
            ax.add_feature(cfeature.LAND, facecolor="lightgray")
            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(cfeature.BORDERS, linestyle=":")

        

            def update(frame):
                scatter = None

                if scatter:
                    scatter.remove()

                ds = xr.open_dataset(files[frame])

                lon = ds.longitude.values
                lat = ds.latitude.values
                wse = ds.wse.values

                mask = ~np.isnan(wse)

                scatter = ax.scatter(
                    lon[mask],
                    lat[mask],
                    c=wse[mask],
                    s=3,
                    cmap="viridis",
                    transform=proj,
                    vmin=-20,   # FIX THESE FOR CONSISTENT COLOR SCALE
                    vmax=150
                )

                ax.set_title(str(ds.time.values) if "time" in ds else f"Frame {frame}")

            ani = FuncAnimation(fig, update, frames=len(files))
            ani.save("Stat/wse_evolutionStat.gif", writer="pillow", fps=2)
"""
