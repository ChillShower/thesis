"""
Object Oriented dowloading of data, need testing to be aprouved, ideally add a menu (highly optional)

Entry: Coordonate, time period, key

Out: Downloaded folder, error handling csv file of all downloaded data + loc+ date

nc data type


SUB OBJ, handle download error in the csv file (easy retry and correction)
"""

"""
NECCESARY IMPORT
import earthaccess 
import csv
"""
# MAKE A CLASS CALLABLE AND FUNCTION FROM CLASS FOR EASY LIFE 
#Download function from base

"""
for p in range(len(results)):
    if (results[p]['meta']['native-id'].split("_")[4] == '100m' and 
        results[p]['meta']['native-id'].split("_")[-1] == '01'):
        print((results[p]['meta']['native-id']))
        ret = earthaccess.download(results[p], path_output)
    else:
        pass

"""
# make 100m parameter, 01 is for the version (check), can make a default parameter
# Handle error more gracefously
#Make a progress bar and a current download state (ish)
#Make it possible to pass a list of bbox (optional)

#Load function from base

"""
auth = earthaccess.login()

bbox = (5.375,60.8,8,62)
results = earthaccess.search_data(
    short_name = 'SWOT_L2_HR_Raster_2.0',
    bounding_box = bbox,
    temporal=("2023-03", "2025-05"))"""
#Display result of search and ask for validation before download, show a summary only and estimation of size

#files = sorted(glob.glob(path_output+"*_01.nc")) understand that shit

# Files to csv global, with result of download


#SEE THE HANDBOOK KODAAK OR AVISO

import earthaccess 
import csv
import datetime
from pathlib import Path


def filter_by_bbox(results, bbox):
    # bbox = (lon_min, lat_min, lon_max, lat_max)
    filtered = []
    for res in results:
        #print(res['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']["BoundingRectangles"])
        rect = res['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']["BoundingRectangles"][0]

        # Check if it intersects your bbox
        if not (rect['EastBoundingCoordinate'] < bbox[0] or
                rect['WestBoundingCoordinate'] > bbox[2] or
                rect['NorthBoundingCoordinate'] < bbox[1] or
                rect['SouthBoundingCoordinate'] > bbox[3]) and (rect['EastBoundingCoordinate'] != -180 and
                rect['WestBoundingCoordinate'] != -180 and
                rect['NorthBoundingCoordinate'] != 90 and
                rect['SouthBoundingCoordinate'] != -90):
            filtered.append(res)
    #print(filtered)
    return filtered

class Downloader:
    def __init__(self,date=("2026-01-10", "2026-02-27"),downloadPath="./DownloadStat42",param=["250m","01"],bbox=(-2.264114, 42.018408, 0.552750, 46.207330),passes=['042'],tiles=['038F'],security=True):
        self.bbox=bbox
        self.date=date
        self.param=param
        self.resultSearch=[]
        self.downloadPath=downloadPath
        self.reqChar=[]
        self.passes=passes
        self.tiles=tiles
        self.security=security
        
        auth = earthaccess.login(persist=True)

    
    def checkDownload(self,detail=False):
        if self.bbox==[]:
            raise Exception("No Border specified")
        
        if self.date==[]:
            raise Exception("No Date specified")
        elif self.security==False:
            results = earthaccess.search_data(
            short_name = 'SWOT_L2_HR_Raster_2.0',
            bounding_box = self.bbox,
            temporal=self.date,
            debug=True)
            #print(results)
            if detail:
                print([result for result in results if (result['meta']['native-id'].split("_")[4] == self.param[0] and 
             (result['meta']['native-id'].split("_")[11] in self.passes))])
            filteredRes=[result for result in results if (result['meta']['native-id'].split("_")[4] == self.param[0] and 
            result['meta']['native-id'].split("_")[-1] == self.param[1] and ( (result['meta']['native-id'].split("_")[11] in self.passes)) and (result['meta']['native-id'].split("_")[12] in self.tiles))]
            #filteredRes=filter_by_bbox(filteredRes,self.bbox)
            nb_file=len(filteredRes)
            print("Number of file found " + str(len(filteredRes)))
            #print(results[0])
            size=sum(filteredRes[p]["size"] for p in range(len(filteredRes)))
            #print("Estimated size in Mb: "+ str(size))
            self.resultSearch=filteredRes
            self.reqChar=[size,nb_file]
            print(filteredRes)
        
            self.makecsvResquest()
            
        
        else:
            results = earthaccess.search_data(
            short_name = 'SWOT_L2_HR_Raster_D',
            bounding_box = self.bbox,
            temporal=self.date,
            debug=True)
            if detail:
                print([result for result in results if (result['meta']['native-id'].split("_")[4] == self.param[0] and 
             (result['meta']['native-id'].split("_")[11] in self.passes))])
            filteredRes=[result for result in results if (result['meta']['native-id'].split("_")[4] == self.param[0] and 
            result['meta']['native-id'].split("_")[-1] == self.param[1] and ( (result['meta']['native-id'].split("_")[11] in self.passes)) and (result['meta']['native-id'].split("_")[12] in self.tiles))]
            filteredRes=filter_by_bbox(filteredRes,self.bbox)
            nb_file=len(filteredRes)
            print("Number of file found " + str(len(filteredRes)))
            #print(results[0])
            size=sum(filteredRes[p]["size"] for p in range(len(filteredRes)))
            #print("Estimated size in Mb: "+ str(size))
            self.resultSearch=filteredRes
            self.reqChar=[size,nb_file]
            print(filteredRes)
            self.makecsvResquest()
        
        
            
        return 0
    
    def makecsvResquest(self):
        if self.resultSearch==[]:
            raise Exception("Search not done or did not return anything")
        
        csv_file = Path(self.downloadPath+'Request.csv')
        if not csv_file.is_file():
            with csv_file.open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['id', 'bbox',"date","nb_file","size(Mb)","resolution","version"])
        else:
            with csv_file.open('r', newline='') as file:
                row_count = sum(1 for row in file)  # fileObject is your csv.reader
            with csv_file.open('a', newline='') as file:

                writer = csv.writer(file)
                writer.writerow([row_count,self.bbox,self.date,self.reqChar[0],self.reqChar[1],self.param[0],self.param[1]])
        

        return 0





    def Download(self):
        if self.resultSearch == []:
            raise Exception("No Search done")

        csv_file = Path(self.downloadPath) / "DownloadList.csv"

        # ---- Step 1: Read existing CSV to skip already downloaded files
        existing_names = set()
        if csv_file.exists():
            with open(csv_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_names.add(row["name"])  # Must match 'name' column in extract_download_info

        # ---- Step 2: Download loop
        rows_to_write = []

        for i, result in enumerate(self.resultSearch):
            row = extract_download_info(result, i)
            name = row["name"]

            # Skip if already downloaded
            if name in existing_names:
                print(f"Skipping {name} (already in CSV)")
                row["download_status"] = "skipped"
                rows_to_write.append(row)
                continue

            print(f"Downloading: {name}")

            # ---- Attempt download
            try:
                downloaded_files = earthaccess.download(result, self.downloadPath)
                if downloaded_files and len(downloaded_files) > 0:
                    row["download_status"] = "success"
                else:
                    row["download_status"] = "failed"
            except Exception as e:
                row["download_status"] = "failed"
                row["error"] = str(e)  # Optional but useful

            rows_to_write.append(row)

        # ---- Step 3: Write/append CSV
        file_exists = csv_file.exists()
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows_to_write[0].keys())
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows_to_write)

        print(f"Download CSV updated at {csv_file}")
        return 0


    def DownloadNumber(self,number=3):
        if self.resultSearch == []:
            raise Exception("No Search done")

        csv_file = Path(self.downloadPath) / "DownloadList.csv"

        # ---- Step 1: Read existing CSV to skip already downloaded files
        existing_names = set()
        if csv_file.exists():
            with open(csv_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_names.add(row["name"])  # Must match 'name' column in extract_download_info

        # ---- Step 2: Download loop
        rows_to_write = []

        k=0

        for i, result in enumerate(self.resultSearch):
            row = extract_download_info(result, i)
            name = row["name"]

            # Skip if already downloaded
            if name in existing_names:
                print(f"Skipping {name} (already in CSV)")
                row["download_status"] = "skipped"
                rows_to_write.append(row)
                continue
            
            print(f"Downloading: {name}")

            # ---- Attempt download
            try:
                downloaded_files = earthaccess.download(result, self.downloadPath)
                if downloaded_files and len(downloaded_files) > 0:
                    row["download_status"] = "success"
                    k+=1
                else:
                    row["download_status"] = "failed"
            except Exception as e:
                row["download_status"] = "failed"
                row["error"] = str(e)  # Optional but useful
          
            rows_to_write.append(row)
            if k>number:
                break
        # ---- Step 3: Write/append CSV
        file_exists = csv_file.exists()
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows_to_write[0].keys())
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows_to_write)

        print(f"Download CSV updated at {csv_file}")
         
        return 0


            

def extract_download_info(result, idx):
    umm = result["umm"]
    meta = result["meta"]

    # Download link
    link = next(
        u["URL"] for u in umm["RelatedUrls"]
        if u["Type"] == "GET DATA"
    )

    # File name
    name = meta["native-id"]
    resolution = name.split("_")[4]

    # Size (choose main .nc file)
    size_MB = umm["DataGranule"]["ArchiveAndDistributionInformation"][1]["Size"]

    # Version
    version = umm["CollectionReference"]["Version"]

    # Orbit info
    cycle = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Track"]["Cycle"]
    pass_id = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Track"]["Passes"][0]["Pass"]

    # Date
    date = umm["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]
    tiles=umm["SpatialExtent"]["HorizontalSpatialDomain"]["Track"]["Passes"][0]["Tiles"]
    bbox=umm['SpatialExtent']['HorizontalSpatialDomain']['Geometry']["BoundingRectangles"]
    return {
        "id": idx,
        "link": link,
        "name": name,
        "size_MB": size_MB,
        "resolution": resolution,
        "version": version,
        "pass": pass_id,
        "cycle": cycle,
        "date": date,
        "tiles":tiles,
        "Bbox":bbox
    }


def print_tree_level(dct, level=0):
    if isinstance(dct, dict):
        for key, value in dct.items():
            print("    " * level + "|-" + str(key))
            print_tree_level(value, level + 1)
    elif isinstance(dct, list):
        for i, item in enumerate(dct):
            print("    " * level + f"|-[{i}]")
            print_tree_level(item, level + 1)
    else:
        # Base case: leaf node
        print("    " * level + "|-" + str(dct))



bboxsahara=( 21.959285,-11.524902, 26.423934,-6.954102)
dateSahara=("2020-01-10", "2026-04-5")
Test=Downloader(date=dateSahara,param=['100m','01'],security=True)
Test.checkDownload()


Test.Download()
