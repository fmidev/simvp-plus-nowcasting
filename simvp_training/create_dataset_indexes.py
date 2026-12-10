import rasterio
import numpy as np
import datetime 
import csv
import h5py


def create_dataset_index(file_path, output_file, startdates, enddates, update_minutes = 60, geotiff = True):
    rows = []
    sum_of_values = 0
    total_count = 0
    squared_sum_of_values = 0
    minimum = 9999000
    maximum = -9999000
    for dateset, startdate in enumerate(startdates):
        enddate = enddates[dateset]
        curdate = startdate
        while curdate < enddate:
            file_path2 = file_path.format(
                year=curdate.year,
                month=curdate.month,
                day=curdate.day,
                hour=curdate.hour,
                minute=curdate.minute
            )
            try:
                if geotiff:
                    with rasterio.open(file_path2) as src:
                        # Read the data as a NumPy array
                        image_array = src.read()
                        rows.append((curdate,True))
                        # For mean and std
                        image_array = image_array[np.isfinite(image_array)]
                        sum_of_values += image_array.sum()
                        squared_sum_of_values += (image_array*image_array).sum()
                        total_count += image_array.size
                        minimum = min(minimum, image_array.min())
                        maximum = max(maximum, image_array.max())
                else:
                    with h5py.File(file_path2, "r") as file:
                        image_array = np.array(file["dataset1"]["data1"]["data"])
                        rows.append((curdate,True))
                        # For mean and std
                        image_array = image_array[np.isfinite(image_array)]
                        image_array[image_array > 9000000] = -9999000
                        image_array = image_array[image_array >= -9000000]
                        image_array[image_array < -7000000] = 0
                        sum_of_values += image_array.sum()
                        squared_sum_of_values += (image_array*image_array).sum()
                        total_count += image_array.size
                
            except:
                rows.append((curdate,False))
            curdate += datetime.timedelta(minutes=update_minutes)
    
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(("datetime", "does_open"))
        writer.writerows(rows)
    mean_composite = sum_of_values / total_count
    std_composite = np.sqrt((squared_sum_of_values / total_count) - (mean_composite ** 2))

    print("mean and std",mean_composite,std_composite)
    print("max and min", maximum, minimum)


if __name__ == '__main__':
    
    for cla in ["era5_v_component_of_wind","era5_u_component_of_wind","era5_cin"]:
        print(cla)
        dataset_fp = "/data/INLINE/model_input/ERA5/GeoTIFF/Europe/{year:02d}/{month:02d}/{day:02d}/"+cla+"_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}.tif"
        output_file = "training_"+cla+".csv" 
        startdates = [datetime.datetime(2020,5,1,0,0),datetime.datetime(2021,5,1,0,0),datetime.datetime(2022,5,1,0,0)]
        enddates = [datetime.datetime(2020,10,1,0,0),datetime.datetime(2021,10,1,0,0),datetime.datetime(2022,10,1,0,0)]
        update_minutes = 60
        create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes)
        #10.304777033492822 35.686171969146955 era5 CAPE
        output_file = "validation_"+cla+".csv" 
        startdates = [datetime.datetime(2023,5,1,0,0)]
        enddates = [datetime.datetime(2023,10,1,0,0)]
        update_minutes = 60
        create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes)

        output_file = "test_"+cla+".csv" 
        startdates = [datetime.datetime(2024,5,1,0,0)]
        enddates = [datetime.datetime(2024,10,1,0,0)]
        update_minutes = 60
        create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes)
    
    dataset_fp = "/arch/radar/raw/{year:02d}/{month:02d}/{day:02d}/eu_compo/Odyssey/T_PAAH21_C_EUOC_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}00.hdf"
    update_minutes= 15
    # As geotiff = False means hdf5
    geotiff = False
    output_file = "training_radar.csv"
    startdates = [datetime.datetime(2020,5,1,0,0),datetime.datetime(2021,5,1,0,0),datetime.datetime(2022,5,1,0,0)]
    enddates = [datetime.datetime(2020,10,1,0,0),datetime.datetime(2021,10,1,0,0),datetime.datetime(2022,10,1,0,0)]
    create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes, geotiff=geotiff)

    output_file = "validation_radar.csv"
    startdates = [datetime.datetime(2023,5,1,0,0)]
    enddates = [datetime.datetime(2023,10,1,0,0)]
    create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes, geotiff=geotiff)
    dataset_fp = "/arch/radar/raw/{year:02d}/{month:02d}/{day:02d}/eu_compo/NIMBUS/T_PAAH22_C_EUOC_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}00.hdf"
    output_file = "test_radar.csv"
    startdates = [datetime.datetime(2024,5,1,0,0)]
    enddates = [datetime.datetime(2024,10,1,0,0)]
    create_dataset_index(dataset_fp,output_file,startdates,enddates, update_minutes=update_minutes, geotiff=geotiff)
    
