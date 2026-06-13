from obspy.clients.fdsn import Client
from obspy import UTCDateTime
from pathlib import Path
import joblib
import datetime 
import re
import h5py
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from reverb.utils.spectrograms import SpectrogramCalculator
from obspy import read, read_inventory
import copy
from functools import partial
 
from functions import predict_data,predict_plot_2_figure,high_pass
import json
from obspy import Stream
import time
from matplotlib.widgets import Button, Cursor





def generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,datetimes,st_out_dir,only_slice=False,remove_resp=True):

    for mseed_file in mseed_files:
        mseed_name = mseed_file.name
        print(mseed_name)
        
       
        # Parse the network, station, and channel names, then find the matching response file.
        network_code,station_code,_,cha,jday,_ = mseed_name.split('.') #4U.SJO06..CHZ_2022.284.mseed
        channel_code,year = cha.split('_')
        
        
        resp_name = 'RESP.{}.{}..{}'.format(network_code,station_code,channel_code) ##RESP.4U.SJO01..CH2 instrument response file name

        resp_file_path = resp_data_path / resp_name   # Check whether the response file exists; skip it if missing.
        if remove_resp:
            if resp_file_path.exists():
                if only_slice:  # Only slice 10-minute time-domain data for PhaseNet picks; skip spectrogram generation.
                    st = read(mseed_file)
                    st = high_pass(st,2) # Apply filtering.

                                
                    NUM_JOBS = 5
                    parallel_execution = lambda input_list, function: joblib.Parallel(n_jobs=NUM_JOBS)(joblib.delayed(function)(*args) for args in input_list)

                    compute_and_save_callable = partial(specs.only_slice_data, st[0], spec_data_dir,st_out_dir)
                    _ = parallel_execution(datetimes, compute_and_save_callable) # Run this function in parallel with the input arguments.
                
                else:
                    st = read(mseed_file)
                    st = st.merge()
                    if remove_resp:
                    
                        # Remove the instrument response; this also demeans and tapers the data.
                        resp = read_inventory(resp_file_path)            
                        st = specs.remove_response(st[0], resp) # Remove the response; the result is now a Trace, so st[0] is no longer valid.
                    
                    st = high_pass(st,2) # Apply filtering.
                    
                    # utility function for parallelising function calls
                    NUM_JOBS = 5
                    parallel_execution = lambda input_list, function: joblib.Parallel(n_jobs=NUM_JOBS)(joblib.delayed(function)(*args) for args in input_list)

                    # Use partial to bind fixed arguments, then compute spectrograms and save them under out_dir.
                    # Each saved item is a 15-minute spectrogram. The spectrogram window is 50 s, and the result is downsampled to reduce data size.
                    # spectrogram_array stores only spectrogram values, without time or frequency axes.
                    
                    
                    compute_and_save_callable = partial(specs.compute_and_save, st, spec_data_dir,st_out_dir)
                    _ = parallel_execution(datetimes, compute_and_save_callable) # Run this function in parallel with the input arguments.
        else:
            st = read(mseed_file)
            st = st.merge()
            st = high_pass(st,2) # Apply filtering.
            
            # utility function for parallelising function calls
            NUM_JOBS = 5
            parallel_execution = lambda input_list, function: joblib.Parallel(n_jobs=NUM_JOBS)(joblib.delayed(function)(*args) for args in input_list)

            # Use partial to bind fixed arguments, then compute spectrograms and save them under out_dir.
            # Each saved item is a 15-minute spectrogram. The spectrogram window is 50 s, and the result is downsampled to reduce data size.
            # spectrogram_array stores only spectrogram values, without time or frequency axes.
            
            
            compute_and_save_callable = partial(specs.compute_and_save, st[0], spec_data_dir,st_out_dir)
            _ = parallel_execution(datetimes, compute_and_save_callable) # Run this function in parallel with the input arguments.
        


def build_datetime_list(start, end, duration):
    current = start
    while current + duration * 60 < end:
        new_time = current + duration * 60
        yield current, new_time
        current = new_time


from reverb.training.dataloaders import RawDataDataset

class DataMaskExtractor:

    
    # Initialize with the h5 file directory.
    # build_arrays iterates over h5 files, loads and vertically flips the data, then reads the matching sliced mseed files.
    # Returns data_arrays and st: flipped spectrogram data and sliced mseed traces after response removal and 2 Hz high-pass filtering.
    
    
    def __init__(self, image_folder): # Directory containing h5 data.

        self.image_folder = image_folder
        
    def get_data_and_mask(self, file): 
        image =  RawDataDataset.load_image(self.image_folder / file, pad=(0,0,0,0)).squeeze() # Static method; load raw data directly from the given path and file name.
        #image = np.flipud(image)
        #np.set_printoptions(threshold=np.inf)
        #print(image[32])
        
        
                                                                                              # Only vertical flipping is applied.
        return image
    
    def build_arrays(self,freq_num,time_num,st_data_dir,info_dict):
    
        '''
        --st_data_dir: path to the sliced mseed data
        --info_dict  : PhaseNet pick results converted to JSON
        
        Return values:
        --data_arrays : stacked h5 spectrogram data in numpy format
        --st          : stacked sliced mseed data as Stream/Trace objects
        --picks       : stacked PhaseNet pick results, aligned with the data above
        --file_names  : list of loaded h5 file names
        '''
    
        specs_files = list(self.image_folder.glob('*.h5')) #[PosixPath('specs/RR45_BHZ_2013.01.01-000000-2013.01.01-001500.h5'), raw data
        
        data_arrays = np.empty((len(specs_files), freq_num,time_num)) # Create an empty array; empty() allocates memory without initializing values.
        specs_files.sort()
        
        picks = []
        st = Stream()
        file_names = [] # List of loaded data file names.
        for i, spec_file in enumerate(specs_files): # Iterate over raw data.
            image = self.get_data_and_mask(spec_file.name) # Return vertically flipped data.
            file_names.append(spec_file.name)
            cha_name = spec_file.name.split('_')[1] #SJO04_CHZ_2022.08.29-000000-2022.08.29-001000.h5
            phase_file_name = spec_file.name.replace(cha_name,'*').replace('h5','mseed')# Find the matching PhaseNet result file name from the h5 file name.
            try: # Some files have no PhaseNet picks, so use an empty value.
                phasenet_result = info_dict[phase_file_name] #[['S', 41670, 0.753, '2022-10-11T00:06:56.700']]
            except KeyError:
                phasenet_result = []
            
            # Find the matching raw sliced data.
            st_data_name = spec_file.name.replace('.h5','.mseed')
            st_file = st_data_dir/st_data_name 
            tr = read(st_file) 
            st.append(tr[0]) # At this point the data has only been merged, response-corrected, and 2 Hz high-pass filtered.
            
            # Original code.
            data_arrays[i] = image
            picks.append(phasenet_result)
            
        return data_arrays,st,picks,file_names
        
        


        

def plot_data(data,picks,save_figure_dir,st):

    '''
    Spectrogram data, marked arrival times, output figure path, and sliced mseed data.
    '''


    
    colors = [(1, 1, 1, 0), (0, 0, 0)]  # Transparent white and black; RGBA alpha 0 means fully transparent.

    # Create the colormap
    mask_cmap = LinearSegmentedColormap.from_list("CustomCmap", colors) # This colormap linearly transitions from transparent white to black.
    # Iterate over spectrogram data and plot figures.
    for i in range(len(data)):  
        event_data = data[i] # Spectrogram data (399, 468).
        
        pick = picks[i]      # PhaseNet pick results.
        
        print(pick)
        
       
        print(f'Processing data {i + 1} of {len(data)}')
        print(f'Data shape: {event_data.shape}')

        max_value = np.max(event_data)
        max_index = np.unravel_index(np.argmax(event_data), event_data.shape)  # Get index of max value
        min_value = np.min(event_data)

        print(f"Max Value: {max_value}")
        print('Index of the maximum value is {}'.format(max_index))
        print(f"Min Value: {min_value}")

        fig, axes = plt.subplots(2, 2, figsize=(40, 20))  # Create a 2x2 grid of subplots

        ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]  # Unpack axes

        # Plot the left spectrogram with aspect='auto'
        im1 = ax1.imshow(event_data, cmap='jet', vmin=-300, vmax=-150, aspect='auto')
        ax1.set_title(f"Spectrogram {i} (aspect=auto)")
        ax1.set_xticks(range(0, event_data.shape[1], 20))

        # Convert y-axis to 0-50 Hz based on the number of points (assume 400 points for example)
        num_y_points = event_data.shape[0]
        freq_ticks = np.linspace(0, 50, num_y_points)
        ax1.set_yticks(np.linspace(0, num_y_points - 1, 6))  # Generate 6 tick positions.
        ax1.set_yticklabels([f"{freq:.1f} Hz" for freq in np.linspace(50, 2, 6)])  # Assign labels to the generated ticks.


        # Draw vertical lines.
        
        for pick_info in pick:
            phase_name,phase_point,phase_value,phase_time = pick_info
            phase_x = phase_point/128 # FFT advances every 128 samples, so 128 samples correspond to one spectrogram time step.
            if phase_name == 'P':
                # Add a vertical line to the plot.
                ax1.axvline(x=phase_x, color='red', linestyle='--', linewidth=2)  # Vertical line color, style, and width are adjustable.
                
            elif phase_name == 'S':
                ax1.axvline(x=phase_x, color='blue', linestyle='--', linewidth=2)  # Vertical line color, style, and width are adjustable.
                



        # Plot the right spectrogram with aspect='equal'
        im2 = ax2.imshow(event_data, cmap='jet', vmin=-260, vmax=-150, aspect='equal')
        ax2.set_title(f"Spectrogram {i} (aspect=equal)")
        ax2.set_xticks(range(0, event_data.shape[1], 20))
        
        

        # Plot the Trace data on the third subplot
        trace_ori = st[i]
        trace_data = trace_ori.data
        ax3.plot(trace_data, color='blue')
        ax3.set_title(f"Trace {i}")
        ax3.set_xlabel("Time (samples)")
        ax3.set_ylabel("Amplitude")
        ax3.set_xlim(0, len(trace_data))
        # Plot the normalized Trace data on the fourth subplot
        
        trace_copy = trace_ori.copy()
        trace_plot = high_pass(trace_copy,2)
        ax4.plot(trace_plot.data, color='green')
        ax4.set_title(f"Normalized Trace {i}")
        ax4.set_xlabel("Time (samples)")
        ax4.set_ylabel("Normalized Amplitude")
        
        # Add colorbars for the spectrograms
        #cbar1 = fig.colorbar(im1, ax=ax1, orientation='vertical', fraction=0.046, pad=0.04)
        #cbar1.set_label('Amplitude')
        cbar2 = fig.colorbar(im2, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
        cbar2.set_label('Amplitude')
    
        data_max = np.max(trace_plot.data)
        data_min = np.min(trace_plot.data)
        data_len = len(trace_plot.data) # Used as an offset scale when plotting.
        for pick_info in pick:
            phase_name,phase_point,phase_value,phase_time = pick_info
            phase_x = phase_point # FFT advances every 128 samples, so 128 samples correspond to one spectrogram time step.
            if phase_name == 'P':
                ax4.axvline(x=phase_x, color='r', linestyle='--',linewidth=2)
                ax3.axvline(x=phase_x, color='r', linestyle='--',linewidth=2)
                
                # Annotate phase_value on the left side of the vertical line.
                rounded_value = round(phase_value, 1)  # Round to one decimal place.
                ax4.text(phase_x - 0.03 * (data_len - 1), data_max, f'{rounded_value}', 
                     color='r', fontsize=20, verticalalignment='top')
                ax3.text(phase_x - 0.03 * (data_len - 1), data_max, f'{rounded_value}', 
                     color='r', fontsize=20, verticalalignment='top')
                
                
            elif phase_name == 'S':
                ax4.axvline(x=phase_x, color='b', linestyle='--',linewidth=2)
                ax3.axvline(x=phase_x, color='b', linestyle='--',linewidth=2)
                
                rounded_value = round(phase_value, 1)  # Round to one decimal place.
                ax4.text(phase_x+ 0.02 * (data_len - 1) , data_min , f'{rounded_value}', 
             color='b', fontsize=20, verticalalignment='top', horizontalalignment='center')
                ax3.text(phase_x+ 0.02 * (data_len - 1) , data_min , f'{rounded_value}', 
             color='b', fontsize=20, verticalalignment='top', horizontalalignment='center')
                      
            
        
              
        plt.tight_layout()
        plt.savefig(f'{save_figure_dir}/{i}.png', bbox_inches='tight', dpi=200)
        plt.close('all')
        plt.clf()





# 10 minutes, 1.28 s.

config = dict(
    # trace processing parameters
    trace_prefilter = [1./200, 1./150, 48, 50],
    trace_unit = 'DISP',
    trace_waterlevel = 300.,      # The default is 60; this value is intentionally higher.
    trace_resample = True,
    trace_resampling_rate = 100,  # Resample all data to this rate.
    trace_taper = [0.05, True],

    # spectrogram parameters
    downsample_dims = (400,468), # Downsample high-resolution spectrograms to 468 time bins and 400 frequency bins to reduce data size.
    duration = 10, # Window length: one 10-minute slice.
    window_length = 1, # Spectrogram window length: 1 s.
    overlap = 0,     # Overlap ratio.
       
)



import shutil





juldays = [f'2022.{i:03d}' for i in range(263, 264)] # Julian day parameters for plotting.
print(f'Preparing to process {len(juldays)} day(s), start day is {juldays[0]}, end day is {juldays[-1]}')




'''
# Optional preprocessing: generate spectrogram h5 files from raw mseed data.
# Skipped here because the h5 inputs have already been generated.

flag_combinations = [
    # First run merge_data only
    {'merge_data': True, 'process_chz': False, 'overlap_chz': False},
    
    # Then process CHZ with overlap
    {'merge_data': False, 'process_chz': True, 'overlap_chz': True},
    
    # Then process CHZ without overlap
    {'merge_data': False, 'process_chz': True, 'overlap_chz': False},
    
    # Finally process ALL components
    {'merge_data': False, 'process_chz': False, 'overlap_chz': False}
]
'''


flag_combinations = []


# Get the frequency and time dimensions: 399 and 468.
freq_num,time_num = config['downsample_dims']
freq_num = freq_num-1
print('Resampled frequency and time lengths are {} {}'.format(freq_num,time_num))

network = ['4U']  # Merged data is stored under 1-continue_data/2022.241, which may contain multiple networks.
                  # Use this list when only one network should be processed for spectrogram generation.

all_dir = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/all_data') # Raw OBS data path.

for julday_str in juldays:

    start_run_time = time.time()
    
    year, day_of_year = map(int, julday_str.split('.'))
    
    # Calculate start_date from the year and Julian day.
    start_date = datetime.datetime(year, 1, 1) + datetime.timedelta(days=day_of_year - 1)

    

    # Calculate end_date as 00:00:00 on the day after start_date.
    end_date = start_date + datetime.timedelta(days=1)
    end_date = end_date.replace(hour=0, minute=0, second=0, microsecond=0)

    # Print the date range.
    print('Processing data date:')
    print(f"start_date = {start_date}")
    print(f"end_date = {end_date}")
        
    utc_start = UTCDateTime(start_date)
    utc_end   = UTCDateTime(end_date)
    


    # Step 1: compute spectrogram data. The following block can be commented out.
    
    if len(flag_combinations)>0:

        print('\n*************************')
        print('Step 1: compute spectrogram data')
        print('*************************\n')
        
        for flags in flag_combinations:
            merge_data = flags['merge_data']
            process_chz = flags['process_chz']
            overlap_chz = flags['overlap_chz']


            if merge_data:
                
                # 1. Read all data for one day.
                files = list(all_dir.glob('*{}.mseed'.format(julday_str)))



                # 2. Create output directories for the merged data.
                out_dir = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}'.format(julday_str))
                chz_dir = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}.CHZ'.format(julday_str))
                out_dir.mkdir(parents=True, exist_ok=True)  # Create the output directory automatically.
                chz_dir.mkdir(parents=True, exist_ok=True)
                
                
                
                
                # Iterate over files for the given date, collect three days of data, and merge them.
                for file in files:
                    file_name = file.name
                    print('Reading file {}'.format(file))
                    
                    parts = file.stem.split('.') #YS.N73..BHZ_2025.171
                    if len(parts) < 3:
                        continue  # Skip files with unexpected names.

                    year = parts[-2].split('_')[1]
                    str_julday = parts[-1]
                    julday = int(parts[-1])  # Extract the Julian day.


                
                    # Use datetime for date calculations.
                    current_date = datetime.datetime.strptime(f"{year} {julday}", "%Y %j")
                    prev_date = current_date - datetime.timedelta(days=1)
                    next_date = current_date + datetime.timedelta(days=1)
                    
                    # Format the results.
                    prev_julday = f"{prev_date.timetuple().tm_yday:03d}"
                    next_julday = f"{next_date.timetuple().tm_yday:03d}"
                    prev_year = str(prev_date.year)
                    next_year = str(next_date.year)
                    prev_file = all_dir / file_name.replace(year,prev_year).replace(str_julday,prev_julday)
                    next_file = all_dir / file_name.replace(year,next_year).replace(str_julday,next_julday)

                    
                    
                    if prev_file and next_file:
                        
                        combined_st = Stream()    
                        
                        # Read data from the previous day.
                        prev_stream = read(str(prev_file))
                        combined_st += prev_stream  # Add to the Stream.
                        
                        # Read the current file.
                        current_stream = read(str(file))
                        # Get the start and end times for the current stream.
                        #start_time = current_stream[0].stats.starttime - 2 * 3600  # Subtract 2 hours.
                        #end_time = current_stream[0].stats.endtime + 2 * 3600      # Add 2 hours.
                            
                        start_time = utc_start - 2 * 3600  # Subtract 2 hours.
                        end_time = utc_end + 2 * 3600      # Add 2 hours.
                        
                        combined_st += current_stream  # Add to the Stream.
                        
                        # Read data from the next day.
                        next_stream = read(str(next_file))
                        combined_st += next_stream  # Add to the Stream.
                        
                        print(combined_st)    
                        combined_st.sort()
                        combined_st.merge(method=1, fill_value=0)  # Merge data with resampling.
                        combined_st.trim(starttime=start_time, endtime=end_time)
                        
                        print('Merged data:')
                        print(combined_st)
                        
                        print()
                                
                        output_file = out_dir / file_name
                        combined_st.write(str(output_file), format='MSEED')
                        
                        # Clear the stream.
                        combined_st.clear()

                #
                # Iterate over all mseed files in out_dir that contain "CHZ_".
                for file in out_dir.glob('*..??Z_*.mseed'):
                    # Build the target path while preserving the original file name.
                    dst_path = chz_dir / file.name
                    # Copy the file and preserve metadata.
                    shutil.copy2(file, dst_path)
                    #print(f"Copied {file.name} to {chz_dir}")
                
                all_count = len(list(out_dir.glob('*.mseed')))  # Count only .mseed files.
                print('The merged folder contains {} files'.format(all_count))

                
                file_count = len(list(chz_dir.glob('*.mseed')))  # Count only .mseed files.
                print('The CHZ folder contains {} files'.format(file_count))

                
                continue



            
            

            # 1. Slice-data parameters for normal processing.

            # CHZ data, slices, and spectrogram data.
            print()
            print("***************************************************************************")
            print('Data merging is complete; preparing to compute spectrogram data')
            print("***************************************************************************")
            print()
            if process_chz:

                # Overlap processing.
                if overlap_chz:
                    

                    #event_data_path = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}.CHZ'.format(julday_str))
                    event_data_path = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}'.format(julday_str))
                    
                    resp_data_path  = Path('/mnt/zzp/UCL_data/run_data/3-all_resp')

                    spec_data_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.overlap/0_Specs_data'.format(julday_str)) # Store computed spectrogram data in h5 format.
                    spec_plot_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.overlap/0_Spec_plot'.format(julday_str)) # Store plots of the spectrogram data above.
                    st_out_dir    = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.overlap/0_Slice_st_data'.format(julday_str))

                
                    num_days = 1


                    #start = UTCDateTime("2022-09-11T23:55:00.000")
                    #end = start + num_days * 24 * 60 * 60+601  #2022-10-12T00:00:00.000000Z,
                    
                    
                    year, day_of_year = map(int, julday_str.split('.'))
                    start = UTCDateTime(year=year, julday=day_of_year)-300  # Specify the year and Julian day directly.
                    end = start + num_days * 24 * 60 * 60+601  #2022-10-12T00:00:00.000000Z,

                    
                            
                    
                else:
                    

                    # 3. Read merged Z-channel data and RESP files.
                    event_data_path = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}.CHZ'.format(julday_str))
                    resp_data_path  = Path('/mnt/zzp/UCL_data/run_data/3-all_resp')

                    # 4. Create directories for spectrogram data and sliced time-domain data.
                    spec_data_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.CHZ/0_Specs_data'.format(julday_str)) # Store computed spectrogram data in h5 format.
                    spec_plot_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.CHZ/0_Spec_plot'.format(julday_str)) # Store plots of the spectrogram data above.
                    st_out_dir    = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.CHZ/0_Slice_st_data'.format(julday_str))

                    num_days = 1
                    #start = UTCDateTime("2022-09-12T00:00:00.000")

                    year, day_of_year = map(int, julday_str.split('.'))
                    start = UTCDateTime(year=year, julday=day_of_year)  # Specify the year and Julian day directly.


                    end = start + num_days * 24 * 60 * 60+1  #2022-10-12T00:00:00.000000Z,



            else:

                # Three-component data for PhaseNet picking.
                event_data_path = Path('/mnt/zzp/UCL_data/run_data/1-continue_data/{}'.format(julday_str))
                resp_data_path  = Path('/mnt/zzp/UCL_data/run_data/3-all_resp')

                spec_data_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.ALL/0_Specs_data'.format(julday_str)) # Store computed spectrogram data in h5 format.
                spec_plot_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.ALL/0_Spec_plot'.format(julday_str)) # Store plots of the spectrogram data above.
                st_out_dir = Path('/mnt/zzp/UCL_data/run_data/prepare_data/{}.ALL/0_Slice_st_data'.format(julday_str)) # Store sliced time-domain data.


                num_days = 1
                #start = UTCDateTime("2022-09-12T00:00:00.000")

                year, day_of_year = map(int, julday_str.split('.'))
                start = UTCDateTime(year=year, julday=day_of_year)  # Specify the year and Julian day directly.


                end = start + num_days * 24 * 60 * 60+1  #2022-10-12T00:00:00.000000Z,



            spec_data_dir.mkdir(exist_ok=True, parents=True) # Ensure the output directory exists, creating parents if needed.
            spec_plot_dir.mkdir(exist_ok=True, parents=True)
            st_out_dir.mkdir(exist_ok=True, parents=True)





            specs = SpectrogramCalculator(config) # Initialize configuration parameters.
            # 1. Create a time list used for slicing the data.
            datetimes = list(build_datetime_list(start, end, config['duration']))

            #for date_time in datetimes:
            #    print(date_time)

            print()



            # 3. Start slicing from the raw data path.
            for net in network:
                mseed_files = list(event_data_path.rglob(f'{net}.*.mseed'))
                mseed_files.sort()

                print('{} data files are ready for processing'.format(len(mseed_files)))




                # 4. Generate spectrogram data in h5 format. This block can be commented out after it has run.
                # Comment it out after running.

                if process_chz:
                    generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,datetimes,st_out_dir,only_slice=False)

                else:
                    generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,datetimes,st_out_dir,only_slice=False,remove_resp=True)
    
    
    


    cha_name_list = ['CHZ']
    predict_data(julday_str,cha_name_list) # Generate prediction results and save them in JSON format.
    predict_plot_2_figure(julday_str) # Plot two figures: input spectrogram data and spectrogram data with predicted boxes overlaid.
    
