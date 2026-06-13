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
from functions import filter_trace,high_pass
import json
from obspy import Stream


from matplotlib.widgets import Button, Cursor

#  Processing point selection events
def on_pick(event):
   
    if event.artist == line1:  # Ensure the selected point is on the line, then get the x-axis index
        xdata = event.artist.get_xdata()
        ind = event.ind[0]
        new_p_start = int(xdata[ind])
        selected_points.append(new_p_start)  # Add to the list of selected points

        update_plots(new_p_start)
        

        # Remove previous text labels
        for txt in ax1.texts:
            txt.remove()

        # Show the selected x value
        ax1.text(new_p_start, column_sums[new_p_start], f'x={new_p_start}', color='red', fontsize=22)

        # Update rectangle position and width
        if fixed_start is not None:
            rect.set_width(new_p_start - fixed_start + 1)
        else:
            _, y = rect.get_xy()  # Get the current x value.
            rect.set_xy((new_p_start - 0.5, y))

        fig.canvas.draw()

# Handling button click events
def on_button_click(event):
    global selected_points, rect, fixed_start,fixed_list
    
    # First click on the plot, then click the button.
    if len(selected_points) > 0 and fixed_start is None:
        fix_num = selected_points[-1]
        print(f'Fixed P start position: {fix_num}\n')
        ax1.text(fix_num, column_sums[fix_num], f' x={fix_num}', color='green', fontsize=22)
        _, y = rect.get_xy()  # Get the current x value.
        rect.set_xy((fix_num - 0.5, y))
        fixed_start = fix_num
        selected_points = []
        fig.canvas.draw()
    # Click the button directly when the start point does not need adjustment.
    elif len(selected_points) == 0 and fixed_start is None:
        x, _ = rect.get_xy()  # Get the current x value.
        fix_num = int(x+0.5)
        print(f'Fixed P start position: {fix_num}\n')
        ax1.text(fix_num, column_sums[fix_num], f' x={fix_num}', color='green', fontsize=22)
        _, y = rect.get_xy()  # Get the current x value.
        rect.set_xy((fix_num - 0.5, y))
        fixed_start = fix_num
        selected_points=[]
        fig.canvas.draw()
   
    # Second button click.
    elif len(selected_points) > 0 and fixed_start is not None:
        end = selected_points[-1]

        print(f'Fixed P-wave start position: {fixed_start}, end: {end}')
        ax1.text(end, column_sums[end], f' x={end}', color='green', fontsize=22)
        p_start, p_end = fixed_start, end
        print('Updating the second subplot')
        update_plots(p_end)
        rect.set_width(p_end - p_start + 1)
        fixed_list.append(fixed_start)
        fixed_list.append(end)
        fig.canvas.draw()

        fig.canvas.mpl_connect('button_press_event', on_mouse_click)
        
    elif len(selected_points) == 0 and fixed_start is not None:
        
        current_width = rect.get_width()
        
        end = fixed_start+current_width-1

        print(f'Fixed width, start: {fixed_start}, end: {end}')
        ax1.text(end, column_sums[end], f' x={end}', color='green', fontsize=22)
        p_start, p_end = fixed_start, end
        print('Updating the second subplot')
        update_plots(p_end)
        rect.set_width(p_end - p_start + 1)
        
        fixed_list.append(fixed_start)
        fixed_list.append(end)
        
        
        fig.canvas.draw()

        fig.canvas.mpl_connect('button_press_event', on_mouse_click)        


# Handling mouse clicks in the second subplot to set the label height.
def on_mouse_click(event):
    
    if event.inaxes == ax2:
        mouse_x = int(event.xdata)
        if 0 <= mouse_x < len(daily_data) and fixed_y is None:
            print ('update y_start : {}'.format(mouse_x))
            x, _ = rect.get_xy()  # Get the current x value.
            rect.set_xy((x, mouse_x-0.5))  # Set the new y value.
        
            new_height = y_end-mouse_x+1
            rect.set_height(new_height)
            fig.canvas.draw()

            # Show the mouse x and y values
            for txt in ax2.texts:
                txt.remove()
            ax2.text(mouse_x, event.ydata, f'x={mouse_x}, y={event.ydata:.2f}', color='blue', fontsize=14)
            fig.canvas.draw()
        
        if 0 <= mouse_x < len(daily_data) and fixed_y is not None:
            print ('update y_end : {}'.format(mouse_x))
            x, y = rect.get_xy()  # Get the current xy value.
            y = y+0.5
        
            new_height = mouse_x-y+1
            rect.set_height(new_height)
            fig.canvas.draw()

            # Show the mouse x and y values
            for txt in ax2.texts:
                txt.remove()
            ax2.text(mouse_x, event.ydata, f'x={mouse_x}, y={event.ydata:.2f}', color='blue', fontsize=14)
            fig.canvas.draw()
        
            
# Handling button click to fix y value
def on_fix_y_button_click(event):
    global fixed_y,fixed_list,fixed_start,old_list
    
    
    if fixed_y is None and rect.get_y() is not None: # First confirm click: fix the y start value.
        fixed_y = int(rect.get_y()+0.5)
        print(f'Fixed y start: {fixed_y}')
        
        #ax2.text(fixed_y, 0, f'y_start={fixed_y}', color='blue', fontsize=14)
        ax2.axvline(x=fixed_y, color='red', linestyle='--', linewidth=1)
        
        fig.canvas.draw()
    
    elif fixed_y is not None and rect.get_y() is not None: # At this point y_start has already been fixed.
        high = rect.get_height()
        fixed_y_end = int(fixed_y+high-1)
        print(f'Fixed y end : {fixed_y} {fixed_y_end}')
        ax2.axvline(x=fixed_y_end, color='red', linestyle='--', linewidth=1)
        
        fixed_list.append(fixed_y)
        fixed_list.append(fixed_y_end)
        
        old_list.append(fixed_list)
        # Draw labels that have already been fixed.
        if len(old_list)>0:
            for info in old_list:
                x1,y1,y1_start,y1_end = info
                rect1 = plt.Rectangle((x1 - 0.5, y1_start-0.5), y1-x1+1, y1_end-y1_start+1, edgecolor='red', facecolor='none', lw=1)
                ax3.add_patch(rect1)
            
        fig.canvas.draw()    
        
        
        print('The four label positions have been fixed and written to fixed_points.txt: {}'.format(fixed_list))
        print('You can now start a new labeling round or close the window to move to the next figure.\n')
        with open('fixed_points.txt', 'a+') as f:
            f.write(','.join(map(str, fixed_list)) + '\n')
        fixed_list = []
        fixed_start = None
        fixed_y = None
        
        

# Update second plot based on new start point
def update_plots(new_p_start):


    global fixed_start, default_width

    p_start = new_p_start
    p_end = p_start + default_width

    if fixed_start is not None:
        p_start = fixed_start
        p_end = new_p_start + 1

    print('Updated P_start {} {}'.format(p_start, p_end - 1))

    # Update row corner points whenever the earthquake start and end are updated.
    row_data = daily_data[:, p_start:p_end]
    row_sums = np.sum(row_data, axis=1)
    # Find the minimum value of row_sums and multiply it by 0.8.
    min_value = np.min(row_sums) * 0.8
    
    # Use find_peaks to locate prominent corner points above min_value with at least 50 samples between adjacent peaks.
    peaks_global, _ = find_peaks(row_sums, height=min_value, threshold=None, distance=50)

    print("Corner point indices after updating the P start point:", peaks_global)
    print()

    ax2.clear()
    ax2.plot(range(len(daily_data)), row_sums, marker='o')
    ax2.set_xticks(range(0, len(daily_data), 20))
    ax2.set_title("Sum of Each Row")
    ax2.set_xlabel("Row Index")
    ax2.set_ylabel("Sum")
    # Iterate over these corner points in subplot 2 and draw vertical lines.
    for peak in peaks_global[:1]:
        ax2.axvline(x=peak, color='blue', linestyle='--', linewidth=1, alpha=0.7)
    
    # Update the y value.
    x, _ = rect.get_xy()  # Get the current x value.
    y_start_value,y_end_value = peaks_global[0],398
    
    rect.set_xy((x, y_start_value-0.5))  # Set the new y start value based on the corner point.
    rect.set_height(y_end_value-y_start_value+1)
    
    
    fig.canvas.draw()

def generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,st_out_dir,datetimes):

    for mseed_file in mseed_files:
        mseed_name = mseed_file.name
        print(mseed_name)
        
       
        # Parse the station and channel names, then find the matching instrument response file.
        network_code,station_code,_,cha,jday,_ = mseed_name.split('.') #4U.SJO06..CHZ_2022.284.mseed
        channel_code,year = cha.split('_')
        
        
        resp_name = 'RESP.{}.{}..{}'.format(network_code,station_code,channel_code) ##RESP.4U.SJO01..CH2 instrument response file name

        resp_file_path = resp_data_path / resp_name   # Check whether the response file exists; skip it if missing.
        if resp_file_path.exists():
            st = read(mseed_file)
            st = st.merge()
            
            resp = read_inventory(resp_file_path)
            
            # Remove the instrument response; this step also demeans and tapers the data.
            st = specs.remove_response(st[0], resp) # Remove the response; the result is now a Trace, so st[0] is no longer valid.
            #st = filter_trace(st,2,40) # Apply filtering.
            st = high_pass(st,2) # Apply filtering.
            
             
            # utility function for parallelising function calls
            NUM_JOBS = 1
            parallel_execution = lambda input_list, function: joblib.Parallel(n_jobs=NUM_JOBS)(joblib.delayed(function)(*args) for args in input_list)

            # Use partial to bind fixed arguments, then compute spectrograms and save them under the output directory.
            # Each saved item is a 15-minute spectrogram; the result is downsampled to reduce data size.
            # spectrogram_array stores only spectrogram values, without time or frequency axes.
            compute_and_save_callable = partial(specs.compute_and_save, st, spec_data_dir, st_out_dir)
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
    # build_arrays iterates over h5 files, loads and vertically flips the data, then reads matching sliced mseed files.
    # Returns flipped spectrogram data and sliced mseed traces after response removal and 2 Hz high-pass filtering.
    
    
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
            phase_file_name = spec_file.name.replace('CHZ','*').replace('h5','mseed')# Find the matching PhaseNet result file name from the h5 file name.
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





# Test extreme values.
config = dict(
    # trace processing parameters
    trace_prefilter = [1./200, 1./150, 48, 50],
    trace_unit = 'DISP',
    trace_waterlevel = 300.,      # The default is 60; this value is intentionally higher.
    trace_resample = True,
    trace_resampling_rate = 100,  # Resample all data to this rate.
    trace_taper = [0.05, True],

    # spectrogram parameters
    downsample_dims = (400,468), # Downsample high-resolution spectrograms to reduce data size.
    duration = 10, # Window length: one 10-minute slice.
    window_length = 1, # Spectrogram window length: 1 s.
    overlap = 0,     # Overlap ratio.
       
)


# Get the frequency and time dimensions: 399 and 468.
freq_num,time_num = config['downsample_dims']
freq_num = freq_num-1
print('Resampled frequency and time lengths are {} {}'.format(freq_num,time_num))



# 0. Define parameters and create paths.
spec_data_dir = Path('./data/0-SJ01/0_Specs_data') # Store computed spectrogram data in h5 format.
spec_plot_dir = Path('./data/0-SJ01/0_Spec_plot') # Store plots of the spectrogram data above.
st_out_dir    = Path('./data/0-SJ01/0_Slice_st_data') # Store sliced mseed data.
spec_data_dir.mkdir(exist_ok=True, parents=True) # Ensure the output directory exists, creating parents if needed.
spec_plot_dir.mkdir(exist_ok=True, parents=True)
st_out_dir.mkdir(exist_ok=True, parents=True)

num_days = 1
start = UTCDateTime("2022-10-11T00:00:00.000")
end = start + num_days * 24 * 60 * 60+1  #2022-10-12T00:00:00.000000Z,

#end = start + num_days * 1 * 60 * 60+1  #2022-10-12T00:00:00.000000Z

specs = SpectrogramCalculator(config) # Initialize configuration parameters.



# 1. Create a time list used for slicing the data.
datetimes = list(build_datetime_list(start, end, config['duration']))

#for date_time in datetimes:
#    print(date_time)

print()

# 3. Start slicing from the raw data path.
event_data_path = Path('./data/label_data')
resp_data_path  = Path('./data/label_data') # Instrument response file path.
mseed_files = list(event_data_path.rglob('*CHZ*.mseed'))
mseed_files.sort()

print(mseed_files)


# 4. Generate spectrogram data in h5 format. This block can be commented out after it has run.
# Comment it out after running.

#generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,st_out_dir,datetimes)
#exit()




st_data_dir = Path('./data/0-SJ01/0_Slice_st_data') # Path to sliced raw mseed data.
json_file = Path('./data/0-SJ01/picks.json') # Path to the PhaseNet pick-result JSON file.

#with open(json_file,'r') as ob:  # Read PhaseNet pick results.
#    info_dict = json.load(ob)

info_dict = {}

data_mask_extractor = DataMaskExtractor(spec_data_dir) # Path to h5 files.
# Spectrogram data; the first dimension is the number of files, for example [2,399,60], plus the matching mseed data.
data,st,picks,file_names = data_mask_extractor.build_arrays(freq_num,time_num,st_data_dir,info_dict) 


# 6. Plot the three data types together.
plot_data(data,picks,spec_plot_dir,st)
# Comment it out after running.

# 7. Start labeling images. First manually filter images so the remaining ones all contain earthquakes.


day_nums = [int(file.stem) for file in spec_plot_dir.glob('*.png')]
day_nums.sort()
# Print results.
print('There are {} images with earthquakes; their image suffixes are:'.format(len(day_nums)))
print(day_nums)
print('Start labeling')



#day_nums = [5] # Data index.

from scipy.signal import find_peaks
#for i in range(len(data)):
# Read spectrogram data and file names.
for day_num in day_nums[:5]:

    print(day_num)
    
    
    file_name = file_names[day_num]
    # Store label position information.
    with open('fixed_points.txt', 'a+') as f:
        f.write(f'file_name: {file_name} : {day_num}\n')
    
    print('Processing figure {}'.format(day_num))
    fixed_list = [] # Final label coordinates: start/end positions and upper/lower height points.
    old_list = [] # Labels that have already been drawn and displayed on the figure.
    selected_points = []
    fixed_start = None
    fixed_y = None

    # Read spectrogram data.
    daily_data = data[day_num]
    
    # Compute the sum of each column, i.e., one sum for each time point.
    colum_min, colum_max = 0, time_num
    colum_data = daily_data[:, colum_min:colum_max]
    column_sums = np.sum(colum_data, axis=0) # One value per time column.
    
    
    # Find the maximum value and at least two consecutive values within 5% of it.
    max_value = np.max(column_sums) 
    max_index = np.argmax(column_sums)
    
    max_range = max_value*1.05 # Because dB values are negative; for example, max -100 gives range -105.
    
    # Search within 5 points around max_index for consecutive values greater than max_range.
    consecutive_indices = []
    temp_indices = []
    start_index = max(0, max_index - 5)
    end_index = min(len(column_sums), max_index + 5)

    for j in range(start_index, end_index):
        if column_sums[j] > max_range:
            temp_indices.append(j)
        else:
            if len(temp_indices) >= 2:
                consecutive_indices.append(temp_indices)
            temp_indices = []
    if len(temp_indices) >= 2:
        consecutive_indices.append(temp_indices)

    if len(consecutive_indices)==0: # No two consecutive points are greater than the threshold range.
        print("Time coordinates above the threshold:", consecutive_indices)
        print('This figure appears to have no earthquake, skipping it')
        continue
    print("Time coordinates above the threshold:", consecutive_indices)
    
    # Automatically compute the earthquake start and end coordinates.
    p_range = consecutive_indices[0] # Nested list, so [0] gives the actual index list.
    p_start,p_end = p_range[0],p_range[-1]+1
    #p_start,p_end = p_range[0],p_range[-1]+3 # Use 3 instead of 1 for nicer plotting.
    
    default_width = p_end-p_start # Default width equals the number of selected time points.

    
    print('Threshold range is P_start {} {}'.format(p_start, p_end-1))

    # After locating the earthquake start and end, compute row statistics and estimate the height.
    row_data = daily_data[:, p_start:p_end]
    row_sums = np.sum(row_data, axis=1)
    
    
    # Find the minimum row_sums value and multiply it by 0.8; corner points must be above this threshold.
    min_value = np.min(row_sums) * 0.8
    
    # Use find_peaks to find prominent corner points above min_value and separated by at least 50 samples.
    peaks, _ = find_peaks(row_sums, height=min_value, threshold=None, distance=50)

    print("Corner point indices:", peaks)
    #print("Values at corner points:", row_sums[peaks])
    

    fig = plt.figure(figsize=(28, 10))

    # Plot the first subplot: x is time and y is the column sum for each time point.
    fig_one_inter = 20 
    
    ax1 = plt.subplot2grid((2, 2), (0, 0))
    line1, = ax1.plot(range(colum_min, colum_max), column_sums, linestyle='-', linewidth=0.5, marker='D', markersize=10, markerfacecolor='blue', picker=True)
    ax1.set_xticks(range(colum_min, colum_max, fig_one_inter))
    
    ax1.axvline(x=p_start, color='blue', linestyle='--', linewidth=1,alpha=0.3)
    ax1.axvline(x=p_end-1, color='blue', linestyle='--', linewidth=1,alpha=0.3)
    
    ax1.set_title("Sum of Each Column", fontsize=16)  # Set title font size.
    ax1.set_xlabel("Column Index", fontsize=14)      # Set x-axis label font size.
    ax1.set_ylabel("Sum value", fontsize=14)               # Set y-axis label font size.
    ax1.tick_params(axis='both', which='major', labelsize=12) # Set tick-label font size.

    ax2 = plt.subplot2grid((2, 2), (1, 0))
    line2, = ax2.plot(range(len(daily_data)), row_sums, marker='o')
    ax2.set_xticks(range(0, len(daily_data), 20))
    #ax2.set_title("Sum of Each Row")
    #ax2.set_xlabel("Row Index")
    #ax2.set_ylabel("Sum")
    ax2.set_title("Sum of Each Row", fontsize=16)
    ax2.set_xlabel("Row Index", fontsize=14)
    ax2.set_ylabel("Sum value", fontsize=14)

    # Set tick-label font size.
    ax2.tick_params(axis='both', which='major', labelsize=12)
    
    
    
    
    # Mark the corner-point location in subplot 2.
    for peak in peaks[:1]:
        ax2.axvline(x=peak, color='blue', linestyle='--', linewidth=1, alpha=0.7)

    ax3 = plt.subplot2grid((2, 2), (0, 1), rowspan=5)
    cax = ax3.imshow(daily_data, cmap='jet', vmin=-250, vmax=-150, aspect='auto')
    #fig.colorbar(cax, ax=ax3)
    # Create colorbar.
    cbar = fig.colorbar(cax, ax=ax3)

    # Set the colorbar label to "Power" and adjust the font size.
    cbar.set_label('Power (dB)', fontsize=14)  # Set the label to Power with units.

    # Set colorbar tick-label font size.
    cbar.ax.tick_params(labelsize=12)
    
    #ax3.set_title(f"Day {day_num}: Original Data")
    ax3.set_title(f"Spectrogram",fontsize=16)
    ax3.set_xticks(np.arange(0, time_num, 20) - 0.5)
    ax3.set_xticklabels(range(0, time_num,20))
    ax3.tick_params(axis='both', which='major', labelsize=12)


    # Start drawing the automatically estimated label.
    x = 0
    y_start,y_end = peaks[0],freq_num-1 # Rectangle height: from the detected point to the bottom frequency bin.
    
    x = p_start
    rect = plt.Rectangle((x - 0.5, y_start-0.5), p_end - p_start, y_end-y_start+1, edgecolor='red', facecolor='none', lw=1.5)
    ax3.add_patch(rect)

    fig.canvas.mpl_connect('pick_event', on_pick)

    # Button for confirming the P-wave start and end.
    ax_button = plt.axes([0.05, 0.9, 0.03, 0.04]) #[left, bottom, width, height]
    button = Button(ax_button, 'Fix X')
    button.on_clicked(on_button_click)

    # Button for confirming the height.
    ax_fix_y_button = plt.axes([0.06, 0.4, 0.04, 0.04])
    fix_y_button = Button(ax_fix_y_button, 'Fix Y')
    fix_y_button.on_clicked(on_fix_y_button_click)


    cursor_ax1 = Cursor(ax1, useblit=True, color='green', linewidth=1, snap=True)
    cursor_ax2 = Cursor(ax2, useblit=True, color='green', linewidth=1, snap=True)

    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    #plt.savefig(f'day_{day_num}_annotated.png')  # Save the figure.
    plt.savefig(f'day_{day_num}_annotated.svg', format='svg', dpi=600)  # Save as SVG at 600 DPI.
    plt.show()
    
        # Write fixed_list content to a txt file.
    
    plt.close('all')
    plt.clf()
    print()
    
    

















