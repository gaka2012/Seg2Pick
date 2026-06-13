# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: spectrogram.py
#  Purpose: Plotting spectrogram of Seismograms.
#   Author: Christian Sippl, Moritz Beyreuther
#    Email: sippl@geophysik.uni-muenchen.de
#
# Copyright (C) 2008-2012 Christian Sippl
# --------------------------------------------------------------------
"""
Plotting spectrogram of seismograms.

:copyright:
    The ObsPy Development Team (devs@obspy.org)
:license:
    GNU Lesser General Public License, Version 3
    (https://www.gnu.org/copyleft/lesser.html)
"""
import os
import math

import h5py
import numpy as np
from scipy.interpolate import interp2d
from scipy import signal
from pathlib import Path
from matplotlib import mlab

def _nearest_pow_2(x):
    """
    Find power of two nearest to x

    >>> _nearest_pow_2(3)
    2.0
    >>> _nearest_pow_2(15)
    16.0

    :type x: float
    :param x: Number
    :rtype: int
    :return: Nearest power of 2 to x
    """
    a = math.pow(2, math.ceil(np.log2(x)))
    b = math.pow(2, math.floor(np.log2(x)))
    if abs(a - x) < abs(b - x):
        return a
    else:
        return b

'''
spectrogram(
                st,
                st.stats.sampling_rate,
                per_lap=self.config['overlap'],
                wlen=self.config['window_length'],
                save_output=output_name,
                downsample_dims = self.config['downsample_dims']
            )
'''

def spectrogram(st, samp_rate, per_lap=0.9, wlen=None, 
                save_output=None, mult=8.0,  downsample_dims = None):
    """
    Computes and plots spectrogram of the input data.

    :param data: Input data
    :type samp_rate: float
    :param samp_rate: Samplerate in Hz
    :type per_lap: float
    :param per_lap: Percentage of overlap of sliding window, ranging from 0
        to 1. High overlaps take a long time to compute.
    :type wlen: int or float
    :param wlen: Window length for fft in seconds. If this parameter is too
        small, the calculation will take forever. If None, it defaults to a
        window length matching 128 samples.
    :type log: bool
    :param log: Logarithmic frequency axis if True, linear frequency axis
        otherwise.
    :type outfile: str
    :param outfile: String for the filename of output file, if None
        interactive plotting is activated.
    :type fmt: str
    :param fmt: Format of image to save
    :type save_output: bool
    :param save_output: Save raw spectrogram array to a hdf5 file.
    :type axes: :class:`matplotlib.axes.Axes`
    :param axes: Plot into given axes, this deactivates the fmt and
        outfile option.
    :type dbscale: bool
    :param dbscale: If True 10 * log10 of color values is taken, if False the
        sqrt is taken.
    :type mult: float
    :param mult: Pad zeros to length mult * wlen. This will make the
        spectrogram smoother.
    :type cmap: :class:`matplotlib.colors.Colormap`
    :param cmap: Specify a custom colormap instance. If not specified, then the
        default ObsPy sequential colormap is used.
    :type zorder: float
    :param zorder: Specify the zorder of the plot. Only of importance if other
        plots in the same axes are executed.
    :type title: str
    :param title: Set the plot title
    :type show: bool
    :param show: Do not call `plt.show()` at end of routine. That way, further
        modifications can be done to the figure before showing it.
    :type clip: [float, float]
    :param clip: adjust colormap to clip at lower and/or upper end. The given
        percentages of the amplitude range (linear or logarithmic depending
        on option `dbscale`) are clipped.
    """
    # enforce float for samp_rate
    samp_rate = float(samp_rate)

    # 时频窗口的长度，参数会给定的，不用操心
    if not wlen:
        wlen = 128 / samp_rate
    
    data = st.data
    npts = len(data)

    
    
    # nfft needs to be an integer, otherwise a deprecation will be raised
    # XXX add condition for too many windows => calculation takes for ever
    nfft = int(_nearest_pow_2(wlen * samp_rate)) #输入的数据点数的长度得是2次幂
    
    
    #print(samp_rate,wlen,npts,nfft) #100.0 1s 60001 128
    
    print(samp_rate,npts,nfft)
    
    
    
    
    #数据的长度不能小与做一次nfft的点数吧，这个一般不会发生
    if npts < nfft:
        msg = (f'Input signal too short ({npts} samples, window length '
               f'{wlen} seconds, nfft {nfft} samples, sampling rate '
               f'{samp_rate} Hz)')
        raise ValueError(msg)

    mult = 8
    if mult is not None: #8*4096=32768，意思是将每段数据填充到8倍长度，后面的7倍都是0，这样的好处是会使得频谱图的结果更平滑，尤其是对于信号中的低频部分，会增加额外的频率分量，使得这些频率成分可以被更好地分辨
        mult = int(_nearest_pow_2(mult))
        mult = mult * nfft
    
    nlap = int(nfft * float(per_lap)) #重叠长度
    #print('输入的窗口长度是 {}s 每次取其中的{}个点做nfft 填充后的长度是 {} 重叠长度是 {}'.format(wlen,nfft,mult,nlap))    
    
    
    
    st.detrend('linear')
    st.detrend('constant')
    data = st.data
    
    #data = data - data.mean()
    #end = npts / samp_rate
    
    
    # Here we call not plt.specgram as this already produces a plot
    # matplotlib.mlab.specgram should be faster as it computes only the
    # arrays
    # XXX mlab.specgram uses fft, would be better and faster use rfft
    
    #print(data.shape,samp_rate,nfft,nlap)
    
    #specgram, freq, time = mlab.specgram(data, Fs=samp_rate, NFFT=nfft,
    #                                     pad_to=mult, noverlap=nlap)
    
    freq, time, specgram = signal.spectrogram(
            data, samp_rate,
            window='hann', nperseg=nfft, noverlap=nlap, nfft=mult, detrend=None,
            return_onesided=True, scaling='density', axis=-1, mode='psd'
        )
    
    

    
    
    #print(freq) #从0开始，到50HZ
    #print(time) #从0开始，到600s
    #print(specgram) #先行，再列
    
    
    
    # 筛选频率范围，保留大于 2 Hz 的部分，虽然高通滤波过了，但是做fft时还是会保留这部分，当然这部分的值应该是0，可能影响后面画图，所以还是筛掉
    valid_indices = freq > 2       # 找到频率 > 2 Hz 的索引
    specgram = specgram[valid_indices, :]  # 更新功率谱矩阵
    freq = freq[valid_indices]            # 更新频率数组
    
    
    
    #print(specgram.shape,len(freq),len(time))
    
    #print(time)
    
    if len(time) < 2:
        msg = (f'Input signal too short ({npts} samples, window length '
               f'{wlen} seconds, nfft {nfft} samples, {nlap} samples window '
               f'overlap, sampling rate {samp_rate} Hz)')
        raise ValueError(msg)

    freq_length = len(freq) #16385
    
    #print('剔除2HZ数据后, 频率的长度是 {}'.format(freq_length))
    
    # interpolate to desired shape
    interpolater = interp2d(time,freq,specgram, kind="linear") #创建一个插值函数，使用 time 和 freq 作为x轴和y轴。

    time = np.linspace(time[0], time[-1], downsample_dims[1]) #将 time 重新调整为 downsample_dims[1] 个点，覆盖原 time 范围。
    
    #print(time)
    freq_length = downsample_dims[0]

    freq = np.linspace(freq[0], freq[-1], freq_length)[:-1]  #将 freq 重新调整为 downsample_dims[0] 个点，覆盖原频率范围。

    
    
    specgram = interpolater(time, freq) #使用新的 time 和 freq 网格应用插值函数，得到所需尺寸的频谱图 specgram
    
    
    # db scale and remove zero/offset for amplitude
    #specgram = 10 * np.log10(specgram/np.max(specgram))
    specgram = 10 * np.log10(specgram)
    
    
    
    if save_output is not None:
        file = h5py.File(save_output, 'w')
        file.create_dataset("spectrogram_array", data = specgram)
    
    return specgram, time, freq

from scipy import signal

def resample_trace(tr, dt, method, lanczos_a=20):
    """
    resample ObsPy Trace (tr) with dt as delta (1/sampling_rate).
    This code is from LASIF repository (Lion Krischer) with some
    minor modifications.
    :param tr:
    :param dt:
    :param method:
    :param lanczos_a:
    :return:
    """
    while True:
        if method == "decimate":
            decimation_factor = int(dt / tr.stats.delta)
        elif method == "lanczos":
            decimation_factor = float(dt) / tr.stats.delta
        
        
        # decimate in steps for large sample rate reductions.
        if decimation_factor > 5:
            decimation_factor = 5
        if decimation_factor > 1:
            new_nyquist = tr.stats.sampling_rate / 2.0 / decimation_factor
            zerophase_chebychev_lowpass_filter(tr, new_nyquist)
            if method == "decimate":
                tr.decimate(factor=decimation_factor, no_filter=True)
            elif method == "lanczos":
                tr.taper(max_percentage=0.01)
                current_sr = float(tr.stats.sampling_rate)
                tr.interpolate(
                    method="lanczos",
                    sampling_rate=current_sr / decimation_factor,
                    a=lanczos_a,
                )
        else:
            return tr

def zerophase_chebychev_lowpass_filter(trace, freqmax):
    """
    Custom Chebychev type two zerophase lowpass filter useful for
    decimation filtering.
    This filter is stable up to a reduction in frequency with a factor of
    10. If more reduction is desired, simply decimate in steps.
    Partly based on a filter in ObsPy.
    :param trace: The trace to be filtered.
    :param freqmax: The desired lowpass frequency.
    Will be replaced once ObsPy has a proper decimation filter.
    This code is from LASIF repository (Lion Krischer).
    """
    # rp - maximum ripple of passband, rs - attenuation of stopband
    rp, rs, order = 1, 96, 1e99
    # stop band frequency
    ws = freqmax / (trace.stats.sampling_rate * 0.5)
    # pass band frequency
    wp = ws

    while True:
        if order <= 12:
            break
        wp *= 0.99
        order, wn = signal.cheb2ord(wp, ws, rp, rs, analog=0)

    b, a = signal.cheby2(order, rs, wn, btype="low", analog=0, output="ba")

    # Apply twice to get rid of the phase distortion.
    trace.data = signal.filtfilt(b, a, trace.data)



class SpectrogramCalculator:

    def __init__(self, config):
        self.config = config
    
    def remove_response(self, st, resp):
    
        
        st.attach_response(resp)

        import time

        #st_run = time.time()
        st = resample_trace(st, dt=1.0 / self.config['trace_resampling_rate'], method="lanczos") #？1、only down sample
        #st_stop = time.time()
        #print('重采样耗时 {}'.format(st_stop-st_run))

        st = st.remove_response(
            output=self.config['trace_unit'],
            pre_filt=self.config['trace_prefilter'],
            water_level=self.config['trace_waterlevel'],
            zero_mean=True,
            taper=True,
            taper_fraction=self.config['trace_taper'][0],
        )
        
        
        return st
    
    def compute_and_save(self, st, output_dir, st_out, starttime, endtime):
        st = st.slice(starttime, endtime)
        
        
        #print(starttime,endtime)
        #print(st)
        #print()

        #保存h5数据路径和名称
        output_name_1 =  f'{st.stats.station}_{st.stats.channel}_{starttime.strftime("%Y.%m.%d-%H%M%S")}-{endtime.strftime("%Y.%m.%d-%H%M%S")}.h5'
        output_name = output_dir / output_name_1
        
        #保存切片后的mseed原始数据，此时的数据已经去除仪器响应，高通滤波了
        name = output_name_1.replace('h5','mseed')
        #st_out = Path('0-test/0_Slice_st_data')
        #st_out = Path('2022.285.overlap/0_Slice_st_data')
        #st_out = Path('../data/prepare_data/2022.255.ALL/0_Slice_st_data')
        
        #st_out = output_dir.with_name('0_Slice_st_data')
        
        #st_out.mkdir(exist_ok=True, parents=True)
        st_out_name = st_out/name
        st.write(st_out_name, format="MSEED")
        
       
        specgram, time, freq = spectrogram(
                st,
                st.stats.sampling_rate,
                per_lap=self.config['overlap'],
                wlen=self.config['window_length'],
                save_output=output_name,
                downsample_dims = self.config['downsample_dims']
            )
        return specgram, time, freq
        
    def only_slice_data(self, st, output_dir, st_out, starttime, endtime):

        st = st.slice(starttime, endtime)
        st = resample_trace(st, dt=1.0 / self.config['trace_resampling_rate'], method="lanczos") #？1、only down sample
        
        
        print(starttime,endtime)
        print(st)
        print()

        #保存h5数据路径和名称
        output_name_1 =  f'{st.stats.station}_{st.stats.channel}_{starttime.strftime("%Y.%m.%d-%H%M%S")}-{endtime.strftime("%Y.%m.%d-%H%M%S")}.h5'
        output_name = output_dir / output_name_1
        
        #保存切片后的mseed原始数据，此时的数据已经去除仪器响应，高通滤波了
        name = output_name_1.replace('h5','mseed')
        st_out_name = st_out/name
        st.write(st_out_name, format="MSEED")
        
        
    def compute_and_save_no_slice(self, st, output_dir, starttime, endtime):
        #st = st.slice(starttime, endtime)

        output_name =  f'{st.stats.station}_{st.stats.channel}_{starttime.strftime("%Y.%m.%d-%H%M%S")}-{endtime.strftime("%Y.%m.%d-%H%M%S")}.h5'
        output_name = output_dir / output_name
        
        
        
        specgram, time, freq = spectrogram(
                st.data,  #(12001, 100hz, 
                st.stats.sampling_rate,
                per_lap=self.config['overlap'],
                wlen=self.config['window_length'],
                save_output=output_name,
                downsample_dims = self.config['downsample_dims']
            )
        
        return specgram, time, freq
        
        
        
        
        
        
        
        
        
        
        
        
        
        
