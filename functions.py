from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage


def filter_trace(trace, freq_min, freq_max):
	trace.detrend("demean")
	trace.taper(0.05, type="hann")
	trace.filter('bandpass', freqmin = freq_min, freqmax = freq_max, corners=4, zerophase=True)
	trace.taper(0.05, type="hann")
	return trace


def high_pass(trace, freq_min):
	trace.detrend("demean")
	trace.taper(0.05, type="hann")
	trace.filter('highpass', freq=freq_min, corners=4, zerophase=True)
	
	#trace.filter('bandpass', freqmin = freq_min, freqmax = freq_max, corners=4, zerophase=True)
	trace.taper(0.05, type="hann")
	return trace

def predict_data(day, cha_name_list):
    """Run Seg2Pick prediction for one julian day and one or more channels."""
    from reverb.analysis.inference import ML_Model_Inference, MaskGenerator, SimpleNameImageDataset

    path_to_model = './best_model/checkpoints/my_model/run_0/best_model.ckpt'
    h5_file_path = Path('./data/test')

    for name in cha_name_list:
        date_name = f"{day}.{name}"
        h5_file_dir = h5_file_path / date_name / '0_Specs_data'
        save_predict = Path('./data/my_model_result/{}'.format(date_name))
        save_predict.mkdir(exist_ok=True, parents=True)

        print('输入h5数据路径: {}'.format(h5_file_dir))
        print('保存mask路径 : {}'.format(save_predict))

        model = ML_Model_Inference(path_to_model, device='cpu')

        h5_files = sorted(h5_file_dir.glob('*.h5'))
        image_dataset = SimpleNameImageDataset(h5_files, padding=(0, 12, 0, 17))
        mask_generator = MaskGenerator(model, image_dataset, batch_size=5)
        mask_generator.create_and_save_masks_to_folder(output_folder=save_predict)


def load_resonant_energy_array(file):
    """Load the predicted mask array saved by MaskGenerator."""
    with h5py.File(file, 'r') as f:
        return np.array(f['mask'])


class DataMaskExtractor_ori:
    """Read original spectrogram h5 files and their predicted mask h5 files."""

    def __init__(self, image_folder, resonant_energy_folder):
        self.image_folder = Path(image_folder)
        self.resonant_energy_folder = Path(resonant_energy_folder)

    def get_data_and_mask(self, file):
        from reverb.training.dataloaders import RawDataDataset

        image = RawDataDataset.load_image(self.image_folder / file, pad=(0, 0, 0, 0)).squeeze()
        resonant_energy_array = load_resonant_energy_array(self.resonant_energy_folder / file)
        background_pixels = resonant_energy_array == 0
        return image, ~background_pixels, resonant_energy_array

    def build_arrays(self):
        specs_files = sorted(self.image_folder.glob('*.h5'))
        data_arrays = np.empty((len(specs_files), 399, 468))
        mask_arrays = np.empty((len(specs_files), 399, 468))
        energy_arrays = np.empty((len(specs_files), 399, 468))
        file_names = []

        for i, spec_file in enumerate(specs_files):
            image, mask, energy_array = self.get_data_and_mask(spec_file.name)
            data_arrays[i] = image
            mask_arrays[i] = mask
            energy_arrays[i] = energy_array
            file_names.append(spec_file.name)

        return data_arrays, mask_arrays, energy_arrays, file_names


def _calculate_box_sizes(mask_np, max_start_x=438):
    """Return connected mask box start positions and pixel counts."""
    labeled_array, num_features = ndimage.label(mask_np)
    raw_box_sizes = ndimage.sum(mask_np, labeled_array, range(1, num_features + 1))

    box_sizes = []
    box_start_x = []
    for label in range(1, num_features + 1):
        positions = np.argwhere(labeled_array == label)
        if positions.size == 0:
            continue

        start_x = np.min(positions[:, 1])
        if start_x >= max_start_x:
            continue

        box_start_x.append(start_x)
        box_sizes.append(raw_box_sizes[label - 1])

    return box_start_x, box_sizes


def predict_plot_2_figure(date_name):
    """Plot input spectrograms with predicted masks and mark large box sizes."""
    cha_names = ['CHZ']

    for cha_name in cha_names:
        h5_file_dir = Path('./data/test/{}.{}/0_Specs_data'.format(date_name, cha_name))
        save_predict = Path('./data/my_model_result/{}.{}'.format(date_name, cha_name))
        save_figure = Path('./data/result_figure/{}.{}'.format(date_name, cha_name))
        save_figure.mkdir(exist_ok=True, parents=True)

        data_mask_extractor = DataMaskExtractor_ori(h5_file_dir, save_predict)
        data, masks, energies, file_names = data_mask_extractor.build_arrays()

        plot_count = min(30, len(data))
        for i in range(plot_count):
            img_np = data[i]
            mask_np = energies[i]
            box_start_x, box_sizes = _calculate_box_sizes(mask_np)

            print('输入数据和标注的shape是 {} {}'.format(img_np.shape, mask_np.shape))

            vmin, vmax = -250, -150
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

            im = ax1.imshow(img_np, cmap='jet', vmin=vmin, vmax=vmax, aspect='auto')
            plt.colorbar(im, ax=ax1, label='Amplitude')
            ax1.contourf(
                mask_np,
                levels=[-0.5, 0.5, 1.5],
                hatches=[None, '////////'],
                alpha=0.2,
                colors=["none", "black"],
            )
            ax1.set_title("Mask Overlay")
            ax1.set_xlabel("Time Steps")
            ax1.set_ylabel("Frequency Bins")

            im2 = ax2.imshow(img_np, cmap='jet', vmin=vmin, vmax=vmax, aspect='auto')
            plt.colorbar(im2, ax=ax2, label='Amplitude')
            ax2.set_title("Spectrogram")
            ax2.set_xlabel("Time Steps")
            ax2.set_ylabel("Frequency Bins")

            text_y_step = max(1, img_np.shape[0] // max(1, len(box_sizes) + 1))
            for j, (start_x, box_size) in enumerate(zip(box_start_x, box_sizes)):
                if box_size <= 1000:
                    continue
                text_y = min(img_np.shape[0] - 1, 10 + j * text_y_step)
                ax2.axvline(x=start_x, color='red', linestyle='--', linewidth=1)
                ax2.text(start_x + 3, text_y, str(int(box_size)), color='red', fontsize=10, verticalalignment='center')

            save_file = save_figure / f'{i}.png'
            plt.savefig(save_file)
            plt.close(fig)
