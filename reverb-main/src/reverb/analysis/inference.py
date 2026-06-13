from collections import defaultdict

import torch
import tqdm
from ..training.pl_models import SupervisedSegmentationModule
from ..training.dataloaders import RawDataDataset
from ..training.scaling import ClipZeroOneScaler

import segmentation_models_pytorch as smp



class ML_Model_Inference:

    labels = {0: 'background', 1: 'Resonance'}

    def __init__(self, path_to_checkpoint, device = 'cpu', scaler = None):
    # don't forget to initialize base class...

        self.device = device
        self.padding = (0, 12, 0, 17)

        #默认的数据处理格式，-250到-150，然后进行归一化，与训练数据的处理方式保持一致
        if scaler is None:
            self.scaler = ClipZeroOneScaler(-250, -150) #所有小于 -250 的值都会被裁剪到 -250。所有大于 -150 的值都会被裁剪到 -150。随后会被线性缩放到 [0, 1] 的范围，
        else:
            self.scaler = scaler

        self.model = self.load_my_model(path_to_checkpoint)

    def load_my_model(self, path):  

        num_classes = 2  # Assuming you have 2 classes (binary segmentation)

        model = smp.Unet(
            encoder_name="resnet18",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
            encoder_weights=None,     # use `imagenet` pre-trained weights for encoder initialization
            in_channels=1,                  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
            classes=num_classes,                      # model output channels (number of classes in your dataset)
        )
        
        #加载自己保存的ckpt，也就是训练好的参数到模型中
        segmentation_module = SupervisedSegmentationModule.load_from_checkpoint(
                                    path,
                                    model=model, 
                                    criterion="", 
                                    num_classes=num_classes, 
                                    class_weights="",
                                    device=self.device,
                                    lr=0.0001,
                                    weight_decay=0.0001
                            ).to(self.device)
    
        return segmentation_module
    
    def predict(self, image):
        
        image = self.scaler(image)
        image = image.unsqueeze(0).to(self.device)
        mask = self.model(image)
        mask = mask.squeeze(0).cpu().detach().numpy()
        #mask = mask[:, :-self.padding[3], self.padding[1]:]
        mask = mask[:, :-self.padding[3], :-self.padding[1]] #原作者做了水平翻转，但是我们没有，所以这个地方不一样
        
       
        return mask

    def predict_batch(self, images):
        
  
        images = self.scaler(images)
        images = images.to(self.device)

        
        masks = self.model(images) #预测，此时的shape是(2, 2, 416, 64)，即每张图的每个像素点有2个值，对应有2张图，分别代码每个像素点背景的概率是多少，共振的概率是多少
        
        masks = masks.cpu().detach().numpy()  #(2, 2, 416, 64)，格式与上面一致，只是numpy形式而以
        
        #masks = masks[:, :, :-self.padding[3], self.padding[1]:] #将填充的部分padding，删除，恢复原始的400，60的大小
        #原作者做了水平翻转，但是我们没有，所以这个地方不一样
        masks = masks[:,:, :-self.padding[3], :-self.padding[1]]
        return masks
    
from torch.utils.data import Dataset
import re
import datetime

class SimpleNameImageDataset(Dataset):

    def __init__(self, h5_file_paths, padding):
        """
        """
        self.images = h5_file_paths #所有时频数据的完整路径组成的列表
        self.image_names = list([str(path.name) for path in h5_file_paths]) #文件名称
        
        self.padding = padding

        # self.datetimes = []

        # pattern = r'(\d{4}\.\d{2}\.\d{2}-\d{6})'
        # for filename in h5_file_paths:
        #     match = re.search(pattern, str(filename))
        #     start_datetime = datetime.datetime.strptime(match.group(), "%Y.%m.%d-%H%M%S")
        #     self.datetimes.append(start_datetime)
    
    def _get_image(self, idx):
        img_path = self.images[idx] #比如，调用第一个时频数据
        img = RawDataDataset.load_image(img_path, self.padding) #读取h5格式的文件到内存，然后上下翻转、添加维度、填充
        #print(img.shape) [1, 416, 480]
        
        return img

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):  #当使用 image_dataset[0] 时，会自动调用这个函数

        img = self._get_image(idx)
        return self.image_names[idx], img #返回h5文件的名称、处理后的时频数据


from pathlib import Path
from torch.utils.data import DataLoader
import joblib
import h5py
import numpy as np

def find_continuous_blocks(arr):
    padded_arr = np.pad(arr, pad_width=1, mode='constant')
    changes = np.diff(padded_arr)
    
    start_indices = np.where(changes == 1)[0]
    end_indices = np.where(changes == -1)[0]
    
    blocks = list(zip(start_indices, end_indices))
    
    return blocks

class MaskGenerator:

    def __init__(self, model, image_dataset, n_workers = 8, batch_size = 15):
        self.model = model

        self.n_workers = n_workers
        self.batch_size = batch_size
        self.dataloader = DataLoader(image_dataset, batch_size=batch_size, shuffle=False, num_workers=n_workers, collate_fn=self.custom_collate_datetimes)
        self.padding = image_dataset.padding
        self.num_files = len(image_dataset)

    @staticmethod
    def custom_collate_datetimes(batch):
        
        datetimes, images = zip(*batch) #datetimes是一个元组，里面是一个批次的文件名称、images同理，是一堆时频数据，后面vstack后形成(N,H, W)
        
        #print(images[0].shape) 一个image是(1, 416, 480),经过下面的堆叠后格式为：(5,416,480)
        return datetimes, torch.vstack(images) 

    @staticmethod
    def save_full_array(filename, array, array_name = 'mask'):
        #save using hdf5
        with h5py.File(filename, 'w') as f:
            f.create_dataset(array_name, data=array)
        

    def create_and_save_masks_to_folder(self, output_folder = None, bounding_box_output_dir = None):

        #创建预测结果的输出路径
        if output_folder is not None:
            output_folder = Path(output_folder)
            output_folder.mkdir(parents=True, exist_ok=True)

        if bounding_box_output_dir is not None:
            bounding_box_output_dir = Path(bounding_box_output_dir)
            bounding_box_output_dir.mkdir(parents=True, exist_ok=True)

        progress_bar = tqdm.tqdm("Predicted and saving resonances: ",total=self.num_files)
        for files, images in self.dataloader:  #file是h5的文件名称，images是对应的经过处理的图像，每次是batch_size=200的数据，这里只有2个数据，所以是一次性带入2个张图
            #print (images.shape) #[5,416,480],[2, 416, 64]
            
            
            #images = images.unsqueeze(1)[:, :, :416, :] #[2, 1, 416, 64],在位置1处添加了维度1，此时2张图，1维，高(维持416)，宽
            images = images.unsqueeze(1) #添加一个维度，[5,1,416,480],这样就变成正常的输入数据的格式了

            
            masks = self.model.predict_batch(images) #(5, 2, 399, 468)，输出的预测结果，把填充去掉了
 
        
            images = images.squeeze(1) #输入的图像进行处理，恢复到torch.Size([5, 416, 480])
            
            predictions = np.argmax(masks, axis=1) #(5, 399, 468) 会在类别维度（第二个维度）上取最大值对应的索引，这表示在每个像素点上找出哪个类别的得分最高，从而确定该像素点的分类结果。
            
            #这个过程的目的是将原始图像中的地震区域提取出来，背景部分的像素值设置为 0，地震部分的值是1
            #每个像素点的值会与对应位置的值逐元素相乘，最终得到的是(5, 399, 468)，即2张图像，以及每个图像
            resonant_energy_mask = predictions * images[:, :-self.padding[3], self.padding[1]:].detach().cpu().numpy()
            
            #输出结果，保存到h5文件中，保持与输入的数据名称和数量一致，即一个15分钟的时频图，一个文件
            if output_folder is not None:
                output_filenames = [output_folder / filename for filename in files]
                joblib.Parallel(n_jobs=self.n_workers)(joblib.delayed(self.save_full_array)(filename, image) for filename, image in zip(output_filenames, predictions))
            
            if bounding_box_output_dir is not None:
                output_filenames = [bounding_box_output_dir / (str(Path(filename).stem) + '.npy') for filename in files]
                joblib.Parallel(n_jobs=self.n_workers)(joblib.delayed(self.gen_and_save_bounding_box)(filename, mask) for filename, mask in zip(output_filenames, predictions))

            progress_bar.update(len(files))
        progress_bar.close()

    @staticmethod
    def gen_and_save_bounding_box(filename, mask):
        bounding_boxes = MaskGenerator.bounding_box_generator(mask)
        np.save(filename, bounding_boxes)

    @staticmethod
    def bounding_box_generator(mask):
        start_end_pairs = []
        for row in range(mask.shape[0]):
            blocks = find_continuous_blocks(mask[row])
            for block in blocks:
                start_end_pairs.append((row, block[0], block[1]))
        if len(start_end_pairs) == 0:
            return np.array([])
        return np.vstack(start_end_pairs)
    
class WhaleFinder(MaskGenerator):

    def __init__(self, model, image_dataset, n_workers=10, batch_size=15):
        super().__init__(model, image_dataset, n_workers, batch_size)
    
    def find_and_save_whale_calls(self, output_folder, frequency_mask = None, threshold = 0):

        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        
        for files, images in self.dataloader:
            images = images.unsqueeze(1)[:, :, :416, :]
            masks = self.model.predict_batch(images)
            images = images.squeeze(1)
            predictions = np.argmax(masks, axis=1)
            predictions = predictions.astype('int64')
            if frequency_mask is not None:
                predictions *= frequency_mask[np.newaxis, :, np.newaxis]
            num_whale_predictions_per_image = np.sum(predictions, axis=(1, 2))
            whale_masks = predictions[num_whale_predictions_per_image > threshold]

            whale_files = np.array(files)[num_whale_predictions_per_image > threshold]
            output_filenames = [output_folder / filename for filename in whale_files]
            if len(output_filenames) > 0:
                joblib.Parallel(n_jobs=self.n_workers)(joblib.delayed(self.save_full_array)(filename, image) for filename, image in zip(output_filenames, whale_masks))

    def filter_significant_calls(self, output_folder, frequency_mask = None):

        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        
        for files, images in self.dataloader:
            images = images.unsqueeze(1)[:, :, :416, :]
            masks = self.model.predict_batch(images)
            images = images.squeeze(1)
            predictions = np.argmax(masks, axis=1)
            predictions = predictions.astype('int64')
            if frequency_mask is not None:
                predictions *= frequency_mask[np.newaxis, :, np.newaxis]
            num_whale_predictions_per_image = np.sum(predictions, axis=(1, 2))
            whale_masks = predictions[num_whale_predictions_per_image > 0]

            whale_files = np.array(files)[num_whale_predictions_per_image > 0]
            output_filenames = [output_folder / filename for filename in whale_files]
            if len(output_filenames) > 0:
                joblib.Parallel(n_jobs=self.n_workers)(joblib.delayed(self.save_full_array)(filename, image) for filename, image in zip(output_filenames, whale_masks))


class TemplateMatcher(MaskGenerator):

    def __init__(self, model, image_dataset, n_workers=10, batch_size=15):
        super().__init__(model, image_dataset, n_workers, batch_size)

    def compute_template_matches(self, template_matcher, model_hook_dict):
        results = []
        for files, images in self.dataloader:
            images = images.unsqueeze(1)
            _ = self.model.predict_batch(images)
            features = model_hook_dict['features']
            features = features.cpu().detach()
            scores = template_matcher.match_template(features)
            results.append((files, scores.detach().cpu()))
        
        return results
