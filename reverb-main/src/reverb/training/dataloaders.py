"""Various methods to load in data for the different training schemes.

"""

from torch.utils.data import Dataset
import os
from PIL import Image
from pycocotools.coco import COCO
import torch.nn.functional as F

import torch
import numpy as np
import h5py


from abc import ABC, abstractclassmethod
from .synthetic_resonances import SyntheticResonances


def load_image_mask(coco, img_id):

  '''
  参数：
  --coco   : 加载到内存的COCO格式的json文件
  --img_id : 第n个image的 id , 即最主要的标识 image_id
  
  返回值：
  --anns_img_mask: 和原始图像一致大小的二维矩阵, 背景部分的值是0, 标注部分是(标注的值本身+1)，比如标注类别是0，即地震，那么对应的标注部分值是0+1=1
  
  '''

  img = coco.loadImgs(img_id)[0] #根据传入的iamge_id找到元信息的[0],其实就是元信息本身
  cat_ids = coco.getCatIds() #所有categories的id
  anns_ids = coco.getAnnIds(imgIds=img['id'], catIds=cat_ids, iscrowd=None) #iscrow分为0和1，即单体标注和群体，这里返回所有，catIds也是返回所有
  anns = coco.loadAnns(anns_ids) #加载标注，列表，里面是所有的标注
  
  anns_img_mask = np.zeros((img['height'],img['width']))      #创建一个零矩阵，大小与图像的分辨率相同，用于存储所有标注的掩码
  
  #print(anns)
  #获取标注的4个角，左上角是(0,0) 左上、右上，右下，左下
  #bbox=x,y,w,h
  for ann in anns:
      try:
        x_left,x_right,y_top,y_bottom = ann['segmentation']
      except Exception as e:
        print(e)
        print(img_id)
        print(anns)
        x_left,x_right,y_top,y_bottom = [0,0,0,0]
        
      x1, y1 = x_left,y_top
      x2, y2 = x_right,y_top
      x3, y3 = x_right,y_bottom
      x4, y4 = x_left,y_bottom

      # Create a segmentation polygon
      segmentation = [[x1, y1, x2, y2, x3, y3, x4, y4]]

      # Assign the segmentation to the annotation
      ann['segmentation'] = segmentation
      ann['area'] = 0
      #coco.annToMask(ann)，生成一个掩玛区域，原始大小是上面的img大小，掩玛区域是1，其他区域是0，然后再乘以类别id+1,因为地震是0，所以要+1
      anns_img_mask = np.maximum(anns_img_mask,coco.annToMask(ann)*(ann['category_id'] + 1))

    #最后返回的是一个有多个类别标注的矩阵，大小和原始图像一致
  return anns_img_mask
  
  
  
from pathlib import Path


class SemanticSegmentationDataset(ABC, Dataset):
    """Image (semantic) segmentation dataset."""
    '''
    参数：
    --root_dir : 存储数据的路径, data
    --indices  : 随机赋予的序列号
    --processing_function: 输入数据和标注的处理方法
    --pad      : 填充参数
    
    返回值:
    --self.image_handles : 键值是从0开始增长的序列号,对应的值是随机的第n个image信息(这个image必须有标注，否则跳过)
    '''
    
    

    def __init__(self, root_dir, indices, processing_function, mask_labels_processing_function, pad=(0, 0, 0, 1)):
        """
        """
        self.root_dir = root_dir
        self.coco = COCO(root_dir + '/train/training_label.json') #使用COCO加载字典，这样它可以直接读取为需要的格式
        self.pad = pad

        self.image_handles = {}

        no_anno = 0
        idx = 0
        for img_id in indices:
          img_handle = self.coco.imgs[img_id] #找到images中的第n(img_id)个数据，images是一个字典，键是images，值是一个列表，里面是多个图像信息
          img = self.coco.loadImgs(img_handle['id'])[0] #根据id找到元信息，标注信息，这个结果和上面一样，当然这是因为我们需要的信息简单
          #print(img_id)        
          #print(img_handle)  #{'width': 60, 'height': 399, 'id': 103, 'file_name': '/data/upload/1/7c43c9f6-UP05_Z_2021.10.0900-1500.png'}
          #print(img)
          
          anns_ids = self.coco.getAnnIds(imgIds=img['id']) #得到对应的标注的id,是一个列表，即可能会有多个标注
          if len(anns_ids) > 0:
            self.image_handles[idx] = img_handle
            idx +=1
          else:
            no_anno+=1
        self.processing_function = processing_function
        self.mask_processing_function = mask_labels_processing_function
    @staticmethod
    def _pad(img, pad=(0, 0, 0, 1)):
        return F.pad(img, pad=pad, mode='constant', value=0)

    def __len__(self):
        return len(self.image_handles)

    def __getitem__(self, idx):

        img, mask = self._get_image_and_mask_arrays(idx) #得到h5图像和对应的掩玛，此时仍然是power单位，只是经过了上下翻转、填充、扩展维度

        img = self.processing_function(img)  #对输入数据 进行归一化
        mask = self.mask_processing_function(mask) #将其他类别改为背景值即0

        return img, mask

    @abstractclassmethod
    def _get_image_and_mask_arrays(self, idx):
        pass


class RawDataDataset(SemanticSegmentationDataset):
    
    '''
    根据第n个image信息中的文件名称，即h5路径，加载h5文件，作为输入数据，对数据进行上下翻转、添加维度、pad，3步处理
    
    '''
    
    
    
    def _get_image_and_mask_arrays(self, idx):
        image_handle = self.image_handles[idx] #获取元信息，是一个字典
        img_path = self._get_img_path(idx) #根据元信息中的路径，获取h5文件路径，raw/UP05_Z_2021.10.09-090000-2021.10.09-091500.h5
        
        img = self.load_image(img_path, self.pad) #读取h5文件，进行翻转以及添加维度，以及pad

        mask = torch.Tensor(load_image_mask(self.coco, image_handle['id'])) #最后返回的是一个有多个类别标注的矩阵，大小和原始图像一致
        mask = self._pad(mask, pad=self.pad) #水平翻转并填充,我自己的数据不做水平翻转！！！
        
        return img, mask

    @staticmethod
    def load_image(img_path, pad=(0, 0, 0, 1)):
        array = np.flipud(np.array(h5py.File(img_path, 'r')['spectrogram_array'])).copy() #读取原始时频数据，并进行翻转
        #print (array.shape)
        
        img = torch.Tensor(array).unsqueeze(0) #添加一个维度，变成[1,height,weight]
        return RawDataDataset._pad(img, pad)

    def _get_img_path(self, idx):
        filename = self.image_handles[idx]['file_name']
        
        raw_data_path = filename
                
        return raw_data_path



class UnsupervisedSemanticSegmentationDataset(Dataset):

    def __init__(self, root_dir, indices, processing_function, pad):
        """
        """
        self.root_dir = root_dir
        self.images = np.array(list(Path(root_dir).glob('*.h5')))[indices]

        self.processing_function = processing_function
        self.pad = pad
    
    
    def _get_image(self, idx):
        img_path = self.images[idx]
        img = RawDataDataset.load_image(img_path, self.pad)
        
        return img

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img = self._get_image(idx)

        img = self.processing_function(img)

        return img


class ImageDataDataset(SemanticSegmentationDataset):
    
    def _get_image_and_mask_arrays(self, idx):

        raw_img = np.array(Image.open(self._get_img_path(idx)))
        img = torch.Tensor(raw_img[:, :, :3]).permute(2, 0, 1)
        # img = F.pad(img, pad=(0, 0, 0, 1), mode='constant', value=0)
        mask = torch.Tensor(load_image_mask(self.coco, idx))
        mask = torch.fliplr(mask)
        # mask = F.pad(torch.Tensor(load_image_mask(self.coco, idx)), pad=(0, 0, 0, 1), mode='constant', value=0)

        return img, mask

    def _get_img_path(self, idx):
        filename = self.image_handles[idx]['file_name']
        return os.path.join(self.root_dir, filename)

import itertools

class SemiSupervisedDataloader(torch.utils.data.IterableDataset):

    def __init__(self, supervised_dataset, unsupervised_dataset, batch_size, unsup_batch_size, num_workers = 1, shuffle = True):
        """
        """
        super().__init__()

        self.batch_size = batch_size
        self.unsup_batch_size = unsup_batch_size

        if num_workers > 1:
            num_workers = num_workers // 2
        else:
            num_workers = 0


        self.supervised_dataloader = torch.utils.data.DataLoader(supervised_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        self.unsupervised_dataloader = torch.utils.data.DataLoader(unsupervised_dataset, batch_size=unsup_batch_size, shuffle=shuffle, num_workers=num_workers)
    
    def __iter__(self):
        supervised_iter = iter(self.supervised_dataloader)
        # iterate forever
        unsupervised_iter = iter(itertools.cycle(self.unsupervised_dataloader))
        

        while True:
            try:
                image, mask = next(supervised_iter)
                unlabelled_image = next(unsupervised_iter)
                yield (image, mask), unlabelled_image
            except StopIteration:
                break

    def __len__(self):
        return len(self.supervised_dataloader)

from .semi_supervised_pl import TeacherNoiseInjector

class SyntheticDataDataset(Dataset):

    def __init__(self, background_noise_files,  processing_function, mask_labels_processing_function, raw_image_shape, padding=(0, 0, 0, 1)):

        self.resonances_maker = SyntheticResonances(num_resonances_mean=10, amplitude=2, image_shape=raw_image_shape)
        self.noise_generator = TeacherNoiseInjector(0.05, 0.03, 10, pad=padding)
        self.background_noise_files = background_noise_files
    
        self.processing_function = processing_function
        self.mask_processing_function = mask_labels_processing_function

        self.padding = padding
        
    def __getitem__(self, idx):
        background_image = RawDataDataset.load_image(self.background_noise_files[idx], pad=(0,0,0,0))
        resonance_image, masks = self.resonances_maker.generate(background_image[0])
        resonance_image = torch.Tensor(resonance_image)
        masks = torch.Tensor(masks)
        resonance_image = self.processing_function(resonance_image)
        masks = self.mask_processing_function(masks)

        resonance_image = F.pad(resonance_image, pad=self.padding, mode='constant', value=0).unsqueeze(0)
        noisy_resonant_image = self.noise_generator.add_noise(resonance_image)
        masks = F.pad(masks, pad=self.padding, mode='constant', value=0)

        return noisy_resonant_image, masks

    def __len__(self):
        return len(self.background_noise_files)
