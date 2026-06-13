"""Pytorch Lightning modules for training segmentation models.

Currently includes the base and supervised modules. 
"""
import torch
torch.backends.mkldnn.enabled = False



import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl

import torch.optim as optim

from . import metrics
from torcheval.metrics.functional import multiclass_precision, multiclass_recall

#将一维mask转换成二维，这样就可以和pred的结果进行像素级别的对比，计算交叉商损失函数
def mask_to_one_hot(mask, num_classes):
    # Create an empty tensor for one-hot encoding
    #创建一个大小为 [batch_size, num_classes, height, width] 的张量
    one_hot = torch.zeros(mask.size(0), num_classes, mask.size(1), mask.size(2)).to(mask.device)

    # Get the class labels from the mask
    class_labels = torch.unique(mask)

    # Set the corresponding pixels in the one-hot tensor to 1
    for label in class_labels:

        one_hot[:, int(label), :, :] = (mask == label).float()


    return one_hot

class SegmentationModule(pl.LightningModule):
    def __init__(self, criterion, num_classes, class_weights, lr, weight_decay, one_hot=False, class_list= []):
        super().__init__()
        
        self.criterion = criterion
        self.num_classes = num_classes
        self.class_labels = torch.arange(num_classes)
        self.class_weights = class_weights
        self.lr = lr
        self.weight_decay = weight_decay
        self.one_hot = one_hot
        self.class_list = class_list

    def forward(self, x):
        return self.model(x)
    
    #计算损失函数，以及准确率召回率等，都是针对一个批次，即10张图的总的损失和准确率等
    def evaluate_losses(self, masks, y_pred):
        if not self.one_hot:
            masks_one_hot = mask_to_one_hot(masks, self.num_classes) 
            #print(masks_one_hot.shape) #[10, 2, 416, 64]
        else:
            masks_one_hot = masks
        loss, loss_dict =  self._compute_losses(y_pred, masks_one_hot) #计算损失函数，以及准确率召回率等
        return loss,loss_dict

    def _compute_losses(self, y_pred, masks_one_hot):

        loss_dict = {}
        loss = self.criterion(y_pred, masks_one_hot.float()) #这个地方已经计算完了损失值，像素级别的，即每个像素都有一个损失值
        #print(loss.shape) #[10, 416, 64]
        per_class_losses = self.compute_per_class_losses(masks_one_hot, loss) #返回值是一个列表，是mask的标签类别，比如0,1值是这个类别对应的总损失值
        #因为class_list=[],下面2行实际上是没有执行的
        for class_idx, class_name in enumerate(self.class_list):
            loss_dict[f'{class_name}_loss'] = per_class_losses[class_idx].item()

        per_class_losses *= self.class_weights #损失乘以权重
        batch_loss = per_class_losses.mean()

        loss_dict['loss'] = batch_loss #对应的损失

        # Calculate accuracy，得到预测值和答案值，取最大值的目的是将其降到二维空间，即只有0和1，[batch_size, height, width
        preds = torch.argmax(y_pred, dim=1)
        truths = torch.argmax(masks_one_hot, dim=1)
        #print(preds.shape) #[10, 416, 64]
        
        #下面这个列表实际没起作用，因为class_list等于空
        per_class_acc = [] #列表的长度是2，代表2个类别的准确率分别是多少，首先统计每个类别的像素总数是多少，作为分母，然后统计正确预测的像素数，作为分子；
        # per class accuracies / recall / precision
        for class_idx in range(masks_one_hot.shape[1]):  # Loop over classes
            # Calculate accuracy for each class
            class_mask = (truths == class_idx)
            correct_predictions = torch.sum((preds == truths)[class_mask]) #统计正确预测的像素点数
            total_predictions = torch.sum(class_mask) #统计真实标签中属于当前类别的像素点总数
            class_accuracy = correct_predictions.float() / (total_predictions + 1e-8)  # Add epsilon to avoid division by zero
            per_class_acc.append(class_accuracy.item())

        for class_idx, class_name in enumerate(self.class_list):
            loss_dict[f'{class_name}_acc'] = per_class_acc[class_idx]

        #实际的准确性只是想等的像素数量
        acc = (preds == truths).float().mean()
        loss_dict['acc'] = acc

        # Calculate precision and recall
        # y_pred_flatten = y_pred.permute(0, 2, 3, 1).flatten(start_dim=0, end_dim=2)
        # truths_flatten = truths.flatten()
        # precision = multiclass_precision(y_pred_flatten, truths_flatten, num_classes=self.num_classes, average=None)
        # recall = multiclass_recall(y_pred_flatten, truths_flatten, num_classes=self.num_classes, average=None)

        # for class_idx, class_name in enumerate(self.class_list):
        #     loss_dict[f'{class_name}_precision'] = precision[class_idx].item()
        #     loss_dict[f'{class_name}_recall'] = recall[class_idx].item()
        precision, recall = metrics.compute_precision_recall(truths, preds)
        loss_dict['precision'] = precision
        loss_dict['recall'] =  recall

        # Calculate mean intersection over union (MIoU)
        miou = metrics.compute_miou(truths, preds)
        loss_dict['miou'] = miou

        #最后的损失似乎不应该乘以batch_size，因为这里的平均只是针对噪声和地震加权后的平均，实际上算的已经是一个batch的总损失了？？？
        #print()
        return batch_loss * masks_one_hot.shape[0], loss_dict

    #返回值是一个列表，mask的标签类别，比如0,1对应的总损失值，对于二分类任务，实际上就是噪声和地震类别对应的总损失值,这是一个批次，即10张图的总和
    def compute_per_class_losses(self, masks_one_hot, loss):
        per_class_losses = torch.zeros(self.num_classes).to(self.class_weights.device)
        #print(per_class_losses.shape) #2
        
        # Iterate over each class and select the per-class loss
        for class_idx in range(masks_one_hot.shape[1]):
            class_loss = loss[masks_one_hot[:, class_idx, :, :] == 1]
            if class_loss.numel() > 0:
                class_loss = class_loss.sum()
            else:
                class_loss = torch.zeros(1).to(self.class_weights.device)
            per_class_losses[class_idx] = class_loss
        return per_class_losses

    def _log_losses(self, loss_dict, prefix=''):
        for key, value in loss_dict.items():
            self._log_loss(f'{prefix}{key}', value)
    
    def _log_loss(self, name, value):
        self.log(name, value, on_epoch=True)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        return optimizer

class SupervisedSegmentationModule(SegmentationModule):

    def __init__(self, model, criterion, num_classes, class_weights, lr, weight_decay=0, one_hot=False, class_list=[]):
        super().__init__(criterion, num_classes, class_weights, lr, weight_decay, one_hot, class_list)
        self.model = model

    def training_step(self, batch, batch_idx):
        images, masks = batch
        y_pred = self.model(images) #前向计算
        loss, loss_dict = self.evaluate_losses(masks, y_pred) #计算损失函数，以及准确率召回率等，都是针对一个批次，即10张图的总的损失和准确率等

        self._log_losses(loss_dict) #记录日志
        return loss

    def validation_step(self, batch, batch_idx):
        
        images, masks = batch
        y_pred = self.model(images)
        loss, loss_dict = self.evaluate_losses(masks, y_pred)

        self._log_losses(loss_dict, 'val_')

        return loss
    
    def test_step(self, batch, batch_idx):
        images, masks = batch
        y_pred = self.model(images)
        loss, loss_dict = self.evaluate_losses(masks, y_pred)
        self._log_losses(loss_dict, 'test_')  # 前缀 test_
        return loss