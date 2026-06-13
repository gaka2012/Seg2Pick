import os

from reverb.training.scaling import ClipZeroOneScaler, MeanNoiseScaler
from torchinfo import summary
def resonance_classification_mask_transform(mask):
    mask[mask != 1] = 0
    mask[mask == 1] = 1
    return mask

#1. 加载训练数据和标注数据信息result.json

import json
import numpy as np

root_dir = "data"
#result_file = '{}/my_result.json'.format(root_dir)
result_file = '{}/train/training_label.json'.format(root_dir)

with open(result_file, 'r') as f:
    result = json.load(f)

print('1.读取COCO字典, json中的键是 {}'.format(result.keys()))
num_datapoints = len(result['images'])

print('其中images的数量是 {}\n'.format(num_datapoints))



from reverb.training.dataloaders import load_image_mask, RawDataDataset, ImageDataDataset, SyntheticDataDataset
padding = (0, 12, 0, 17)


#1.1 生成一个从 0 到 num_datapoints-1 的索引数组，并随机打乱顺序
indices = np.arange(num_datapoints)


for xx in range(1,6):
    print(xx)
    np.random.seed(xx)
    np.random.shuffle(indices)
    #1.2 80%的训练数据, 10%的验证数据, 10%的测试数据
    train_end = int(0.80 * num_datapoints)
    valid_end = int(0.91 * num_datapoints)


    
    train_indices = indices[:train_end]
    valid_indices = indices[train_end:valid_end]
    test_indices  = indices[valid_end:]


    print(valid_indices)
    print('原计划的训练数据集的数量是 {} 验证数据集的数量是 {} 测试数据集的数量是 {} 但是因为有些数据没有地震,实际数据不是这么多'.format(len(train_indices),len(valid_indices),len(test_indices)))


    #1.3 定义数据和掩玛处理方法
    img_scaler, mask_scaler = ClipZeroOneScaler(-250, -150), resonance_classification_mask_transform


    #1.4 加载数据和掩玛，最后得到是一个上下翻转、填充后的3维数据以及一个有多个类别标注的掩玛，大小和原始图像一致(二维)
    #得到数据和掩玛后，再进行最后的处理，包括数据的归一化和掩玛抛弃其他类别，只保留Resonance的值为1，其他的都是背景0
    train_dataset = RawDataDataset(root_dir, indices=train_indices, processing_function=img_scaler, mask_labels_processing_function=mask_scaler, pad=padding)
    valid_dataset = RawDataDataset(root_dir, indices=valid_indices, processing_function=img_scaler, mask_labels_processing_function=mask_scaler, pad=padding)
    test_dataset = RawDataDataset(root_dir, indices=test_indices, processing_function=img_scaler, mask_labels_processing_function=mask_scaler, pad=padding)


    print('因为没有标注的图片被忽略 可能导致实际的训练数据小于原来的288图片数据')
    print("Number of training figures:", len(train_dataset))
    print("Number of validation figures:", len(valid_dataset))
    print("Number of test figures:", len(test_dataset))
    print()



    

    #1.5 调用数据，类似于上面的train_dataset[0]，batch就是得到的数据,train_dataset里面的数据已经是打乱顺序的数据了
    from torch.utils.data import DataLoader
    n_workers = 5
    train_dataloader = DataLoader(train_dataset, batch_size=5, shuffle=True, num_workers=n_workers)
    valid_dataloader = DataLoader(valid_dataset, batch_size=5, num_workers=n_workers)
    test_dataloader = DataLoader(test_dataset, batch_size=5, num_workers=n_workers)


    

    from reverb.training.pl_models import SupervisedSegmentationModule, mask_to_one_hot
    import pytorch_lightning as pl

    from pytorch_lightning.callbacks import Callback
    import wandb
    import torch

    class PlotCallback_ori(Callback):
        def __init__(self, log_frequency, validation_dataloader, num_classes):
            super().__init__()
            self.log_frequency = log_frequency
            self.validation_dataloader = validation_dataloader
            self.num_classes = num_classes

        def on_validation_epoch_end(self, trainer, pl_module):
            with torch.no_grad(): #禁用了梯度计算
                if (trainer.current_epoch + 1) % self.log_frequency == 0:
                    # Take a random batch from the validation dataloader
                    batch = next(iter(self.validation_dataloader))
                    inputs, masks = batch

                    # Move inputs and targets to the same device as the model
                    inputs = inputs.to(pl_module.device)
                    masks = masks.to(pl_module.device) #[10, 416, 64]
                    # masks_one_hot = mask_to_one_hot(masks, self.num_classes)


                    # Apply the model to the inputs
                    outputs = pl_module(inputs)
                    probs = torch.softmax(outputs, dim=1) #[batch_size, num_classes, height, width] [10, 2, 416, 64]
                    # positive_probs = probs[:, 1]

                    masks_flat = masks.flatten()
                    #outputs_flat = probs.flatten().reshape(-1, 2)
                    
                    probs_perm = probs.permute(0, 2, 3, 1) #B,H,W,2
                    outputs_flat = probs_perm.flatten().reshape(-1, 2)
                    
                    #wandb_logger.log({f"pr_epoch{trainer.current_epoch+1}": wandb.plot.roc_curve(...)})
                    plot_logs = {"pr":wandb.plot.roc_curve(masks_flat.detach().cpu(), outputs_flat.detach().cpu(), 
                                        labels=None, classes_to_plot=None)}
                                # "cf": wandb.sklearn.plot_confusion_matrix(masks_flat.detach().cpu(), outputs_flat.detach().cpu(), self.num_classes) }
                    # Log the plot or results to Wandb
                    #可以理解为定义了接口，用于后面上传log
                    wandb_logger = trainer.logger.experiment
                    predictions_list = []
                    for i in range(inputs.shape[0]): #[10, 1, 416, 64]
                        mask_img = wandb.Image(inputs[i].detach().cpu().numpy(), masks={
                        "predictions": {
                            "mask_data": torch.argmax(outputs[i],dim=0).detach().cpu().numpy() #预测值，height,width格式
                        },
                        "ground_truth": {
                            "mask_data": masks[i].detach().cpu().numpy()
                        }
                        })
                        predictions_list.append(mask_img)
                    wandb_logger.log({f"segmentations": predictions_list})
                    wandb_logger.log(plot_logs)


    class PlotCallback(Callback):
        def __init__(self, log_frequency, validation_dataloader, test_dataloader=None, num_classes=2, max_images_to_log=5):
            super().__init__()
            self.log_frequency = log_frequency
            self.validation_dataloader = validation_dataloader
            self.test_dataloader = test_dataloader
            self.num_classes = num_classes
            self.max_images_to_log = max_images_to_log

        @staticmethod
        def compute_iou(preds, targets):
            """计算单个batch的平均IoU（二分类）"""
            preds = preds.byte()
            targets = targets.byte()
            intersection = torch.logical_and(preds == 1, targets == 1).sum(dim=(1, 2))
            union = torch.logical_or(preds == 1, targets == 1).sum(dim=(1, 2))
            iou = (intersection.float() + 1e-6) / (union.float() + 1e-6)
            return iou.mean().item()

        def evaluate_iou_over_loader(self, pl_module, dataloader):
            """遍历整个dataloader，计算所有batch的IoU均值"""
            pl_module.eval()
            all_ious = []

            for batch in dataloader:
                inputs, masks = batch
                inputs = inputs.to(pl_module.device)
                masks = masks.to(pl_module.device)

                with torch.no_grad():
                    outputs = pl_module(inputs)
                    preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
                    iou = self.compute_iou(preds, masks)
                    all_ious.append(iou)

            return np.mean(all_ious)

        def on_validation_epoch_end(self, trainer, pl_module):
            """每个验证epoch结束后执行：计算验证+测试IoU，上传wandb"""
            epoch = trainer.current_epoch + 1
            if epoch % self.log_frequency != 0:
                return

            wandb_logger = trainer.logger.experiment

            # 🔹 1. 遍历整个验证集计算 IoU
            val_iou = self.evaluate_iou_over_loader(pl_module, self.validation_dataloader)
            wandb_logger.log({f"val_IoU_epoch": val_iou, "epoch": epoch})
            print(f"[Epoch {epoch}] Validation IoU = {val_iou:.4f}")

            # 🔹 2. 遍历测试集（如果提供）
            if self.test_dataloader is not None:
                test_iou = self.evaluate_iou_over_loader(pl_module, self.test_dataloader)
                wandb_logger.log({f"test_IoU_epoch": test_iou, "epoch": epoch})
                print(f"[Epoch {epoch}] Test IoU = {test_iou:.4f}")

            
            # 🔹 4. 打印汇总结果
            print(f"[Epoch {epoch}] Logged Validation IoU = {val_iou:.4f}, Test IoU = {test_iou if self.test_dataloader else 'N/A'}")


    from pytorch_lightning.loggers import WandbLogger
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch import nn
    from pytorch_lightning.loggers import CSVLogger
    import segmentation_models_pytorch as smp
    torch.set_float32_matmul_precision('medium')
    import copy

    csv_logger = CSVLogger("logs", name="no_imagenet_1")
    #for循环，这些记录可能用来验证训练的重复性（是否相同参数设置下结果稳定
    for i in range(1):
        run_name = f'no_imagenet_model_{xx+11}'
        num_classes = 2  # Assuming you have 2 classes (binary segmentation)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print('device is {}'.format(device))
        
        
        weight_decay = 0 #不启用正则化（L2 正则）允许模型参数自由增长，可能会增加过拟合风险

        #加载模型，并且使用imagenet的权重
        model = smp.Unet(
            encoder_name="resnet18",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
            encoder_weights='imagenet',     # use `imagenet` pre-trained weights for encoder initialization
            in_channels=1,                  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
            classes=2,                      # model output channels (number of classes in your dataset)
        )
        

        # 重置参数，完全随机初始化
        
        for m in model.encoder.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        
        
        # -------------------------
        # 保存无预训练初始化后的权重
        # -------------------------
        init_ckpt_path = f"./checkpoints/{run_name}/init.ckpt"
        os.makedirs(f"./checkpoints/{run_name}", exist_ok=True)

        torch.save(model.state_dict(), init_ckpt_path)
        
        
        criterion = nn.CrossEntropyLoss(reduction='none') #返回像素级别的交叉商损失函数，即仍然是一个矩阵，每个像素点都有一个损失函数值

        class_weights = torch.Tensor([0.5, 1]).to(device) #表示一个长度为 2 的权重张量：类别 0 的权重为 0.5。类别 1 的权重为 1.0。
                                                        #这意味着在计算损失时，类别 1 的错误预测将比类别 0 的错误预测对总损失的影响更大。
        
        #训练过程初始化                                                  
        segmentation_module = SupervisedSegmentationModule(model, criterion, num_classes, class_weights, lr = 0.0002, weight_decay=weight_decay)

        #初始化日志记录器：项目名称
        wandb_logger = WandbLogger(project='my_model_No_imagenet', name=run_name, tags=['resnet18', 'No_imagenet', 'wd' + str(weight_decay)],mode='offline',log_model=True)
        # 记录模型结构 记录模型参数梯度的变化，大家一般不关心
        wandb_logger.watch(model, log="all",  log_graph=True,log_freq=1) #,log_freq=10
        wandb_logger.experiment.save(init_ckpt_path)
        print(f"[INFO] Initial checkpoint saved: {init_ckpt_path}")

        #配置模型训练中的 检查点回调函数,自动保存性能最佳的模型，保存验证集的损失 val_loss最小的模型
        best_checkpoint_callback = ModelCheckpoint(
            dirpath=f'./checkpoints/{run_name}',
            filename='best_model',
            save_top_k=1,
            monitor='val_loss',
            mode='min'
        )
        
        #指定roc指标的日志记录的频率，每 3 个 epoch 记录一次验证集的分割结果和相关指标，验证数据加载器，用于从验证集提取一个批次的数据
        #plot_callback = PlotCallback(log_frequency=1, validation_dataloader=valid_dataloader, num_classes=2)  # Log the plot every 3 epochs

        plot_callback = PlotCallback(log_frequency=1, validation_dataloader=valid_dataloader, 
                                    test_dataloader=test_dataloader,num_classes=2,
                                    max_images_to_log=5)  # Log the plot every 3 epochs

        
        #初始化 PyTorch Lightning 的 Trainer，并设置训练过程的相关配置。
        #控制训练日志记录的频率，针对训练损失等常规指标
        trainer = pl.Trainer(
            max_epochs=50,
            accelerator=device,
            logger=[wandb_logger, csv_logger],
            callbacks=[best_checkpoint_callback, plot_callback],  # Add the checkpoint callback
            log_every_n_steps=10 #每10个批次记录训练日志，正常是50个批次，但是我们的训练数据只有400多，一个batch_size=10,即只有40多个批次
        )  # Use GPU if available, otherwise use CPU


        #开始训练，首先执行training_step，下面给定了训练数据，自动从批次提取数据，进行前向计算，计算损失，计算准曲率等放在日志中
        #然后执行验证数据
        trainer.fit(segmentation_module, train_dataloader, valid_dataloader)
        #trainer.validate(segmentation_module, dataloaders=test_dataloader)
        #trainer.test(segmentation_module, dataloaders=test_dataloader)
        #trainer.test(segmentation_module, dataloaders=test_dataloader)
        # 训练完成后，将最佳模型保存为 W&B artifact
        wandb.finish()








