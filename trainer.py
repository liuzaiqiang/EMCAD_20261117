# ============================== 初学者阅读总览 ==============================
# 本文件实现 Synapse 的训练闭环，是理解“数据如何经过模型并产生梯度”的核心入口。
# 主链路：Synapse_dataset -> DataLoader -> EMCADNet 四个 logits -> 监督组合 ->  0.3*交叉熵+0.7*Dice -> backward -> AdamW.step -> 整体病例验证 -> 保存权重。
# 论文对应：
# 第 3.3 节解释四个分割头、多阶段损失和输出聚合；
# 第 4.1 节给出  Synapse 的 224x224、300 epoch、batch size 6、AdamW、lr/weight_decay=1e-4、CE:Dice=0.3:0.7。
# mutation 对 4 个输出的 15 个非空子集逐一计算损失，是当前仓库代码中的监督实现细节；阅读时要与论文第 3.3 节的公式/描述对照。
# 训练以二维切片为样本：[B,1,H,W]；验证以三维病例为样本：[1,D,H,W]，
# val_single_volume 再逐切片送入网络，并按8个前景器官汇总 Dice。
# ========================================================================

# argparse 当前未被直接使用，属于从通用训练模板保留的工程导入。
import argparse
import csv
import json
# logging 同时把训练过程写入 train.log 并输出到终端。
import logging
# os 用于拼接 checkpoint 与 TensorBoard 日志路径。
import os
# random 用于给每个 DataLoader worker 设置不同但可复现的随机种子。
import random
# sys.stdout 被注册为 logging 的终端输出流。
import sys
# time 当前执行路径未直接使用，属于保留导入。
import time
# NumPy 用于输出索引、验证指标累加和均值计算。
import numpy as np
# tqdm 为 epoch/病例循环提供进度条。
from tqdm import tqdm

# torch 提供张量运算、自动求导、设备迁移和权重保存。
import torch
# nn 主要用于多 GPU时的 nn.DataParallel。
import torch.nn as nn
# optim 提供 AdamW；被注释的 SGD 方案也来自这里。
import torch.optim as optim
# SummaryWriter 将标量写成 TensorBoard 可读取的事件文件。
from tensorboardX import SummaryWriter
from lib.run_logging import run_phase
from lib.benchmarking import log_environment, log_json, peak_memory_mb, reset_peak_memory, synchronize, timed_call
# CrossEntropyLoss 对每个像素执行 9 类分类，输入 logits、目标为整数类别编号。
from torch.nn.modules.loss import CrossEntropyLoss
# DataLoader 负责批处理、打乱、并行读取与 pin memory。
from torch.utils.data import DataLoader
# transforms.Compose 串联训练样本变换；当前只有 RandomGenerator。
from torchvision import transforms
# AMP 组件在当前 Synapse 训练函数中没有实际使用，属于保留导入。
from torch.cuda.amp import GradScaler, autocast

# Synapse_dataset 读取二维训练 NPZ/三维 H5；RandomGenerator 做同步增强和缩放。
from utils.dataset_synapse import Synapse_dataset, RandomGenerator
from lib.training_options import build_optimizer, build_scheduler
from lib.resume_training import atomic_torch_save, restore_resume, save_resume
# powerset生成监督组合；DiceLoss 计算多类软Dice；两个volume函数负责整体验证。
from utils.utils import powerset, one_hot_encoder, DiceLoss, val_single_volume
from lib.model_complexity import log_model_complexity
from utils.checkpoint_stats import without_profiling_stats
from utils.synapse_candidate_selection import (
    add_topk_entry, evaluated_checkpoint_name, is_new_best_dice,
    should_enter_topk, validate_topk_config,
)


# 训练过程中调用的整病例评估函数；它返回所有病例、所有前景类别的平均 Dice 标量。
# 注意：split 名为 test_vol，但此训练流程把它作为验证集筛选候选权重；独立测试集应另行提供。
def inference(args, model, best_performance, validation_csv=None, epoch=None):
    # 用完整体目录和 test_vol.txt 创建病例级数据集；单样本通常 image/label=[D,H,W]。
    db_test = Synapse_dataset(base_dir=args.volume_path, split="test_vol",
                              list_dir=args.list_dir, nclass=args.num_classes)
    # batch_size=1 表示每次评估一个病例；不打乱才能保持列表与日志顺序稳定。
    testloader = DataLoader(db_test, batch_size=1,
                            shuffle=False, num_workers=(getattr(args, "val_num_workers", None) if getattr(args, "val_num_workers", None) is not None else min(getattr(args, "num_workers", 1), 1)))
    # 记录本轮需要处理的病例数，即 DataLoader 的迭代次数。
    logging.info("{} test iterations per epoch".format(len(testloader)))
    # 切换到eval模式，冻结 BatchNorm 运行统计并关闭 Dropout 的随机行为。
    model.eval()
    # 先用标量 0 初始化；第一次相加NumPy数组后会变成形状 [num_classes-1] 的向量。
    metric_list = 0.0
    # enumerate 给出病例序号，tqdm 显示进度；sampled_batch 是 DataLoader 拼成的字典。

    # enumerate(testloader)：testloader 是一个 PyTorch 的数据加载器，每次迭代返回一个批次的数据（通常是一个包含图像、标签和病例名的字典）。
    # enumerate 函数为每次迭代包裹了一个从 0 开始的索引 i_batch，这样在循环体内既能获取当前批次的序号，也能获取对应的数据 sampled_batch。

    # tqdm(...)：tqdm 是一个快速、可扩展的进度条工具。将 enumerate(testloader) 的迭代器传入 tqdm 后，它会在终端实时渲染出一个进度条，自动显示已处理的批次数、总批次数、耗时以及预计剩余时间等信息。
    # 该for循环每执行一次，就处理一个测试病例；循环的总执行次数完全取决于测试集划分（如 test_vol.txt 列表）中包含的病例数量
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        # 读取原始病例最后两个空间维度；h、w 在本函数后续没有使用，是保留的调试信息。
        h, w = sampled_batch["image"].size()[2:]
        # image/label 通常为 [1,D,H,W]；case_name 从长度为 1 的字符串列表中取出。
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        # val_single_volume 会逐切片缩放到 [img_size,img_size]，前向推理、argmax，再还原原尺寸。
        # 返回长度 num_classes-1 的列表；每个元素是对应前景类别在该病例上的 Dice。
        metric_i = val_single_volume(image, label, model, classes=args.num_classes,
                                     patch_size=[args.img_size, args.img_size],
                                     # case 用于日志语义；z_spacing 传入但当前 val_single_volume 的 Dice 路径不使用物理间距。
                                     case=case_name, z_spacing=args.z_spacing)
        # 把当前病例的 8 类 Dice 转为 NumPy 数组并累加到跨病例总和。
        # metric_list在for循环内的含义：在遍历测试集的 for 循环中，metric_list 依次累加每个病例的评估指标。此时它的数值含义是所有已遍历病例的各前景类别 Dice 系数之和。它是一个形状为 [num_classes-1] 的一维 NumPy 数组，其中每个元素对应当前已处理病例在某个前景类别上的 Dice 值总和。
        metric_list += np.array(metric_i)
    # 除以病例数得到每个前景类别的病例平均 Dice，形状仍是 [8]。
    # 在 for 循环结束后，代码执行了 metric_list = metric_list / len(db_test)。此时它的数值含义变为每个前景类别在所有测试病例上的平均 Dice 系数。数组形状仍为 [num_classes-1]，其中第 i 个元素代表第 i+1 个前景类别在整个测试集上的宏平均 Dice。
    # metric_list的值的格式的举例：array([0.82, 0.75, 0.88, 0.79, 0.91, 0.70, 0.85, 0.77])
    metric_list = metric_list / len(db_test)
    # 再沿类别维求均值，得到单个 macro mean Dice，用作 checkpoint 选择指标。
    # 随后，代码通过 np.mean(metric_list, axis=0) 对该数组沿类别维度再次求均值，得到所有前景类别的总体宏平均 Dice，用作模型 checkpoint 选择的依据。
    performance = np.mean(metric_list, axis=0)
    if validation_csv is not None and epoch is not None:
        from research_diagnostics import append_epoch
        append_epoch(os.path.dirname(validation_csv),epoch,["aorta","gallbladder","left kidney","right kidney","liver","pancreas","spleen","stomach"],metric_list,scope="shared_test_vol")
        file_exists = os.path.exists(validation_csv)
        with open(validation_csv, "a", newline="", encoding="utf-8") as stream:
            fieldnames = ["epoch", "mean_dice"]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({"epoch": epoch, "mean_dice": float(performance)})
    # 提前判断并更新历史最优值，使后续日志语义准确  2026-09-11凌晨添加
    if is_new_best_dice(performance, best_performance):
        best_performance = performance
    # 记录当前性能及历史最好性能，便于观察验证 Dice 的变化。
    logging.info('Testing performance in val model: mean_dice : %f, best_dice : %f' % ( performance, best_performance))
    # 返回 Python/NumPy 标量，供训练主循环比较大小。
    return performance


def log_synapse_full_metrics(event, context, mean_metrics, per_class):
    metric_names = ("dice", "hd95", "iou", "asd")
    log_json(logging, event, {
        **context,
        "mean": dict(zip(metric_names, mean_metrics)),
        "per_class": {
            class_id: dict(zip(metric_names, values))
            for class_id, values in enumerate(per_class, start=1)
        },
    })


def evaluate_full_validation_metrics(args, model, *, epoch, rank_dice):
    """Compute test_synapse's four metrics on the existing validation split.

    This is model evaluation only: no backward pass, optimizer step, checkpoint
    reload, prediction export, or access to an independent held-out test set.
    """
    dataset = Synapse_dataset(base_dir=args.volume_path, split="test_vol",
                              list_dir=args.list_dir, nclass=args.num_classes)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=(getattr(args, "val_num_workers", None) if getattr(args, "val_num_workers", None) is not None else min(getattr(args, "num_workers", 1), 1)))
    case_count = len(dataset)
    if not case_count:
        raise ValueError("Synapse validation list is empty")
    run = {"epoch": epoch, "rank_dice": rank_dice, "split": "test_vol", "cases_total": case_count}
    log_json(logging, "SYNAPSE_TOPK_FULL_START", run)
    model.eval()
    per_class_sum = np.zeros((args.num_classes - 1, 4), dtype=np.float64)
    per_case = []
    with torch.no_grad():
        for case_index, sample in enumerate(loader):
            case_name = sample["case_name"][0]
            context = {"epoch": epoch, "case_index": case_index, "case": case_name}
            log_json(logging, "SYNAPSE_TOPK_CASE_START", context)
            case_metrics = np.asarray(
                val_single_volume(sample["image"], sample["label"], model,
                                  classes=args.num_classes,
                                  patch_size=[args.img_size, args.img_size],
                                  full_metrics=True),
                dtype=np.float64,
            )
            per_class_sum += case_metrics
            case_result = {
                "case": case_name,
                "mean_metrics": case_metrics.mean(axis=0).tolist(),
                "per_class": case_metrics.tolist(),
            }
            log_synapse_full_metrics(
                "SYNAPSE_TOPK_CASE_RESULT", context, case_result["mean_metrics"], case_result["per_class"],
            )
            per_case.append(case_result)
    per_class = per_class_sum / case_count
    overall = per_class.mean(axis=0)
    if not np.isfinite(overall).all():
        raise ValueError("Non-finite Synapse validation metrics")
    log_synapse_full_metrics(
        "SYNAPSE_TOPK_FULL_RESULT", run, overall.tolist(), per_class.tolist(),
    )
    return {
        "mean_dice": float(overall[0]),
        "mean_hd95": float(overall[1]),
        "mean_iou": float(overall[2]),
        "mean_asd": float(overall[3]),
        "per_class": per_class.tolist(),
        "per_case": per_case,
        "cases": case_count,
    }


def write_topk_manifest(path, board, size, threshold_percent):
    """Atomically publish the current ranking before deleting displaced weights."""
    temporary_path = path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as stream:
        json.dump({"topk_size": size,
                   "dice_threshold_percent": threshold_percent,
                   "ranking_metric": "rank_dice",
                   "entries": board}, stream, ensure_ascii=False, indent=2)
    os.replace(temporary_path, path)


def record_synapse_evaluation_time(path, epoch, phase, elapsed_seconds,
                                   phase_total_seconds, full_count, full_total_seconds):
    """Keep per-pass wall time in both the training log and a machine-readable CSV."""
    row = {"epoch": epoch, "phase": phase, "elapsed_seconds": elapsed_seconds,
           "includes_checkpoint_write": 0,
           "phase_cumulative_seconds": phase_total_seconds,
           "full_evaluation_count": full_count,
           "full_evaluation_cumulative_seconds": full_total_seconds}
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    logging.info(
        "SYNAPSE_EVALUATION_TIME epoch=%d phase=%s elapsed_seconds=%.4f "
        "phase_cumulative_seconds=%.4f full_evaluation_count=%d "
        "full_evaluation_cumulative_seconds=%.4f includes_checkpoint_write=0",
        epoch, phase, elapsed_seconds, phase_total_seconds,
        full_count, full_total_seconds,
    )


# Synapse 训练主函数：args 提供配置，model 是已创建的 EMCADNet，snapshot_path 是本次实验目录。
def trainer_synapse(args, model, snapshot_path):
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size,
                         args.synapse_topk_dice_threshold)
    # 配置文件日志；每条记录带时分秒和毫秒，写入当前实验目录的 train.log。
    logging.basicConfig(filename=snapshot_path + "/train.log", level=logging.INFO,
                        # message 是调用 logging.info 传入的正文。
                        format='[%(asctime)s.%(msecs)03d] %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')
    # 再挂一个 stdout handler，使同一条日志也实时显示在终端。
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # 把全部命令行配置写入日志，这是复现实验时最基本的配置快照。
    logging.info(str(args))
    # 训练峰值显存统计只读取完整训练 step 后的 CUDA 峰值，不改变 Synapse 训练过程。
    train_memory_logged = False
    reset_peak_memory(torch.device("cuda"))
    train_environment = log_environment(logging, torch.device("cuda"), prefix="BENCHMARK_TRAIN_ENV")
    # Synapse 的模型已由 train_synapse.py 构建；这里是统一训练日志入口。
    with open(os.path.join(snapshot_path, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)
    validation_csv = os.path.join(snapshot_path, "validation_metrics.csv")
    topk_csv = os.path.join(snapshot_path, "synapse_topk_history.csv")
    topk_jsonl = os.path.join(snapshot_path, "synapse_topk_history.jsonl")
    topk_manifest = os.path.join(snapshot_path, "synapse_topk_manifest.json")
    evaluation_timing_csv = os.path.join(snapshot_path, "synapse_evaluation_timing.csv")
    log_model_complexity(
        model,
        (1, 1, args.img_size, args.img_size),
        output_path=os.path.join(snapshot_path, "model_complexity.txt"),
    )
    # 缓存基础学习率，后面创建优化器并在每次迭代写回参数组。
    base_lr = args.base_lr
    # 缓存类别总数；9 包含背景，将用于构造多类 DiceLoss。
    num_classes = args.num_classes
    # DataLoader 总 batch size 按“单卡 batch size x 期望 GPU 数”计算。
    # 后面若启用 DataParallel，PyTorch 会再把该批次切分到多张卡。
    batch_size = args.batch_size * args.n_gpu
    # 训练集按train.txt逐行读取二维 NPZ 切片。
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,
                               # Compose 目前只有一个变换：随机旋转/翻转，并缩放为统一的 224x224。
                               transform=transforms.Compose(
                                   # 变换输出 image=[1,H,W] float32、label=[H,W] int64。
                                   [RandomGenerator(output_size=[args.img_size, args.img_size], use_augmentation=bool(getattr(args, 'use_augmentation', 1)), rot_flip_prob=getattr(args, 'rot_flip_prob', 0.5), rotate_prob=getattr(args, 'rotate_prob', 0.25), rotation_limit=getattr(args, 'rotation_limit', 20))]))

    # 打印训练切片总数；这是切片数，不是患者/体数据数。
    print("The length of train set is: {}".format(len(db_train)))


    # DataLoader 为每个 worker 调用此函数，使不同 worker 不共享完全相同的 Python 随机序列。
    # 如果数据增强使用 Python 的 random，就可能造成：
    #       不同样本使用相同的旋转角度；
    #       不同样本进行相同的翻转；
    #        随机裁剪模式高度重复；
    #        多 worker 的随机增强失去独立性。
    # 这会降低数据增强的多样性。
    def worker_init_fn(worker_id):
        # worker0使用seed，worker1使用seed+1，依此类推。
        # 所有 worker 使用同一个实验的随机种子体系，但每个 worker 拥有自己的随机子序列。
        random.seed(args.seed + worker_id)

    # 构造训练批次：shuffle=True 每个epoch重排切片；pin_memory=True可加快CPU->GPU 拷贝。
    #trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn)
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True,
                             num_workers=getattr(args, 'num_workers', 0), pin_memory=bool(getattr(args, 'pin_memory', 1)),
                             worker_init_fn=worker_init_fn)
    # 下面两行原注释提示 Windows 多进程读取可能需要 num_workers=0；当前真正执行的是上面的 8。
    # windows下 num_workers需要改为0
    # trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True,worker_init_fn=worker_init_fn)
    # 选择设备；虽然这里有 CPU 回退，入口 train_synapse.py 在此之前已经 model.cuda()，所以整体仍要求 CUDA。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.n_gpu > 1:
        model = nn.DataParallel(model, device_ids=list(range(args.n_gpu)))
    checkpoint_model = model.module if isinstance(model, nn.DataParallel) else model
    # 确保模型最终位于选择的设备；对 DataParallel 而言主模块位于默认 CUDA 设备。
    model.to(device)

    # 切换训练模式，使 BatchNorm 更新统计量、Dropout（若有）启用随机失活。
    model.train()
    # 交叉熵输入 [B,9,H,W] 原始 logits，目标 [B,H,W] long；内部完成 log-softmax/NLL。
    ce_loss = CrossEntropyLoss()
    # DiceLoss 会 softmax 后把整数标签 one-hot，逐类计算并平均 9 个类别的 Dice loss。
    dice_loss = DiceLoss(num_classes, smooth=getattr(args, 'dice_smooth', 1e-5))

    # 这是保留的 SGD 备选方案
    # optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # 当前实际优化器是 AdamW；weight decay=1e-4 与论文第 4.1 节设置一致。
    optimizer = build_optimizer(args, model.parameters())
    scheduler = build_scheduler(args, optimizer)
    # TensorBoard 事件写入 snapshot_path/log，可用 total_loss 与 lr 曲线观察训练。
    writer = SummaryWriter(snapshot_path + '/log')
    # 全局迭代计数从 0 开始，每处理一个 batch 后加 1。
    iter_num = 0
    # 外层 epoch 上限直接来自 --max_epochs。
    max_epoch = args.max_epochs
    # 实际最大迭代数由 epoch 数乘每 epoch 批次数决定；不会使用 args.max_iterations。
    max_iterations = args.max_epochs * len(trainloader)
    # 写入每 epoch 批次数和预计总迭代数，便于核对训练是否完整。
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    # 关闭动态前 N 时沿用历史最高 Dice 保存 best.pth，持平不覆盖。
    best_performance = float("-inf")
    topk_board = []
    previous_best_path = None
    basic_evaluation_seconds = 0.0
    full_evaluation_count = 0
    full_evaluation_seconds = 0.0
    loaders = {"train": trainloader}
    start_epoch, iter_num, selection = restore_resume(
        args, snapshot_path, model, optimizer, scheduler, None, loaders)
    if selection:
        best_performance = selection["best_performance"]
        topk_board = selection["topk_board"]
        previous_best_path = (os.path.join(snapshot_path, selection["previous_best"])
                              if selection["previous_best"] else None)
        basic_evaluation_seconds = selection["basic_evaluation_seconds"]
        full_evaluation_count = selection["full_evaluation_count"]
        full_evaluation_seconds = selection["full_evaluation_seconds"]
    if args.synapse_topk_enabled == 1:
        write_topk_manifest(topk_manifest, topk_board, args.synapse_topk_size,
                            args.synapse_topk_dice_threshold)
    # tqdm 包装 epoch 范围，ncols=70 固定终端进度条宽度。创建一个带进度条的 epoch 循环。ncols=70 限制进度条宽度。
    iterator = tqdm(range(start_epoch, max_epoch + 1), ncols=70,
                    total=max_epoch, initial=start_epoch - 1)

    # 外层循环统一使用一基轮次，续训从已完成轮次的下一轮开始。
    for epoch_num in iterator:
        # 每个 epoch 开始前确保模型处于训练模式  2026-08-31 16:45新增
        with run_phase("train", args.dataset, epoch=epoch_num, model=model):
            model.train()
            # 内层循环逐批读取字典；i_batch 是当前 epoch 内的 batch 序号。
            for i_batch, sampled_batch in enumerate(trainloader):
                # DataLoader 堆叠后，image_batch 通常 [B,1,224,224]，label_batch 通常 [B,224,224]。
                image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                # 将图像和标签移到默认 GPU
                # squeeze(1)只在标签含冗余通道维[B,1,H,W] 时移除它。
                # CrossEntropyLoss 最终要求标签形状 [B,H,W]，每个值是 0.......8的类别索引。
                image_batch, label_batch = image_batch.cuda(), label_batch.squeeze(1).cuda()
                # 训练模式前向：EMCADNet 返回由粗到细的四个全分辨率 logits，均为 [B,9,224,224]。
                # 论文第 3.2/3.3 节把它们记作多阶段分割输出；这里变量名P表示 prediction list。
                # 注意，mode='train' 只是你这个 EMCAD forward() 的参数，不能替代 PyTorch 的 model.train()。真正决定 BatchNorm、Dropout 是否处于训练状态的是模型的 training 属性。
                P = model(image_batch, mode='train')
                # 兼容只返回单张量的其他模型：统一包装为列表，后续监督代码只处理 list。
                # 如果模型只返回一个 Tensor，就把它包装为只有一个元素的列表。这样后面统一使用 P[index]，不用为单输出模型和多输出模型各写一套逻辑。
                if not isinstance(P, list):
                    # 单输出模型经包装后 len(P)=1。
                    P = [P]
                # 监督组合只需根据输出个数计算一次；ss 之后在后续所有 batch/epoch 中复用。
                # 在本进程第一个 batch 初始化；续训也必须执行。
                if epoch_num == start_epoch and i_batch == 0:
                    # 对当前 EMCADNet，n_outs=4。
                    n_outs = len(P)
                    # 生成 [0,1,2,3]，分别索引 p4、p3、p2、p1 四级输出。
                    out_idxs = list(np.arange(n_outs))
                    # mutation 使用幂集监督：4 个输出共有 2^4=16 个子集，空集稍后跳过，实际 15 组。
                    if args.supervision == 'mutation':
                        # powerset 返回各类输出索引组合；每组 logits 在通道与空间位置上逐元素相加。
                         # powerset([0,1,2,3]) 生成所有子集：
                        # [], [0], [1], [2], [3],
                        # [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
                        # [0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3],
                        # [0, 1, 2, 3]
                        ss = [x for x in powerset(out_idxs)]
                    # deep_supervision 只对每个输出单独计算，共 4 组，不计算输出和的组合。
                    elif args.supervision == 'deep_supervision':
                        # 结果为 [[0],[1],[2],[3]]。 四个输出各自单独计算一次损失，不计算输出之间的组合。
                        ss = [[x] for x in out_idxs]
                    # 任何其他字符串（通常 last_layer）只监督列表最后一个输出。
                    else:
                        # Python 索引 -1 指向 P[-1]，即最终/最高分辨率分割头 p1。
                        # 这就是只监督最终输出的 last_layer 模式。
                        ss = [[-1]]
                    # 打印监督组合，便于确认本次实验究竟累加了多少项损失。
                    print("深监督组合：",ss)
                # 当前 batch 的总损失从 0 开始；首次加 Tensor 后自动变为带梯度的标量 Tensor。
                loss = 0.0
                # 每个监督组内部采用 30% 交叉熵 + 70% Dice，与论文第 4.1 节一致。
                w_ce, w_dice = getattr(args, 'ce_weight', 0.3), getattr(args, 'dice_weight', 0.7)
                # 遍历监督组合；mutation 为 16 次循环，其中空集不产生损失。s 是当前组合的索引列表。例如 mutation 中可能是 [0]、[1,3] 或 [0,1,2,3]。
                for s in ss:
                    # 当前组合的聚合 logits 初始化为 0；加上第一个输出后成为 [B,9,H,W] Tensor。
                    iout = 0.0
                    # 空集合没有可监督输出，直接进入下一组合。空集没有任何输出可相加。如果不跳过，iout 会保持普通数字 0.0，既没有预测形状，也没有梯度关系，不能送入损失函数。这里的 continue 只跳过当前组合，不会跳过整个 batch。
                    if (s == []):
                        # continue 只跳过当前 s，不跳过整个 batch。
                        continue
                    # 把该组合中指定的预测头逐元素求和；这里相加的是 logits，不是 softmax 概率。
                    for idx in range(len(s)):
                        # s[idx]是P的索引；各输出已上采样到相同 [B,9,H,W]，因此可以直接相加。
                        iout += P[s[idx]]

                    # 多类交叉熵惩罚每个像素的类别预测；label_batch[:] 只是取完整标签，long保证整数类型。CE 在每个像素比较 9 个类别 logits 与真实类别，内部完成 log-softmax 和负对数似然。
                    # label_batch[:] 表示取全部标签；关键操作是后面的 .long()，保证 CE 接收整数类别索引。
                    loss_ce = ce_loss(iout, label_batch[:].long())
                    # DiceLoss 内部 softmax=True，把 logits 转为 9 类概率并与 one-hot 标签计算重叠。训练阶段使用连续概率计算 Dice，而不是 argmax 后的离散图，这样梯度才能回到网络。
                    loss_dice = dice_loss(iout, label_batch, softmax=True)
                    # 把该组合的加权损失累加到总损失；没有再除以组合数。
                    # 因此 mutation(15组)的 loss 数值尺度天然大于 deep_supervision(4组)，两者不可直接横比。
                    loss += (w_ce * loss_ce + w_dice * loss_dice)

                # 清除上一个 batch 残留梯度；默认把梯度张量写成 0。
                optimizer.zero_grad()
                # 从总损失沿 15/4/1 条监督路径反向传播，梯度最终汇合到共享编码器和解码器参数。同一个输出若出现在多个组合中，会收到多个路径的梯度贡献；
                loss.backward()
                # AdamW 根据当前梯度、学习率和权重衰减更新一次全部可训练参数。
                optimizer.step()
                if not train_memory_logged:
                    synchronize(torch.device("cuda"))
                    log_json(logging, "BENCHMARK_TRAIN_PEAK_GPU_MEMORY", {
                        "measurement_policy": "peak after first complete forward/backward/optimizer step",
                        "batch_size": args.batch_size,
                        "input_size": args.img_size,
                        "amp": False,
                        "optimizer": "AdamW",
                        "environment": train_environment,
                        **peak_memory_mb(torch.device("cuda")),
                    })
                    train_memory_logged = True
                # 因此 mutation 不是“多打印几个损失”，而是确实改变了梯度。四个输出头以及它们之前共享的 decoder、encoder 都会受到这些监督路径影响。

                """
            P 是概率吗？不是。它是 logits。概率只在 CE 内部或 DiceLoss 的 softmax=True 分支中产生。
            四个输出代表四个类别吗？不是。它们代表四个解码阶段；每个输出内部都有 9 个类别通道。
            为什么 loss 可能很大？因为一个 batch 中可能累加 15 组损失，尤其 mutation 的数值尺度天然较大。
            为什么 Dice 要 one-hot？CE 使用类别索引图；Dice 要逐类别比较预测概率图和目标掩膜，所以需要把标签变成 [B,9,H,W]。
            核心思想是：模型产生多个尺度的分割 logits，训练器按监督策略选择单个输出或输出组合，用 CE 和 Dice 共同约束，再把所有监督路径的损失交给反向传播。
            """
                # 原作者保留的多项式学习率衰减公式
                # lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # we did not use this

                # 当前学习率始终等于 base_lr，即 constant learning rate。
                lr_ = base_lr if scheduler is None else optimizer.param_groups[0]['lr']
                # 遍历优化器参数组；当前通常只有一个组。
                for param_group in optimizer.param_groups:
                    # 把组学习率写回常数；因创建 AdamW 时已是 base_lr，这里主要用于明确策略。
                    param_group['lr'] = lr_

                # 一个 batch 更新完成后，全局 step 加 1。
                iter_num = iter_num + 1
                # 将本step学习率写入 TensorBoard 的 info/lr 曲线。
                writer.add_scalar('info/lr', lr_, iter_num)
                # 将包含所有监督组合之和的总损失写入 info/total_loss。
                writer.add_scalar('info/total_loss', loss, iter_num)
                # 每 50个全局 step 打印一次细粒度训练日志。
                if iter_num % 50 == 0:
                    # loss.item() 把单元素 GPU Tensor 同步取回为 Python 数值用于格式化。
                    logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (
                        iter_num, epoch_num, loss.item(), lr_))

            # 一个 epoch 结束后记录最后一个 batch 的 loss；它不是该 epoch 所有 batch 的平均值。
            # 它在一个 epoch 的所有训练批次都完成后才执行。
            # 记录对象：代码直接使用了 loss.item() 和 lr_，而没有对整个 epoch 的损失进行累加或求平均。因此，它记录的是当前 epoch 中最后一个批次的损失值和学习率，而非该 epoch 的平均损失。
            # 这段代码则确保无论 epoch 内包含多少个批次，每个 epoch 结束时都会有一行固定的记录，方便按 epoch 维度快速追踪训练状态。

            logging.info('iteration %d, epoch %d : loss : %f, lr: %f' %
                         (iter_num, epoch_num, loss.item(), lr_))

        if scheduler is not None:
            scheduler.step()

        # 在完整体数据上计算宏平均 Dice；函数内部会执行 model.eval()。
        with run_phase("validate_dice", args.dataset, epoch=epoch_num, split="test_vol", model=model):
            performance, basic_elapsed = timed_call(
                lambda: inference(args, model, best_performance,
                                  validation_csv=validation_csv, epoch=epoch_num),
                device,
            )
            basic_evaluation_seconds += basic_elapsed
            record_synapse_evaluation_time(
                evaluation_timing_csv, epoch_num, "dice_only", basic_elapsed,
                basic_evaluation_seconds, full_evaluation_count, full_evaluation_seconds,
            )
        metrics = None
        # Preserve the original best-only selection; complete evaluation supplies the filename.
        if args.synapse_topk_enabled == 0:
            if is_new_best_dice(performance, best_performance):
                with run_phase("validate_full", args.dataset, epoch=epoch_num, split="test_vol", model=model):
                    metrics, full_elapsed = timed_call(
                        lambda: evaluate_full_validation_metrics(args, model, epoch=epoch_num, rank_dice=float(performance)), device)
                full_evaluation_count += 1
                full_evaluation_seconds += full_elapsed
                record_synapse_evaluation_time(evaluation_timing_csv, epoch_num, "best_full_metrics", full_elapsed,
                                               full_evaluation_seconds, full_evaluation_count, full_evaluation_seconds)
                best_filename = evaluated_checkpoint_name(epoch_num, metrics, prefix="best")
                best_path = os.path.join(snapshot_path, best_filename)
                atomic_torch_save(without_profiling_stats(checkpoint_model.state_dict()), best_path)
                index = os.path.join(snapshot_path, "best.json")
                with open(index + ".tmp", "w", encoding="utf-8") as stream:
                    json.dump({"checkpoint": best_filename, "epoch": epoch_num, "metrics": metrics}, stream, ensure_ascii=False, indent=2, allow_nan=False)
                os.replace(index + ".tmp", index)
                if previous_best_path and previous_best_path != best_path:
                    os.remove(previous_best_path)
                previous_best_path = best_path
                best_performance = performance
                logging.info("Saved Synapse best checkpoint: %s", best_path)

        # 开关为 1：用本轮基础 Dice 判断是否进入动态前 N，再计算完整指标。
        elif should_enter_topk(float(performance), topk_board,
                             args.synapse_topk_size, args.synapse_topk_dice_threshold):
            with run_phase("validate_full", args.dataset, epoch=epoch_num, split="test_vol", model=model):
                metrics, full_elapsed = timed_call(
                    lambda: evaluate_full_validation_metrics(
                        args, model, epoch=epoch_num, rank_dice=float(performance),
                    ),
                    device,
                )
                full_evaluation_count += 1
                full_evaluation_seconds += full_elapsed
                record_synapse_evaluation_time(
                    evaluation_timing_csv, epoch_num, "full_metrics", full_elapsed,
                    full_evaluation_seconds, full_evaluation_count, full_evaluation_seconds,
                )
                logging.info(
                    "Synapse top-K candidate epoch=%d rank_dice=%.6f full_dice=%.6f hd95=%.6f iou=%.6f asd=%.6f cases=%d",
                    epoch_num, float(performance),
                    metrics["mean_dice"], metrics["mean_hd95"],
                    metrics["mean_iou"], metrics["mean_asd"], metrics["cases"],
                )
                filename = evaluated_checkpoint_name(epoch_num, metrics)
                checkpoint_path = os.path.join(snapshot_path, filename)
                atomic_torch_save(without_profiling_stats(checkpoint_model.state_dict()), checkpoint_path)
                row = {
                    "epoch": epoch_num,
                    "rank_dice": float(performance),
                    "mean_dice": metrics["mean_dice"],
                    "mean_hd95": metrics["mean_hd95"],
                    "mean_iou": metrics["mean_iou"],
                    "mean_asd": metrics["mean_asd"],
                    "cases": metrics["cases"],
                    "selection_split": "test_vol",
                    "volume_path": args.volume_path,
                    "list_dir": args.list_dir,
                    "checkpoint": filename,
                }
                with open(topk_csv, "a", newline="", encoding="utf-8") as stream:
                    csv_row = {
                        **row,
                        "per_class": json.dumps(metrics["per_class"], ensure_ascii=False),
                        "per_case": json.dumps(metrics["per_case"], ensure_ascii=False),
                    }
                    csv_writer = csv.DictWriter(stream, fieldnames=list(csv_row))
                    if stream.tell() == 0:
                        csv_writer.writeheader()
                    csv_writer.writerow(csv_row)
                with open(topk_jsonl, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({**row, "per_class": metrics["per_class"],
                                             "per_case": metrics["per_case"]},
                                            ensure_ascii=False) + "\n")
                topk_board, evicted = add_topk_entry(topk_board, row, args.synapse_topk_size)
                write_topk_manifest(topk_manifest, topk_board, args.synapse_topk_size,
                                    args.synapse_topk_dice_threshold)
                for removed in evicted:
                    removed_path = os.path.join(snapshot_path, removed["checkpoint"])
                    os.remove(removed_path)
                    logging.info("Removed displaced Synapse top-K checkpoint: %s", removed_path)
                logging.info("Saved Synapse top-K checkpoint: %s", checkpoint_path)
        if is_new_best_dice(performance, best_performance):
            best_performance = performance

        # Optional fixed final checkpoint, independent of Top-N admission.
        if epoch_num == max_epoch and getattr(args, "save_last", 0) == 1:
            if metrics is None:
                with run_phase("validate_full", args.dataset, epoch=max_epoch, split="test_vol", model=model):
                    metrics, full_elapsed = timed_call(
                        lambda: evaluate_full_validation_metrics(args, model, epoch=max_epoch, rank_dice=float(performance)), device)
                full_evaluation_count += 1
                full_evaluation_seconds += full_elapsed
                record_synapse_evaluation_time(evaluation_timing_csv, max_epoch, "last_full_metrics", full_elapsed,
                                               full_evaluation_seconds, full_evaluation_count, full_evaluation_seconds)
            last_filename = evaluated_checkpoint_name(max_epoch, metrics, prefix="last")
            last_path = os.path.join(snapshot_path, last_filename)
            atomic_torch_save(without_profiling_stats(checkpoint_model.state_dict()), last_path)
            index = os.path.join(snapshot_path, "last.json")
            with open(index + ".tmp", "w", encoding="utf-8") as stream:
                json.dump({"checkpoint": last_filename, "epoch": max_epoch, "metrics": metrics}, stream, ensure_ascii=False, indent=2, allow_nan=False)
            os.replace(index + ".tmp", index)
            logging.info("Saved Synapse final checkpoint: %s", last_path)

        save_resume(args, snapshot_path, epoch_num, iter_num, model, optimizer,
                    scheduler, None, loaders, {
                        "best_performance": best_performance, "topk_board": topk_board,
                        "previous_best": os.path.basename(previous_best_path) if previous_best_path else None,
                        "basic_evaluation_seconds": basic_evaluation_seconds,
                        "full_evaluation_count": full_evaluation_count,
                        "full_evaluation_seconds": full_evaluation_seconds,
                    }, writer)

    logging.info(
        "SYNAPSE_EVALUATION_SUMMARY epochs=%d dice_only_count=%d "
        "dice_only_total_seconds=%.4f full_evaluation_count=%d "
        "full_evaluation_total_seconds=%.4f",
        max_epoch, max_epoch, basic_evaluation_seconds,
        full_evaluation_count, full_evaluation_seconds,
    )
    # 刷新并关闭 TensorBoard writer，确保事件文件完整落盘。
    writer.close()
    # 返回人类可读状态字符串；train_synapse.py 当前没有接收或打印这个返回值。
    return "Training Finished!"
