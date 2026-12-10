# ============================== 初学者阅读总览 ==============================
# 本文件加载训练得到的 Synapse checkpoint，对完整 3D CT 病例执行逐切片推理。
# 数据流：病例 [1,D,H,W] -> 每张切片缩放到 224x224 -> EMCAD 四级 logits ->
# 取最后一级 logits -> softmax + argmax -> 恢复原尺寸 -> 拼回 [D,H,W] 预测体 ->
# 对 8 个前景器官分别计算 Dice、HD95、Jaccard、ASD，并可保存 NIfTI/叠加图。
# 论文对应：模型结构见第 3.2 节与图 2；Synapse 结果见第 4.2.2 节相关表格；
# 数据集与指标定义见补充材料第 7.1、7.2 节。本文件中的目录命名、PNG/NIfTI 输出、
# 候选权重由调用者明确指定，属于仓库工程实现，不是模型结构本身。
# ========================================================================

# argparse 解析测试路径、网络结构和保存选项。
import argparse
from lib.run_logging import run_phase
from utils.checkpoint_stats import without_profiling_stats
from lib.test_output_paths import prepare_test_output
# json 用来读取训练 checkpoint 同目录中的 config.json，自动复用训练时的结构和推理尺寸。
import json
import csv
# logging 将逐病例与逐类别指标写入文件并同步输出到终端。
import logging
# os 负责 checkpoint、日志和预测目录的拼接/创建。
import os
# random 用于固定 Python 随机数状态；纯推理通常不应含随机增强。
import random
# sys.stdout 被添加为 logging 的流处理器。
import sys
# NumPy 用于把病例指标列表转数组并做宏平均。
import numpy as np
# torch 用于构建模型、加载 state_dict 和执行 GPU 推理。
import torch
import time
from lib.benchmarking import (InferenceBenchmark, benchmark_repeated_forward,
                              log_environment, log_json, peak_memory_mb, reset_peak_memory,
                              synchronize, timed_call)
# cuDNN 开关与训练入口一致，用于速度/确定性的取舍。
import torch.backends.cudnn as cudnn
# nn 在当前文件执行路径中未直接使用，是保留导入。
import torch.nn as nn
# DataLoader 每次提供一个完整病例。
from torch.utils.data import DataLoader
# tqdm 展示病例级推理进度。
from tqdm import tqdm

# Synapse_dataset 在 test_vol 分支读取完整 .npy.h5 病例。
from utils.dataset_synapse import Synapse_dataset
# test_single_volume 负责逐切片前向、恢复尺寸、计算 4 项指标并按需保存结果。
from utils.utils import test_single_volume, check_synapse_png

# EMCADNet 必须用与训练 checkpoint 一致的结构参数重新实例化。
from lib.networks import EMCADNet
from lib.project_paths import DEFAULT_DATA_DIR
from lib.pretrained_paths import DEFAULT_PVT_DIR

# 创建命令行解析器。
parser = argparse.ArgumentParser()

# 完整体测试目录；默认名带 _new，与训练入口默认 volume_path 不同，需人工确认划分一致。
parser.add_argument('--volume_path', type=str,
                    default=str(DEFAULT_DATA_DIR / 'Synapse/test_vol_h5'), help='root dir for validation volume data')
# 数据集键用于查询后面的 dataset_config；当前只支持 Synapse。
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
# 9 个网络输出通道=背景+8个器官；测试指标循环会跳过背景类别 0。
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
# 列表目录应包含 test_vol.txt，每行对应一个 H5 病例名。
parser.add_argument('--list_dir', type=str,
                    default=str(DEFAULT_DATA_DIR / 'Synapse/lists/lists_Synapse'), help='list dir')

# network related parameters
# 编码器必须与训练时一致，否则 state_dict 的参数名/形状通常无法严格加载。
parser.add_argument('--encoder', type=str,
                    default='pvt_v2_b2', help='Name of encoder: pvt_v2_b2, pvt_v2_b0, resnet18, resnet34 ...')
# MSCB 扩张倍数属于网络结构，测试时必须复用训练配置。
parser.add_argument('--expansion_factor', type=int,
                    default=2, help='expansion factor in MSCB block')
# MSDC 多尺度核列表属于网络结构；论文默认 [1,3,5]。
parser.add_argument('--kernel_sizes', type=int, nargs='+',
                    default=[1, 3, 5], help='multi-scale kernel sizes in MSDC block')
# LGAG 卷积核大小属于结构参数。
parser.add_argument('--lgag_ks', type=int,
                    default=3, help='Kernel size in LGAG')
# MSCB 激活类型必须与训练网络一致。
parser.add_argument('--activation_mscb', type=str,
                    default='relu6', help='activation used in MSCB: relu6 or relu')
# 出现该旗标表示深度卷积分支采用串行而非默认并行。
parser.add_argument('--no_dw_parallel', action='store_true',
                    default=False, help='use this flag to disable depth-wise parallel convolutions')
# 出现该旗标表示多尺度分支采用 concat；默认 add。
parser.add_argument('--concatenation', action='store_true',
                    default=False, help='use this flag to concatenate feature maps in MSDC block')
# 测试时是否加载编码器预训练权重本身不应影响checkpoint 覆盖后的数值，
# 但该开关也参与本脚本的目录名重建，所以必须与训练命名保持一致。
# action='store_true' 的含义：当为参数指定 action = 'store_true' 时，如果在命令行中提供了该标志（例如运行脚本时加上 - -no_pretrain），则 args.no_pretrain 的值会被自动设置为布尔值 True。
# 如果命令行中没有提供该标志，则该参数的值会回退到 default 指定的值（在此代码中为 False）。简而言之，它将一个命令行标志转换为一个布尔开关，无需在标志后面额外赋值。
parser.add_argument('--no_pretrain', action='store_true', default=False,
                    help='retained for training-config compatibility; test loads the full checkpoint')
# 构造模型时 PVT 预训练文件目录；随后完整 checkpoint 会覆盖模型参数。
parser.add_argument('--pretrained_dir', type=str, default=DEFAULT_PVT_DIR,
                    help='path to pretrained encoder dir')
# 监督策略不参与测试前向，却参与 checkpoint 目录名，因此仍需匹配训练命令。
parser.add_argument('--supervision', type=str,
                    default='mutation', help='loss supervision: mutation, deep_supervision or last_layer')
# 显式指定准确的权重文件路径，兼容 best.pth 与动态前 N 文件。
parser.add_argument('--checkpoint', type=str, required=True,
                    help='explicit checkpoint path')
# 当显式传入训练配置文件时，按其中记录的模型参数创建网络，避免测试结构与 checkpoint 不匹配。
parser.add_argument('--train_config', type=str, default='',
                    help='training config.json next to the checkpoint; model settings are loaded from it')

# max_iterations 在这里不控制任何循环，只参与复刻训练目录名。
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
# max_epochs 保留为训练配置兼容参数。
parser.add_argument('--max_epochs', type=int, default=300, help='maximum epoch number to train')
# batch_size 不用于病例 DataLoader（后者固定 1），只参与 checkpoint 路径命名。
parser.add_argument('--batch_size', type=int, default=6,
                    help='batch_size per gpu')
# base_lr 同样只用于重建非默认学习率目录后缀。
parser.add_argument('--base_lr', type=float, default=0.0001, help='segmentation network learning rate')
# 每张切片送入网络前缩放到的正方形尺寸；应与训练输入尺寸一致。
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
# 默认导出 NIfTI 和 PNG，可独立跳过 PNG 或关闭全部图像导出。
export_group = parser.add_mutually_exclusive_group()
export_group.add_argument('--is_savenii', action="store_true", default=True, help='save NIfTI volumes')
export_group.add_argument('--no-save-volumes', dest='is_savenii', action="store_false",
                          help='compute metrics only, without NIfTI or PNG export')
parser.add_argument('--no-save-png', dest='save_png', action="store_false",
                    help='skip slice overlay PNGs and keep NIfTI export enabled')

# 预测保存根目录的初始值；主函数后面会在 is_savenii 分支中重新赋值。
parser.add_argument('--test_save_dir', type=str, default='predictions', help='saving prediction as nii!')
# 1 选择确定性cuDNN设置，0 优先 benchmark 性能。
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
# 固定 Python、NumPy、PyTorch 和 CUDA 随机状态。
parser.add_argument('--seed', type=int, default=2222, help='random seed')
# 解析命令行并生成全局 args。
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--z_spacing', type=float, default=1)
args = parser.parse_args()
from lib.research_261129 import checkpoint_flags, checkpoint_fusion_options
if not args.train_config:
    args.train_config = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), 'config.json')

# 训练入口会在每个实验目录保存完整 config.json；测试时优先读取这些已落盘的真实参数。
# 只覆盖模型结构与推理相关参数，不覆盖测试 checkpoint、测试数据路径或数据集选择。
if args.train_config:
    if not os.path.isfile(args.train_config):
        raise FileNotFoundError('Training config not found: {}'.format(args.train_config))
    with open(args.train_config, 'r', encoding='utf-8') as config_stream:
        training_config = json.load(config_stream)
    args.research_flags = checkpoint_flags(training_config)
    args.pixel_fusion_options = checkpoint_fusion_options(training_config, args.research_flags)
    if training_config.get('dataset', 'Synapse') != 'Synapse':
        raise ValueError('The selected training config is not for Synapse: {}'.format(args.train_config))
    config_keys_to_restore = (
        'num_classes', 'encoder', 'expansion_factor', 'kernel_sizes', 'lgag_ks',
        'activation_mscb', 'no_dw_parallel', 'concatenation', 'no_pretrain',
        'pretrained_dir', 'supervision',
        'max_iterations', 'max_epochs', 'batch_size', 'base_lr', 'img_size', 'seed',
    )
    for config_key in config_keys_to_restore:
        if config_key in training_config:
            option = '--' + config_key
            explicit = any(t == option or t.startswith(option + '=') for t in sys.argv[1:])
            if explicit:
                if config_key in {'num_classes', 'encoder', 'expansion_factor', 'kernel_sizes', 'lgag_ks', 'activation_mscb', 'no_dw_parallel', 'concatenation'} and getattr(args, config_key) != training_config[config_key]:
                    raise ValueError(option + ' conflicts with checkpoint architecture')
                continue
            setattr(args, config_key, training_config[config_key])
    print('[INFO] Restored model/test settings from training config:', args.train_config)

# 若总类别数为 14，则准备 13 个前景类别名称；背景仍隐含为索引 0。
if (args.num_classes == 14):
    # 名称顺序必须与标签整数编号 1..13 一一对应，日志和可视化才不会错位。
    classes = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta',
               'inferior vena cava', 'portal vein and splenic vein', 'pancreas', 'right adrenal gland',
               'left adrenal gland']
# 默认 Synapse 配置是 9 类，因此进入此分支。
else:
    # 8 个名称依次对应标签 1..8；标签 0 背景不单独报告。
   # classes = ['spleen', 'right kidney', 'left kidney','gallbladder',  'pancreas', 'liver', 'stomach', 'aorta']

   #广泛查阅14类——9类的映射变换后 得出的修改  且跟论文、器官大小实际核对过 没有问题  2026-09-13 20:35
    classes = ['aorta', 'gallbladder', 'left kidney', 'right kidney',  'liver', 'pancreas', 'spleen', 'stomach']



# 整个测试集推理函数；test_save_path 控制 NIfTI/PNG 输出位置。
def inference(args, model, test_save_path=None, result_dir=None):
    from utils.confusion_counts import KEYS, sum_counts, format_counts, count_dict
    from research_diagnostics import Report
    research=Report(result_dir,'Synapse',['background']+list(classes)) if result_dir is not None else None
    # args.Dataset 在主函数中被绑定为 Synapse_dataset；test_vol 分支读取完整 3D 病例。
    db_test = args.Dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir, nclass=args.num_classes)
    # 每次只加载一个完整病例，避免额外预取大体积占用 RAM 或共享内存。
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=args.num_workers)
    # 记录病例级迭代总数。
    logging.info("{} test iterations per epoch".format(len(testloader)))
    # eval 模式固定 BatchNorm 统计并关闭 Dropout 随机性。
    model.eval()
    # 第一次加 NumPy 数组后，metric_list 会成为 [8,4]：8 类 x 4 指标。
    metric_list = 0.0
    rows, case_means = [], []
    # 统计现有 Synapse 测试函数的病例级端到端耗时，并由 test_single_volume
    # 内部累计每张切片的实际模型 forward 时间；不改变预测或指标计算。
    benchmark = getattr(args, "benchmark", None)
    if benchmark is not None:
        benchmark.case_timings = []
    # 逐病例显示测试进度。
    for i_batch, sampled_batch in enumerate(tqdm(testloader)):
        # image/label 通常 [1,D,H,W]；case_name 从 batch 的单元素字符串列表取出。
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        logging.info("SYNAPSE_CASE_START idx=%d case=%s image_shape=%s",
                     i_batch, case_name, tuple(image.shape))
        # test_single_volume 内部逐切片推理，返回 8 行，每行是 (Dice,HD95,Jaccard,ASD)。
        # 网络四个输出中只取 P[-1]；softmax 将 9 通道 logits 变概率，argmax 选像素类别。
        synchronize(next(model.parameters()).device)
        end_to_end_start = time.perf_counter()
        prediction_before = benchmark.prediction_seconds if benchmark is not None else 0.0
        confusion = []
        metric_i = test_single_volume(image, label, model, classes=args.num_classes,
                                      patch_size=[args.img_size, args.img_size],
                                      # z_spacing=1 用于保存体数据间距；class_names 用于叠加图图例和日志语义。
                                      test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing, class_names=classes,
                                      benchmark=benchmark, save_png=args.save_png, confusion_out=confusion, research_report=research)
        # 把当前 [8,4] 指标矩阵加到跨病例累计值。
        metric_list += np.array(metric_i)
        case_means.append((case_name, np.mean(metric_i, axis=0).tolist()))
        for label_id, values in enumerate(metric_i, 1):
            rows.append((case_name, label_id, classes[label_id-1], *map(float, values), *confusion[label_id-1]))
        if benchmark is not None:
            synchronize(next(model.parameters()).device)
            case_seconds = time.perf_counter() - end_to_end_start
            benchmark.samples += 1
            benchmark.end_to_end_seconds += case_seconds
            timing = {"case": case_name,
                      "prediction_seconds": benchmark.prediction_seconds - prediction_before,
                      "evaluation_seconds": case_seconds}
            benchmark.case_timings.append(timing)
            logging.info("SYNAPSE_CASE_TIMING case=%s prediction_seconds=%.4f evaluation_seconds=%.4f",
                         case_name, timing["prediction_seconds"], case_seconds)
    if len(case_means) != 12 or len({case for case, _ in case_means}) != 12 or len(rows) != 12*(args.num_classes-1):
        raise RuntimeError("Incomplete Synapse test: expected all 12 unique cases and every foreground class")
    metric_list = metric_list / len(db_test)
    overall = np.mean(metric_list, axis=0)
    fmt = lambda v: "dice={:.6f} hd95={:.6f} iou={:.6f} assd={:.6f}".format(*v)
    report = ["========== SYNAPSE TEST METRICS REPORT ==========", "Dice/IoU are fractions; distances in voxel-grid units.", "PART 1: PER CASE MEAN"]
    report.extend("CASE_MEAN case={} {} {}".format(case, fmt(values), format_counts(sum_counts([row[-4:] for row in rows if row[0] == case]))) for case, values in case_means)
    report.append("PART 2: PER CASE PER ORGAN")
    report.extend("CASE_ORGAN case={} class_id={} organ={} {} {}".format(case, label_id, organ, fmt(values[:4]), format_counts(values[4:])) for case,label_id,organ,*values in rows)
    report.append("PART 3: PER ORGAN MEAN")
    report.extend("ORGAN_MEAN class_id={} organ={} {} {}".format(i,organ,fmt(values),format_counts(sum_counts([row[-4:] for row in rows if row[1] == i]))) for i,(organ,values) in enumerate(zip(classes,metric_list),1))
    report.extend(["PART 4: OVERALL MEAN", "OVERALL_MEAN " + fmt(overall) + " " + format_counts(sum_counts([row[-4:] for row in rows])),
                   "Testing performance in best val model: mean_dice : %f mean_hd95 : %f, mean_jacard : %f mean_asd : %f" % tuple(overall),
                   "========== END SYNAPSE TEST METRICS REPORT =========="])
    # Store raw numerical results even when no NIfTI/PNG export was requested.
    if result_dir is not None:
        names = ("dice", "hd95_grid", "iou", "assd_grid")
        with open(os.path.join(result_dir, "case_metrics.csv"), "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case","class_id","organ",*names,*KEYS))
            writer.writerows(rows)
        with open(os.path.join(result_dir, "test_summary.json"), "w", encoding="utf-8") as stream:
            json.dump({"cases": len(case_means), "distance_unit": "voxel_grid",
                       "overall": dict(zip(names,overall.tolist())),
                       "overall_confusion": count_dict(sum_counts([row[-4:] for row in rows])),
                       "per_case_confusion": {case: count_dict(sum_counts([row[-4:] for row in rows if row[0] == case])) for case,_ in case_means},
                       "per_organ_confusion": {organ: count_dict(sum_counts([row[-4:] for row in rows if row[2] == organ])) for organ in classes},
                       "per_case": {case:dict(zip(names,values)) for case,values in case_means},
                       "per_organ": {organ:dict(zip(names,values.tolist())) for organ,values in zip(classes,metric_list)},
                       "per_case_organ": [dict(case=case,class_id=i,organ=organ,**dict(zip(names,values[:4])), **count_dict(values[4:])) for case,i,organ,*values in rows]},
                      stream, ensure_ascii=False, indent=2, allow_nan=False)
    logging.info("\n%s", "\n".join(report))
    # 函数只返回状态字符串，真正数值保存在日志中。
    if research is not None:research.finish()
    return "Testing Finished!"


# 仅直接运行本文件时执行测试；import 时只定义参数、类别表和函数。
if __name__ == "__main__":
    if args.is_savenii and args.save_png:
        check_synapse_png(classes)

    # 非确定性模式允许 cuDNN 搜索较快算法。
    if not args.deterministic:
        # benchmark=True 对固定输入尺寸可能提速。
        cudnn.benchmark = True
        # 允许非确定性实现。
        cudnn.deterministic = False
    # 默认 deterministic=1，进入可复现性优先分支。
    else:
        # 关闭运行时算法基准搜索。
        cudnn.benchmark = False
        # 要求使用确定性 cuDNN 算法；跨版本/硬件仍未必逐位一致。
        cudnn.deterministic = True
    # 固定 Python 随机数。
    random.seed(args.seed)
    # 固定 NumPy 随机数。
    np.random.seed(args.seed)
    # 固定 PyTorch CPU 随机数。
    torch.manual_seed(args.seed)
    # 固定当前 CUDA 设备随机数。
    torch.cuda.manual_seed(args.seed)

    # 数据集配置表把名称映射到类、路径、类别数和体素间距。
    dataset_config = {
        # 当前只注册 Synapse。
        'Synapse': {
            # 保存 Dataset 类本身，稍后赋给 args.Dataset 再实例化。
            'Dataset': Synapse_dataset,
            # 完整体数据根目录。
            'volume_path': args.volume_path,
            # test_vol.txt 所在目录。
            'list_dir': args.list_dir,
            # 总类别数，含背景。
            'num_classes': args.num_classes,
            # z方向间距配置；当前 inference 调用仍直接传 z_spacing=1。
            'z_spacing': args.z_spacing,
            # 结束 Synapse 子配置。
        },
        # 结束配置表。
    }
    # 读取命令行选择的数据集键。
    dataset_name = args.dataset
    # 把配置表中的类别数回填给下游函数。
    args.num_classes = dataset_config[dataset_name]['num_classes']
    # 回填完整体路径。
    args.volume_path = dataset_config[dataset_name]['volume_path']
    # 动态挂载 Dataset 类；inference 中通过 args.Dataset(...) 构造实例。
    args.Dataset = dataset_config[dataset_name]['Dataset']
    # 回填列表目录。
    args.list_dir = dataset_config[dataset_name]['list_dir']
    # 动态增加 z_spacing 属性。
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    # 按与 checkpoint 一致的结构构造空模型；num_classes=9 决定四个分割头通道数。
    model = EMCADNet(num_classes=args.num_classes, kernel_sizes=args.kernel_sizes,
                     expansion_factor=args.expansion_factor, dw_parallel=not args.no_dw_parallel,
                     add=not args.concatenation, lgag_ks=args.lgag_ks, activation=args.activation_mscb,
                     encoder=args.encoder, pretrain=False, pretrained_dir=args.pretrained_dir, research_flags=args.research_flags, pixel_fusion_options=args.pixel_fusion_options)
    # 把模型移到默认 GPU；本测试入口没有 CPU 回退。
    model.cuda()

    # 只加载显式指定的候选权重，不从文件名猜测其他权重。
    snapshot = args.checkpoint
    # 打印解析出的 checkpoint 路径，便于发现参数命名不匹配。
    print(">>>>>>checkpoint路径：", snapshot)
    # 显式指定的候选文件必须精确存在；禁止静默改名回退到另一份权重。
    snapshot = os.path.abspath(snapshot)
    if not os.path.isfile(snapshot):
        raise FileNotFoundError('Synapse checkpoint not found: {}'.format(snapshot))
    # torch.load 读取 state_dict，load_state_dict 默认 strict=True；没有 map_location，要求当前 CUDA 环境兼容。
    state_dict = without_profiling_stats(torch.load(snapshot, map_location='cpu'), model.state_dict().keys())
    if state_dict and all(key.startswith("module.") for key in state_dict):
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state_dict, "module.")
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    # 用实际加载的文件名标识该次测试，多个候选权重不会混淆。
    snapshot_name = os.path.basename(snapshot)

    # 测试日志和预测均写到 checkpoint 同级的独立运行子目录。
    output_dir, _ = prepare_test_output(
        snapshot, "Synapse_test",
        args.test_save_dir if args.test_save_dir != "predictions" else None,
    )
    with open(os.path.join(output_dir, "checkpoint_source.json"), "w", encoding="utf-8") as stream:
        json.dump({"checkpoint": snapshot, "checkpoint_filename": snapshot_name,
                   "train_config": os.path.abspath(args.train_config) if args.train_config else "",
                   "volume_path": os.path.abspath(args.volume_path),
                   "list_dir": os.path.abspath(args.list_dir)},
                  stream, ensure_ascii=False, indent=2)
    log_folder = output_dir
    # 递归创建日志目录，存在时不报错。
    os.makedirs(log_folder, exist_ok=True)
    # 本次测试使用独立日志文件。
    logging.basicConfig(filename=os.path.join(log_folder, "test.log"), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # 同时把日志输出到控制台。
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # 记录完整测试参数。
    logging.info(str(args))
    # 记录 checkpoint 目录短名。
    logging.info(snapshot_name)

    if args.is_savenii:
        # 预测结果保存在本次运行目录内。
        args.test_save_dir = os.path.join(output_dir, "predictions")
        # 传给逐病例推理函数的实际预测目录。
        test_save_path = args.test_save_dir
        # 创建输出目录；test_single_volume 会在其中写 PNG 和 NIfTI 文件。
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    # 启动整测试集推理；返回的状态字符串未被接收，最终结果查看日志与输出文件。
    # 记录环境并把 benchmark 对象挂到 args，保持原 inference 调用接口不变。
    args.benchmark = InferenceBenchmark()
    reset_peak_memory(next(model.parameters()).device)
    benchmark_env = log_environment(logging, next(model.parameters()).device)
    with run_phase("test", args.dataset, split="test_vol", model=model):
        _, total_test_seconds = timed_call(
            lambda: inference(args, model, test_save_path, result_dir=output_dir),
            next(model.parameters()).device,
        )
    logging.info("SYNAPSE_TEST_TOTAL elapsed_seconds=%.4f checkpoint=%s",
                 total_test_seconds, snapshot)
    evaluation_peak_memory = peak_memory_mb(next(model.parameters()).device)
    benchmark_input = args.benchmark.first_forward_input
    if benchmark_input is not None:
        with run_phase("benchmark", args.dataset, split="test_vol"):
            args.benchmark.repeated_forward = benchmark_repeated_forward(
                lambda: model(benchmark_input), benchmark_input.device,
                benchmark_input.shape)
    benchmark_result = args.benchmark.result(
        device=next(model.parameters()).device,
        warmup=0,
        repetitions=1,
        batch_size=1,
        input_size=args.img_size,
        precision="float32",
    )
    benchmark_result["environment"] = benchmark_env
    benchmark_result["case_timings"] = args.benchmark.case_timings
    benchmark_result.update(evaluation_peak_memory)
    benchmark_result["measurement_policy"]["memory"] = (
        "peak torch.cuda allocated/reserved during the actual evaluation pass, before repeated forward benchmark"
    )
    benchmark_result["measurement_policy"]["end_to_end"] = (
        "per-case evaluation from loaded volume to completed prediction export and Dice/HD95/IoU/ASD; "
        "excludes DataLoader wait and model loading"
    )
    benchmark_result["measurement_policy"]["prediction"] = (
        "per-volume sum of slice preprocessing, model forward, mask decoding and reconstruction; "
        "excludes visualization, ground-truth metrics, file export and DataLoader wait"
    )
    benchmark_result["total_test_seconds"] = round(total_test_seconds, 4)
    benchmark_result["measurement_policy"]["total_test"] = (
        "one complete test-set pass, including case loading, inference, metric calculation "
        "and requested prediction export; excludes model construction and checkpoint loading"
    )
    forward_benchmark = benchmark_result["repeated_model_forward"]
    logging.info("SYNAPSE_PREDICTION mean_ms_per_volume=%s volumes=%d",
                 benchmark_result["prediction_time_ms_per_sample"],
                 benchmark_result["predicted_samples"])
    if forward_benchmark is not None:
        logging.info(
            "SYNAPSE_MODEL_FORWARD mean_ms=%.4f median_ms=%.4f p95_ms=%.4f "
            "std_ms=%.4f warmup=%d repetitions=%d input_shape=%s",
            forward_benchmark["mean_ms"], forward_benchmark["median_ms"],
            forward_benchmark["p95_ms"], forward_benchmark["std_ms"],
            forward_benchmark["warmup_iterations"],
            forward_benchmark["timed_repetitions"], forward_benchmark["input_shape"],
        )
    log_json(logging, "BENCHMARK_INFERENCE", benchmark_result)
    with open(os.path.join(output_dir, "benchmark_summary.json"), "w", encoding="utf-8") as stream:
        json.dump(benchmark_result, stream, ensure_ascii=False, indent=2)
