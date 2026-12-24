import os
import torch
import sys
sys.path.append(os.getcwd())
import time
from datetime import datetime
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from dataset.dataset import PUDataset, PUDataset_test
from models.diffusion import *
# from models.diffusion_v2 import *
from args.pufm_args import parse_pc_args
from args.utils import str2bool
from models.utils import *
from torch.cuda.amp import autocast, GradScaler
import copy
import argparse
from einops import rearrange, reduce
from tqdm import tqdm
import torch.distributions as dist
from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
cd_module = chamfer_3DDist()
from emd_assignment import emd_module


def get_alignment_clean(aligner):
    @torch.no_grad()
    def align(noisy, clean):
        noisy = noisy.clone().transpose(1, 2).contiguous()
        clean = clean.clone().transpose(1, 2).contiguous()
        dis, alignment = aligner(noisy, clean, 0.01, 100)
        return alignment.detach()

    return align


def train(args):
    set_seed(args.seed)
    start = time.time()

    # load training data
    train_dataset = PUDataset(args)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                   shuffle=True,
                                                   batch_size=args.batch_size,
                                                   num_workers=args.num_workers)
    # load testing data
    test_dataset = PUDataset_test(args)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                                   shuffle=False,
                                                   batch_size=1, # args.batch_size
                                                   num_workers=args.num_workers)

    # set up folders for checkpoints and logs
    str_time = datetime.now().isoformat()
    output_dir = os.path.join(args.out_path, str_time)
    ckpt_dir = os.path.join(output_dir, 'ckpt')
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    log_dir = os.path.join(output_dir, 'log')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    writer = SummaryWriter(log_dir)
    logger = get_logger('train', log_dir)
    logger.info('Experiment ID: %s' % (str_time))

    # create model 
    logger.info('========== Build Model ==========')
    model = PUFM_w_attn(args)
    model = model.cuda()
    if args.pretrained_path is not None:
        model.load_state_dict(torch.load(args.pretrained_path), strict=False)
        print('================ successfully load pretrained model=====================')
    # get the parameter size
    para_num = sum([p.numel() for p in model.parameters()])
    logger.info("=== The number of parameters in model: {:.4f} K === ".format(float(para_num / 1e3)))
    # log
    logger.info(args)
    logger.info(repr(model))
    # optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler()

    # alignment
    aligner = emd_module.emdModule()
    emd_align = get_alignment_clean(aligner)

    ema = EMA(0.995)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    best_valid_loss = np.Inf
    # train
    logger.info('========== Begin Training ==========')
    for epoch in range(args.epochs):
        logger.info('********* Epoch %d *********' % (epoch + 1))
        # epoch loss
        epoch_p2p_loss = 0.0
        epoch_loss = 0.0
        model.train()

        for i, (input_pts, gt_pts, radius, input_random) in enumerate(train_loader):
            # (b, n, 3) -> (b, 3, n)
            input_pts = rearrange(input_pts, 'b n c -> b c n').contiguous().float().cuda()
            input_random = rearrange(input_random, 'b n c -> b c n').contiguous().float().cuda()
            gt_pts = rearrange(gt_pts, 'b n c -> b c n').contiguous().float().cuda()
            # query points
            mid_pts = midpoint_interpolate(args, input_random)
            # random sampling
            bs = gt_pts.shape[0]
            # bs是这次一起处理的点云组数。比如bs=2,torch.rand就抽两个0~1之间的随机数，每组点云分到一个数字，放在t中，表示从起点走到终点的进度
            #cuda()把这些数字放在GPU中，供后面的计算使用
            t = torch.rand(size=(bs, )).cuda() 
            #接下来把刚刚分到的t换算一遍，也就是乘以二分之派后再算余弦值
            t = 1 - torch.cos(t * math.pi / 2) 
            #：表示把t里的数字全部取出来，两个None给它加两个维度
            alpha = t[:, None, None]
            #================ generate query points =================
            #mid_pts是前面算出来的中间点，torch.randn_like给mid_pts的每个坐标生成一个随机数，有正有负，乘以0.01缩小
            #再加到原坐标上。把加过随机扰动的整批点存到noise_pts，作为起点。
            noise_pts = mid_pts + 0.01 * torch.randn_like(mid_pts)
            # EMD align；gt_pts是正确点云。emd_align把起点和正确点云一一配对，并且让整组点需要移动的距离小
            #align_idxs存到的是配到的点的编号。比如结果是[2,0,1]就表示，第一个起点配真值2号点，第2个配真值0号点
            #第3个配真值1号点
            align_idxs = emd_align(noise_pts, gt_pts)
            #.detach把这个编号表从训练的求导过程分开，后面可以直接按照编号取点。.long把编号转化成Pytorch用来索引的整数类型。
            align_idxs = align_idxs.detach().long()
            #unsqueeze在中间加一维，expand让同一份编号表能分别用于x,y,z三排坐标。两个-1表示组数和点数保持原样
            #比如匹配到2号点，就一起取2号点的x,y,z值
            align_idxs = align_idxs.unsqueeze(1).expand(-1, 3, -1)
            #torch.gather按编号表来取东西，如果原来的真值点按 [A, B, C] 排列，编号表是 [2, 0, 1]，取出来就变成 [C, A, B]。
            #取好的顺序存回 gt_pts，现在每个起点都能和它的终点按顺序对上了
            gt_pts = torch.gather(gt_pts, -1, align_idxs)
            # 算点走到一半的时候在哪个位置
            query_pts = alpha * gt_pts + (1 - alpha) * noise_pts
            #============= model output =================
            #让这个模型做一次预测
            pred_pts = model(query_pts, mid_pts, t)
            #============= MSE loss ================
            #计算他们正确的点和预测的点的插值的损失
            p2p_loss = torch.sum((pred_pts - (gt_pts - noise_pts))**2) # best one
            loss = p2p_loss

            epoch_loss += loss.item()
            epoch_p2p_loss += p2p_loss.item()

            # update parameters
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.step_ema(ema_model, model)

            # log
            writer.add_scalar('train/loss', loss, i)
            writer.add_scalar('train/p2p_loss', p2p_loss, i)
            writer.flush()
            if (epoch == 0 and i == 0) or (i+1) % args.print_rate == 0:
                logger.info("epoch: %d/%d, iters: %d/%d, loss: %f, p2p_loss: %f" %
                      (epoch + 1, args.epochs, i + 1, len(train_loader), 
                       epoch_loss / (i+1), epoch_p2p_loss / (i+1)))

        # log
        if epoch+1 == args.epochs:
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "final-epoch-500.pth"))
        interval = time.time() - start
        logger.info("epoch: %d/%d, avg loss: %f, time: %d mins %.1f secs" %
          (epoch + 1, args.epochs, 
           epoch_loss / len(train_loader),
           interval / 60, interval % 60))

        # testing
        if (epoch + 1) % args.save_rate == 0:
            count = 0
            test_loss = 0
            model.eval()
            for i, (input_pts, gt_pts) in enumerate(test_loader):
                input_pts = rearrange(input_pts, 'b n c -> b c n').contiguous().float().cuda()
                gt_pts = gt_pts.float().cuda()
                mid_pts = midpoint_interpolate(args, input_pts)
                # #=============================== process as whole ================================
                patches, centroid, furthest_distance = normalize_point_cloud(mid_pts)
                updated_patch = patches.clone()
                bs = patches.shape[0]
                n = gt_pts.shape[1]
                steps = 5
                with torch.no_grad():
                    for t in tqdm(range(steps), "sampling loop"):
                        alpha = t / steps * torch.ones(bs, device="cuda")
                        pred = model(updated_patch, patches, alpha)
                        updated_patch = updated_patch + (1 / steps) * pred
                updated_patch = updated_patch.clamp(-1, 1)
                updated_patch = centroid + updated_patch * furthest_distance
                # CD evaluation
                #计算CD，并且在效果好的时候保存权重
                cd_p, dist, _,_ = cd_module(updated_patch.permute(0, 2, 1), gt_pts)
                dist = (cd_p + dist) / 2.0
                cd = dist.mean().detach().cpu().item()
                test_loss += cd
                count += 1
            test_loss = test_loss / count
            writer.add_scalar('test/loss', test_loss, epoch)
            logger.info("TEST epoch: %d/%d, avg loss: %.5E" %
                        (epoch + 1, args.epochs, 
                         test_loss))
        # save checkpoint
        if (epoch + 1) % args.save_rate == 0:
            if test_loss < best_valid_loss:
                model_name = 'ckpt-epoch-%d.pth' % (epoch+1)
                ema_model_name = 'ema-ckpt-epoch-%d.pth' % (epoch+1)
                model_path = os.path.join(ckpt_dir, model_name)
                ema_model_path = os.path.join(ckpt_dir, ema_model_name)
                torch.save(model.state_dict(), model_path)
                # torch.save(ema_model.state_dict(), ema_model_path)
                best_valid_loss = test_loss


def parse_train_args():
    parser = argparse.ArgumentParser(description='Training Arguments')

    parser.add_argument('--dataset', default='pu1k', type=str, help='pu1k or pugan')
    parser.add_argument('--optim', default='adam', type=str, help='optimizer, adam or sgd')
    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--global_sigma', default=1.5, type=float, help='global sampling rate')
    parser.add_argument('--grad_lambda', default=0.1, type=float, help='gradient weights')
    parser.add_argument('--epochs', default=500, type=int, help='training epochs')
    parser.add_argument('--batch_size', default=128, type=int, help='batch size')
    parser.add_argument('--print_rate', default=50, type=int, help='loss print frequency in each epoch')
    parser.add_argument('--save_rate', default=1, type=int, help='model save frequency')
    parser.add_argument('--out_path', default='./output', type=str, help='the checkpoint and log save path')
    parser.add_argument('--pretrained_path', default=None, type=str, help='the pretrained path')

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    train_args = parse_train_args()
    assert train_args.dataset in ['pu1k', 'pugan']

    model_args = parse_pc_args()

    reset_model_args(train_args, model_args)

    model_args.up_rate = 4
    model_args.h5_file_path = "/home/USER/Project/dataset/PU1K/train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5"
    model_args.out_path = os.path.abspath("../output")
    assert model_args.pretrained_path is None and model_args.epochs == 500 and model_args.batch_size == 128
    train(model_args)
