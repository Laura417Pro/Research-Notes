import os
import torch
import sys
sys.path.append(os.getcwd())
import time
from datetime import datetime
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from dataset.dataset import PUDataset_self, PUDataset_test
from models.diffusion import *
from models.rin import Denoiser_backbone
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


def random_transform(bs, device):
    # Random rotation matrix (using axis-angle)
    axis = torch.randn(bs, 3, device=device)
    axis = axis / (axis.norm(dim=1, keepdim=True) + 1e-8)
    angle = torch.rand(bs, 1, device=device) * 2 * torch.pi
    K = torch.zeros(bs, 3, 3, device=device)

    K[:, 0, 1] = -axis[:, 2]
    K[:, 0, 2] = axis[:, 1]
    K[:, 1, 0] = axis[:, 2]
    K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]
    K[:, 2, 1] = axis[:, 0]

    I = torch.eye(3, device=device).unsqueeze(0).repeat(bs, 1, 1)
    R = I + torch.sin(angle).unsqueeze(-1) * K + (1 - torch.cos(angle)).unsqueeze(-1) * torch.bmm(K, K)

    # Random scale and shift
    scale = torch.rand(bs, 1, 1, device=device) * 0.5 + 0.75  # scale in [0.75, 1.25]
    shift = torch.randn(bs, 3, 1, device=device) * 0.1         # small translation

    return R, scale, shift


def random_shuffle_points(x):
    bs, _, N = x.shape
    device = x.device

    # Generate random permutation indices
    perms = torch.stack([torch.randperm(N, device=device) for _ in range(bs)])  # (bs, N)
    perms_exp = perms.unsqueeze(1).expand(-1, 3, -1)  # (bs, 3, N)

    x_shuffled = torch.gather(x, dim=2, index=perms_exp)

    return x_shuffled, perms

def invert_permutation(perms):
    # perms: (bs, N)
    bs, N = perms.shape
    inv_perms = torch.zeros_like(perms)
    for b in range(bs):
        inv_perms[b, perms[b]] = torch.arange(N, device=perms.device)
    return inv_perms

def unshuffle_points(x_shuffled, perms):
    # x_shuffled: (bs, dim, N)
    inv_perms = invert_permutation(perms)  # (bs, N)
    inv_perms_exp = inv_perms.unsqueeze(1).expand(-1, x_shuffled.shape[1], -1)  # (bs, 3, N)
    x_restored = torch.gather(x_shuffled, dim=2, index=inv_perms_exp)
    return x_restored


def train(args):
    set_seed(args.seed)
    start = time.time()

    # load training data
    train_dataset = PUDataset_self(args)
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
    # model = PUFM(args)
    model = Denoiser_backbone(num_x=1024, z_dim=512, k=16)
    model = model.cuda()
    if args.pretrained_path is not None:
        # model.load_state_dict(torch.load(args.pretrained_path), strict=False)
        ckpt = torch.load(args.pretrained_path)
        state_dict = ckpt['state_dict']
        new_state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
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
        epoch_extra_loss = 0.0
        model.train()

        for i, (input_random, gt_pts) in enumerate(train_loader):
            # (b, n, 3) -> (b, 3, n)
            # input_random 是稀疏输入，gt_pts 是训练数据提供的正确密集点。
            # rearrange 把 [组, 点, 坐标] 改排成 [组, 坐标, 点]，float 转小数，cuda 放上 GPU。
            input_random = rearrange(input_random, 'b n c -> b c n').contiguous().float().cuda()
            gt_pts = rearrange(gt_pts, 'b n c -> b c n').contiguous().float().cuda()
            # bs 是组数，n 是每组真值点数。midpoint_interpolate 先在稀疏点之间补出中点，记为 mid_pts。
            # t 是每组这次选到的进度。抽完随机数再做余弦换算，alpha 加两维，方便给整组点用同一个进度。
            bs = gt_pts.shape[0]
            n = gt_pts.shape[2]
            # 4x sampling
            mid_pts = midpoint_interpolate(args, input_random)
            # cosine sampling
            t = torch.rand(size=(bs, )).cuda() 
            t = 1 - torch.cos(t * math.pi / 2) # best cosine annealing
            alpha = t[:, None, None]
            #================ generate query points =================
            # x_0 是移动起点。给 mid_pts 的每个坐标加一个随机小扰动，0.02 控制扰动的大小。
            x_0 = mid_pts + 0.02 * torch.randn_like(mid_pts)
            # EMD align
            # EMD 给每个起点配一个真值点，尽量让一整组的配对距离小一些。align_idxs 存真值点编号。
            # detach 让这张编号表不参与求导，long 转整数，unsqueeze 和 expand 把同一编号用于 x、y、z。
            # gather 沿最后一维按编号取点，比如用 [2,0,1] 从 [A,B,C] 取出 [C,A,B]。x_1 就是排好的终点。
            align_idxs = emd_align(x_0, gt_pts)
            align_idxs = align_idxs.detach().long()
            align_idxs = align_idxs.unsqueeze(1).expand(-1, 3, -1)
            x_1 = torch.gather(gt_pts, -1, align_idxs)
            # linear interpolation
            # x_t 是走到进度 alpha 时的坐标。起点 2、终点 6、进度 0.25 时，
            # 0.25*6 + 0.75*2 = 3，所以把 3 这个中途位置交给模型。
            x_t = alpha * x_1 + (1 - alpha) * x_0
            #============= model output =================
            # self_cond 是额外传入的参考点信息，这里留空。self_latents 是上一次前向算出的内部特征。
            # 先都设成 None，表示这次刚开始，还没有额外参考。
            self_cond = None
            self_latents = None
            # random.random() 抽一个 0 到 1 的数。小于 0.9 的时候先让模型试算一次，大约十次里九次。
            # no_grad 表示试算不用记录求导过程。model_output 是试算的预测，下面只用试算得到的 self_latents。
            # detach 把试算的内部特征和求导过程分开。跳过试算时，self_latents 仍是 None。
            if random.random() < 0.9:
                with torch.no_grad():
                    model_output, self_latents = model(x_t, t, self_cond, self_latents)
                    self_latents = self_latents.detach()

            # 正式预测得到 pred_delta，也就是每个坐标的移动速度。下划线 _ 接住这次返回的内部特征，
            # 这个位置的结果在后面的损失中用不到。
            pred_delta, _ = model(x_t, t, self_cond, self_latents)
            #============= MSE loss ================
            # 正确速度是 x_1-x_0，例如从 2 到 6，总进度为 1，正确速度是 4。
            # 预测 3 时，误差为 3-4=-1，平方是 1。sum 把所有组、点、坐标上的平方误差加总。
            p2p_loss = torch.sum((pred_delta - (x_1 - x_0))**2) # best one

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
            if (i+1) % args.print_rate == 0:
                logger.info("epoch: %d/%d, iters: %d/%d, loss: %f, p2p_loss: %f" %
                      (epoch + 1, args.epochs, i + 1, len(train_loader), 
                       epoch_loss / (i+1), epoch_p2p_loss / (i+1)))

        # log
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
                # #=============================== process as patch ================================
                pcd_pts_num = mid_pts.shape[-1]
                # 1024
                patch_pts_num = args.num_points * 4
                # extract patch
                sample_num = int(pcd_pts_num / patch_pts_num * args.patch_rate)
                seed = FPS(mid_pts, sample_num)
                # (b*fps_pts_num, 3, patch_pts_num)
                patches = extract_knn_patch(patch_pts_num, mid_pts, seed)
                patches, centroid, furthest_distance = normalize_point_cloud(patches)
                updated_patch = patches.clone()
                bs = patches.shape[0]
                n = gt_pts.shape[1]
                steps = 5
                latent_z = None
                self_cond = None
                with torch.no_grad():
                    for t in tqdm(range(steps), "sampling loop"):
                        alpha = t / steps * torch.ones(bs, device="cuda")
                        pred, latent_z = model(updated_patch, alpha, self_cond, latent_z)
                        updated_patch = updated_patch + (1 / steps) * pred
                updated_patch = updated_patch.clamp(-1, 1)
                updated_patch = centroid + updated_patch * furthest_distance
                updated_pcd = rearrange(updated_patch, 'b c n -> c (b n)').contiguous()
                # post process: (1, 3, n)
                output_pts_num = mid_pts.shape[-1]
                updated_pcd = FPS(updated_pcd.unsqueeze(0), output_pts_num)
                # CD evaluation
                dist1, dist2, _,_ = cd_module(updated_pcd.permute(0, 2, 1), gt_pts)
                dist = (dist1 + dist2) / 2.0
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
        if __name__ == "__main__":
            metrics = {"loss": epoch_loss / len(train_loader)}
            if (epoch + 1) % args.save_rate == 0:
                metrics["test CD"] = test_loss
            monitor.update(epoch + 1, **metrics)


def parse_train_args():
    parser = argparse.ArgumentParser(description='Training Arguments')

    parser.add_argument('--dataset', default='pu1k', type=str, help='pu1k or pugan')
    parser.add_argument('--h5_file_path', default="/data/point_cloud/PU1K/pu1k_pc_all_8192.h5", type=str, help='the path of train dataset')
    parser.add_argument('--optim', default='adam', type=str, help='optimizer, adam or sgd')
    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate, pretrain 1e-4, distill 2e-5')
    parser.add_argument('--global_sigma', default=1.5, type=float, help='global sampling rate')
    parser.add_argument('--grad_lambda', default=0.1, type=float, help='gradient weights')
    parser.add_argument('--epochs', default=500, type=int, help='training epochs')
    parser.add_argument('--batch_size', default=32, type=int, help='batch size')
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

    from cloudlab_run import Run
    with Run('S1', model_args) as monitor:
        train(model_args)
