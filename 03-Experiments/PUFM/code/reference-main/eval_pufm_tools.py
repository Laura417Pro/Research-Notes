import torch
import numpy as np
from glob import glob
import os
import open3d
from models.utils import *
from models.diffusion import *
from einops import rearrange
from time import time
from args.pufm_args import parse_pc_args
from args.utils import str2bool
from tqdm import tqdm
import argparse
import plyfile
from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
cd_module = chamfer_3DDist()


def numpy_to_pc(points):
    pc = open3d.geometry.PointCloud()
    points = open3d.utility.Vector3dVector(points)
    pc.points = points
    return pc

def save_ply(points, filename, colors=None, normals=None):
    vertex = np.core.records.fromarrays(points.transpose(
        1, 0), names='x, y, z', formats='f4, f4, f4')
    num_vertex = len(vertex)
    desc = vertex.dtype.descr

    if normals is not None:
        vertex_normal = np.core.records.fromarrays(
            normals.transpose(1, 0), names='nx, ny, nz', formats='f4, f4, f4')
        assert len(vertex_normal) == num_vertex
        desc = desc + vertex_normal.dtype.descr

    if colors is not None:
        assert len(colors) == num_vertex
        if colors.max() <= 1:
            colors = colors * 255
        if colors.shape[1] == 4:
            vertex_color = np.core.records.fromarrays(colors.transpose(
                1, 0), names='red, green, blue, alpha', formats='u1, u1, u1, u1')
        else:
            vertex_color = np.core.records.fromarrays(colors.transpose(
                1, 0), names='red, green, blue', formats='u1, u1, u1')
        desc = desc + vertex_color.dtype.descr

    vertex_all = np.empty(num_vertex, dtype=desc)

    for prop in vertex.dtype.names:
        vertex_all[prop] = vertex[prop]

    if normals is not None:
        for prop in vertex_normal.dtype.names:
            vertex_all[prop] = vertex_normal[prop]

    if colors is not None:
        for prop in vertex_color.dtype.names:
            vertex_all[prop] = vertex_color[prop]

    ply = plyfile.PlyData(
        [plyfile.PlyElement.describe(vertex_all, 'vertex')], text=False)
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename))
    ply.write(filename)


def pcd_update(args, model, interpolated_pcd):
    # interpolated_pcd: (b, 3, n)
    # args 是设置，model 是已经训练好的模型，interpolated_pcd 是插值后的点云。
    # shape[-1] 取最后一维，也就是整份插值点云有多少个点。
    pcd_pts_num = interpolated_pcd.shape[-1]
    # 1024
    # patch_pts_num 是一个小点块的点数。比如 args.num_points 是 256，这里就是 1024。
    patch_pts_num = args.num_points * 4
    # extract patch
    # sample_num 是要选多少个点块中心。先用总点数除以每块点数，再乘 patch_rate。
    # 例如 4096 / 1024 * 3 = 12，就选 12 个中心，多个点块可以覆盖同一区域。
    sample_num = int(pcd_pts_num / patch_pts_num * args.patch_rate)
    # FPS: (b, 3, fps_pts_num), ensure seeds have a good coverage
    # FPS 尽量选分得开的点作为中心，存进 seed。
    # extract_knn_patch 给每个中心找最近的 patch_pts_num 个点，组成 patches。
    seed = FPS(interpolated_pcd, sample_num)
    # (b*fps_pts_num, 3, patch_pts_num)
    patches = extract_knn_patch(patch_pts_num, interpolated_pcd, seed)

    # normalize each patch
    # 每块先减去自己的中心，再除以本块最远点到中心的距离，统一坐标尺度。
    # centroid 是减掉的中心，furthest_distance 是除掉的距离，最后要用它们把坐标换回来。
    patches, centroid, furthest_distance = normalize_point_cloud(patches)
    # fix the parameters of model while updating the patches
    # param 是模型里的参数。requires_grad=False 让这里推理时不给这些参数计算梯度。
    for param in model.parameters():
        param.requires_grad = False

    # clone 复制出一份点块。原来的 patches 留着，updated_patch 记录每次移动后的坐标。
    # bs 是小点块的总数。steps=5 表示接下来把整段进度平分成 5 步。
    updated_patch = patches.clone() 
    bs = patches.shape[0]
    steps = 5
    with torch.no_grad():
        for t in tqdm(range(steps), "sampling loop"):
            # 1st order sampling
            # t 从 0 数到 4，是循环编号。t 除以 5 得到当前进度，例如 t=2 时进度是 0.4。
            # torch.ones 给每个点块准备一个 1，乘进度后，每块都拿到同一个 alpha。
            alpha = t / steps * torch.ones(bs, device="cuda")
            # pred 是模型根据当前坐标和进度预测的速度。每轮都用刚更新过的坐标重算一次。
            # 速度乘步长才是这一小步的位移。比如 x=0.2，速度=0.5，新 x 就是 0.2+0.5/5=0.3。
            pred = model(updated_patch, patches, alpha)
            updated_patch = updated_patch + (1 / steps) * pred

    # transform to original scale and merge patches
    # clamp 把移动后的坐标限制在 -1 到 1。再乘回原尺度、加回原中心，把小点块送回原位置。
    updated_patch = updated_patch.clamp(-1, 1)
    updated_patch = centroid + updated_patch * furthest_distance
    # (3, m)
    # b 是小点块数，c 是坐标，n 是每块点数。把 b 和 n 合起来，就是把各块里的点排成一张表。
    # contiguous 让内存按新顺序排好。unsqueeze(0) 在表前补回“组数”这一维。
    updated_pcd = rearrange(updated_patch, 'b c n -> c (b n)').contiguous()
    # post process: (1, 3, n)
    # 最终要的点数等于插值后的点数。把合在一起的点交给 FPS，挑够这个数量后返回。
    output_pts_num = interpolated_pcd.shape[-1]
    updated_pcd = FPS(updated_pcd.unsqueeze(0), output_pts_num)

    return updated_pcd


def pcd_upsample(args, model, input_pcd):
    # interpolate: (b, 3, m)
    interpolated_pcd = midpoint_interpolate(args, input_pcd)
    # update: (b, 3, m)
    updated_pcd = pcd_update(args, model, interpolated_pcd)

    return updated_pcd


def test(args):
    # load model
    if args.model == 'pufm':
        model = PUFM(args).cuda()
    elif args.model == 'pufm_w_attn':
        model = PUFM_w_attn(args).cuda()

    model_path = os.path.join(args.ckpt_folder)    
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # test input data path list
    test_input_path = glob(os.path.join(args.test_input_path, '*.xyz'))
    # conduct 4X twice to get 16X
    if args.up_rate == 16:
        args.up_rate = 4
        args.double_4X = True

    # log
    save_dir = args.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    logger = get_logger('test', save_dir)

    # save upsampled point cloud
    pcd_dir = os.path.join(save_dir, 'pcd')
    if not os.path.exists(pcd_dir):
        os.makedirs(pcd_dir)
    # record time
    total_pcd_time = 0.0
    test_loss = 0.0
    count = 0
    # test
    for i, path in tqdm(enumerate(test_input_path), desc='Processing'):
        start = time()
        # each time upsample one point cloud
        pcd = open3d.io.read_point_cloud(path)
        pcd_name = path.split('/')[-1]
        input_pcd = np.array(pcd.points)
        input_pcd = torch.from_numpy(input_pcd).float().cuda()
        # gt point clouds
        gt_path = os.path.join(args.test_gt_path, pcd_name)
        gt = open3d.io.read_point_cloud(gt_path)
        gt_pcd = np.array(gt.points)
        gt_pcd = torch.from_numpy(gt_pcd).float().cuda()
        gt_pcd = gt_pcd.unsqueeze(0)
        # (n, 3) -> (3, n)
        input_pcd = rearrange(input_pcd, 'n c -> c n').contiguous()
        # (3, n) -> (1, 3, n)
        input_pcd = input_pcd.unsqueeze(0)
        # normalize input
        # input_pcd = input_pcd + 0.01*torch.randn_like(input_pcd)
        input_pcd, centroid, furthest_distance = normalize_point_cloud(input_pcd)
        # upsample
        upsampled_pcd = pcd_upsample(args, model, input_pcd)
        upsampled_pcd = centroid + upsampled_pcd * furthest_distance

        # upsample 16X, conduct 4X twice
        if args.double_4X == True:
            upsampled_pcd, centroid, furthest_distance = normalize_point_cloud(upsampled_pcd)
            upsampled_pcd = pcd_upsample(args, model, upsampled_pcd)
            upsampled_pcd = centroid + upsampled_pcd * furthest_distance

        # CD evaluation
        cd_p, dist, _,_ = cd_module(upsampled_pcd.permute(0, 2, 1), gt_pcd)
        dist = (cd_p + dist) / 2.0
        cd = dist.mean().detach().cpu().item()
        test_loss += cd
        count += 1
            
        # (b, 3, n) -> (n, 3)
        upsampled_pcd = rearrange(upsampled_pcd.squeeze(0), 'c n -> n c').contiguous()
        upsampled_pcd = upsampled_pcd.detach().cpu().numpy()
        # save path
        save_path = os.path.join(pcd_dir, pcd_name)
        upsampled_pcd = numpy_to_pc(upsampled_pcd)
        open3d.io.write_point_cloud(filename=save_path, pointcloud=upsampled_pcd)
        # time
        end = time()
        total_pcd_time += end - start
    logger.info('Average chamfer dis: {}s'.format(test_loss / len(test_input_path)))
    logger.info('Average pcd time: {}s'.format(total_pcd_time / len(test_input_path)))


def parse_test_args():
    parser = argparse.ArgumentParser(description='Test Arguments')

    parser.add_argument('--dataset', default='pugan', type=str, help='pu1k or pugan')
    parser.add_argument('--test_input_path', default='/home/USER/Project/dataset/PU-GAN/test_pointcloud/input_2048_4X/input_2048', type=str, help='the test input data path')
    parser.add_argument('--test_gt_path', default='/home/USER/Project/dataset/PU-GAN/test_pointcloud/input_2048_4X/gt_8192', type=str, help='the test gt data path')
    parser.add_argument('--model', default='pufm_w_attn', type=str, help='the pretrained model [pufm, pufm_w_attn]')
    parser.add_argument('--ckpt_folder', default='/home/USER/Project/PUFM/training/pu1k-4x-EmMVH1/output/2026-12-15T16:38:22.238554/ckpt/final-epoch-500.pth', type=str, help='the pretrained model folder')
    parser.add_argument('--save_dir', default='output', type=str, help='save upsampled point cloud')
    parser.add_argument('--truncate_distance', default=True, type=str2bool, help='whether truncate distance')
    parser.add_argument('--up_rate', default=4, type=int, help='upsampling rate')
    parser.add_argument('--double_4X', default=False, type=str2bool, help='conduct 4X twice to get 16X')

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    test_args = parse_test_args()

    model_args = parse_pc_args([])

    reset_model_args(test_args, model_args)

    test(model_args)
