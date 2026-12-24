# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from torch.nn import functional as F
from models.utils import *
from tqdm import tqdm
from torch import nn, einsum
from models.pointnet2_util import PointNetSetAbstractionMsg, PointNetFeaturePropagation


class EMA:
    """
    Exponential Moving Average (EMA) for model parameters.
    
    This class implements methods to update the moving average of model parameters over time,
    which can be useful for smoothing the parameters in training.

    Attributes:
        beta (float): The decay rate for the moving average.
        step (int): The current step of the model update.
    """
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        """
        Updates the moving average model's parameters.
    
        Args:
            ma_model (torch.nn.Module): The model to update with the moving average.
            current_model (torch.nn.Module): The current model providing new parameters.
        """
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())
        
class ConcatSquashLinear(nn.Module):
    def __init__(self, dim_in, dim_out, dim_ctx, norm=False, cond=True):
        super(ConcatSquashLinear, self).__init__()
        self._layer = nn.Conv1d(dim_in, dim_out, 1, 1, 0)
        self.cond = cond
        if cond is True:
            self._hyper_bias = nn.Linear(dim_ctx, dim_out, bias=False)
            self._hyper_gate = nn.Linear(dim_ctx, dim_out)
        self.norm = norm
        if norm is True:
            self.bn = nn.GroupNorm(32, dim_out)

    def forward(self, ctx, x):
        if self.cond is True:
            gate = torch.sigmoid(self._hyper_gate(ctx))
            bias = self._hyper_bias(ctx)
            if x.dim() == 3:
                gate = gate.unsqueeze(-1)
                bias = bias.unsqueeze(-1)
            if self.norm is True:
                ret = self.bn(self._layer(x) * gate + bias)
            else:
                ret = self._layer(x) * gate + bias
        else:
            if self.norm is True:
                ret = self.bn(self._layer(x))
            else:
                ret = self._layer(x)
        return ret

class Encoder_Attention(nn.Module):
    def __init__(self, encoder_dim, encoder_bn, k, time_dim, geo_dim=3):
        super().__init__()
        self.k = k
        
        self.q_conv = nn.Conv1d(encoder_dim, encoder_dim, 1)
        self.k_conv = nn.Conv1d(encoder_dim, encoder_dim, 1)
        self.v_conv = nn.Conv1d(encoder_dim, encoder_dim, 1)
        self.geo_mlp = nn.Sequential(
            nn.Conv2d(geo_dim, encoder_dim//2, 1, 1),
            nn.BatchNorm2d(encoder_dim//2) if encoder_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim//2, encoder_dim, 1, 1)
        )
        self.rel_mlp = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim//2, 1, 1),
            nn.BatchNorm2d(encoder_dim//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim//2, encoder_dim, 1, 1)
        )
        # self.attn_conv = nn.Conv1d(cfgs.encoder_dim, cfgs.encoder_dim, 1)
        self.out_conv = nn.Sequential(
            nn.Conv1d(encoder_dim, encoder_dim*2, 1, 1),
            nn.BatchNorm1d(encoder_dim*2) if encoder_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv1d(encoder_dim*2, encoder_dim, 1, 1),
            nn.BatchNorm1d(encoder_dim) if encoder_bn else nn.Identity()
        )
        self.time_cond = ConcatSquashLinear(encoder_dim, encoder_dim, time_dim, norm=False)

    def forward(self, pts, feats, time_emb, geos=None):
        if geos == None:
            geos = pts
        
        q = self.q_conv(feats)
        k = self.k_conv(feats)
        v = self.v_conv(feats)

        knn_pts, knn_idx = get_knn_pts(self.k, pts, pts, return_idx=True)

        knn_geos = index_points(geos, knn_idx)
        geo_embedding = self.geo_mlp(geos.unsqueeze(-1) - knn_geos)


        repeat_q = repeat(q, 'b c n -> b c n k', k=self.k)
        knn_k = index_points(k, knn_idx)
        knn_v = index_points(v, knn_idx)

        attn = torch.softmax(self.rel_mlp(repeat_q - knn_k + geo_embedding), dim=-1)
        agg_feat = torch.einsum('bcnk, bcnk -> bcn', attn, knn_v + geo_embedding) + feats
        out_feat = self.out_conv(agg_feat) + agg_feat
        out_feat = self.time_cond(time_emb, out_feat)

        return out_feat
    


class PUFM(nn.Module):
    def __init__(self, args):
        super(PUFM, self).__init__()
        self.k = 3
        self.time_dim = 3

        self.sa1 = PointNetSetAbstractionMsg(1024, [0.05, 0.1], [16, 32], 3*16, [[16, 16, 32], [32, 32, 64]])
        self.sa2 = PointNetSetAbstractionMsg(256, [0.1, 0.2], [16, 32], 32+64, [[64, 64, 128], [64, 96, 128]])
        self.sa3 = PointNetSetAbstractionMsg(64, [0.2, 0.4], [16, 32], 128+128, [[128, 196, 256], [128, 196, 256]])
        self.sa4 = PointNetSetAbstractionMsg(16, [0.4, 0.8], [16, 32], 256+256, [[256, 256, 512], [256, 384, 512]])
        self.fp4 = PointNetFeaturePropagation(512+512+256+256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128+128+256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32+64+256, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.conv2 = nn.Conv1d(128, 3, 1)

        self.cond1 = ConcatSquashLinear(96, 96, self.time_dim, norm=False)
        self.cond2 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond3 = ConcatSquashLinear(512, 512, self.time_dim, norm=False)
        self.cond4 = ConcatSquashLinear(1024, 1024, self.time_dim, norm=False)
        self.cond5 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond6 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond7 = ConcatSquashLinear(128, 128, self.time_dim, norm=False)
        self.act = nn.ReLU()
    
    def forward(self, query_pts, mid_pts, t):
        bs = query_pts.shape[0]
        n = query_pts.shape[2]
        t = t.unsqueeze(-1).type(torch.float)
        time_emb = torch.cat([t, torch.sin(t), torch.cos(t)], dim=-1)
        l0_points = get_knn_pts(16, query_pts, query_pts, return_idx=False)
        l0_points = l0_points.permute(0, 1, 3, 2).reshape(bs, -1, n)
        l0_xyz = query_pts
        
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l1_points = self.cond1(time_emb, l1_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l2_points = self.cond2(time_emb, l2_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l3_points = self.cond3(time_emb, l3_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)
        l4_points = self.cond4(time_emb, l4_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l3_points = self.cond5(time_emb, l3_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l2_points = self.cond6(time_emb, l2_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l1_points = self.cond7(time_emb, l1_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)
        x = F.relu(self.conv1(l0_points))
        x = self.conv2(x)

        return x

    
class PUFM_w_attn(nn.Module):
    def __init__(self, args):
        super(PUFM_w_attn, self).__init__()
        self.k = 3
        self.time_dim = 3

        self.sa1 = PointNetSetAbstractionMsg(1024, [0.05, 0.1], [16, 32], 3*16, [[16, 16, 32], [32, 32, 64]])
        self.sa2 = PointNetSetAbstractionMsg(256, [0.1, 0.2], [16, 32], 32+64, [[64, 64, 128], [64, 96, 128]])
        self.sa3 = PointNetSetAbstractionMsg(64, [0.2, 0.4], [16, 32], 128+128, [[128, 196, 256], [128, 196, 256]])
        self.sa4 = PointNetSetAbstractionMsg(16, [0.4, 0.8], [16, 32], 256+256, [[256, 256, 512], [256, 384, 512]])
        self.fp4 = PointNetFeaturePropagation(512+512+256+256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128+128+256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32+64+256, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.conv2 = nn.Conv1d(128, 3, 1)
        self.attn = Encoder_Attention(1024, encoder_bn=True, k=16, time_dim=self.time_dim, geo_dim=3)
        self.cond1 = ConcatSquashLinear(96, 96, self.time_dim, norm=False)
        self.cond2 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond3 = ConcatSquashLinear(512, 512, self.time_dim, norm=False)
        self.cond5 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond6 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond7 = ConcatSquashLinear(128, 128, self.time_dim, norm=False)
        self.act = nn.ReLU()
    
    def forward(self, query_pts, mid_pts, t):
        # query_pts 是这一刻所有点的坐标，排成 [组数, 3, 点数]，中间的 3 是 x、y、z。
        # mid_pts 是插值点云，调用时传进来，这个函数的下面几行读取的是 query_pts 和 t。
        # shape[0] 取组数，存进 bs。shape[2] 取每组点数，存进 n。
        bs = query_pts.shape[0]
        n = query_pts.shape[2]
        # t 是每组各自的移动进度。unsqueeze(-1) 给每个进度加一列的位置，type 把它转成小数类型。
        # sin 和 cos 是两种数学换算。cat 把 t、sin(t)、cos(t) 并排拼成 3 个数，存到 time_emb。
        t = t.unsqueeze(-1).type(torch.float)
        time_emb = torch.cat([t, torch.sin(t), torch.cos(t)], dim=-1)
        # 给每个 query_pts 找 16 个近邻。两次传 query_pts，表示在同一批点里查找。
        # return_idx=False 表示只要邻点坐标。l0_points 暂时按 [组, 坐标, 点, 邻居] 来排。
        l0_points = get_knn_pts(16, query_pts, query_pts, return_idx=False)
        # permute 先把“邻居”和“点”的位置交换，再用 reshape 合并坐标和邻居两维。
        # 例如 16 个邻居各有 3 个坐标，每个查询点就有 48 个特征。-1 让程序自动算这个 48。
        l0_points = l0_points.permute(0, 1, 3, 2).reshape(bs, -1, n)
        # l0_xyz 存原始查询点的坐标，l0_points 存每个点给网络看的特征。
        l0_xyz = query_pts 
        
        # sa1 从附近一组点里收集信息，返回较少的中心点坐标 l1_xyz 和它们的特征 l1_points。
        # cond1 把时间信息 time_emb 用到本层特征。下面的 sa2 到 sa4、cond2 和 cond3 同理。
        # 变量名里的 1、2、3、4 表示第几层，xyz 是坐标，points 在这里是特征。
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l1_points = self.cond1(time_emb, l1_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l2_points = self.cond2(time_emb, l2_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l3_points = self.cond3(time_emb, l3_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)
 
        # attn 是注意力模块。它根据深层点坐标、特征和时间给邻点分配权重，
        # 让与当前点更相关的信息占得多一点。最后的 None 表示这一项没有额外输入。
        l4_points = self.attn(l4_xyz, l4_points, time_emb, None)

        # fp4 把第 4 层的特征送回第 3 层的点，结合原有的第 3 层特征。
        # fp3、fp2、fp1 照这个方向逐层传回去，最后回到起初的 n 个查询点。
        # cond5、cond6、cond7 在传回特征后再用上时间。fp1 的 None 表示此处不传第 0 层的旧特征。
        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l3_points = self.cond5(time_emb, l3_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l2_points = self.cond6(time_emb, l2_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l1_points = self.cond7(time_emb, l1_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)
        # conv1 逐点整理特征，ReLU 把负数变成 0。conv2 再把每个点的特征变成 3 个数。
        # 返回的 x 排成 [组数, 3, 点数]，这 3 个数是 x、y、z 方向的预测速度。
        x = F.relu(self.conv1(l0_points))
        x = self.conv2(x)

        return x

    

    
