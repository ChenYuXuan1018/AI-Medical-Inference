# -*- coding: utf-8 -*-
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import ResNet12, FeatureCalibration
from models import compute_prototypes, distance_logits
import config

class BaselineProtoModel(nn.Module):
    def __init__(self, n_way):
        super().__init__()
        self.backbone = ResNet12(in_channels=config.IN_CHANNELS)
        self.n_way = n_way
    def forward(self, support_x, support_y, query_x):
        s_feat = self.backbone(support_x)
        q_feat = self.backbone(query_x)
        return distance_logits(q_feat, compute_prototypes(s_feat, support_y, self.n_way))
    def embed(self, x):
        return self.backbone(x)

class MAMLModel(nn.Module):
    """一阶 MAML（FOMAML）。

    内循环：克隆当前模型，在支持集上做 K 步 SGD 适配；
    外循环：查询损失对克隆参数求一阶梯度，回拷到原始元参数。
    梯度均通过 ``torch.autograd.grad`` 显式计算，避免手动维护 .grad。
    """

    def __init__(self, n_way):
        super().__init__()
        self.backbone = ResNet12(in_channels=config.IN_CHANNELS)
        self.classifier = nn.Linear(self.backbone.feat_dim, n_way)
        self.n_way = n_way

    def forward_logits(self, x):
        return self.classifier(self.backbone(x))

    @staticmethod
    def _inner_sgd_step(inner_model, support_x, support_y, inner_lr):
        """在克隆模型上执行一步支持集 SGD 适配（原地更新克隆参数）。"""
        inner_model.zero_grad()
        with torch.enable_grad():
            logits_s = inner_model.forward_logits(support_x)
            loss_s = F.cross_entropy(logits_s, support_y)
            grads = torch.autograd.grad(loss_s, inner_model.parameters(),
                                        create_graph=False)
        for p, g in zip(inner_model.parameters(), grads):
            p.data.sub_(inner_lr * g)

    def _adapt(self, support_x, support_y, inner_lr, inner_steps):
        """克隆模型并在支持集上适配 K 步，返回适配后的克隆模型。

        小样本 episode 下 BN 始终用 batch 统计（train 模式）：克隆模型的
        running 统计量在外循环从未被更新，eval 模式下会用未初始化的滑动统计量。
        """
        inner_model = copy.deepcopy(self)
        inner_model.train()
        for _ in range(inner_steps):
            self._inner_sgd_step(inner_model, support_x, support_y, inner_lr)
        # 查询阶段关闭 dropout 扰动，BN 仍用 batch 统计
        for m in inner_model.modules():
            if isinstance(m, nn.Dropout2d):
                m.eval()
        return inner_model

    def forward(self, support_x, support_y, query_x):
        """统一入口：评估时先在支持集适配，再预测查询集。"""
        inner_model = self._adapt(support_x, support_y,
                                  config.INNER_LR, config.INNER_STEPS)
        return inner_model.forward_logits(query_x)

    def fast_adapt(self, support_x, support_y, query_x, inner_lr, inner_steps):
        """训练用：内循环适配后预测查询集，返回 (logits_q, 克隆模型)。"""
        inner_model = self._adapt(support_x, support_y, inner_lr, inner_steps)
        logits_q = inner_model.forward_logits(query_x)
        return logits_q, inner_model

class CalibProtoModel(nn.Module):
    def __init__(self, n_way, use_calibration=config.USE_CALIBRATION, calibration_mode=config.CALIBRATION_MODE):
        super().__init__()
        self.backbone = ResNet12(in_channels=config.IN_CHANNELS)
        self.calibration = FeatureCalibration(self.backbone.feat_dim, mode=calibration_mode)
        self.use_calibration = use_calibration
        self.n_way = n_way
    def forward(self, support_x, support_y, query_x):
        s_feat = self.backbone(support_x)
        q_feat = self.backbone(query_x)
        if self.use_calibration:
            s_feat = self.calibration(s_feat)
            q_feat = self.calibration(q_feat)
        return distance_logits(q_feat, compute_prototypes(s_feat, support_y, self.n_way))
    def embed(self, x):
        feat = self.backbone(x)
        if self.use_calibration:
            feat = self.calibration(feat)
        return feat

def build_method(name, n_way, num_classes=None):
    if name == "baseline": return BaselineProtoModel(n_way=n_way)
    elif name == "maml": return MAMLModel(n_way=n_way)
    elif name == "calib_proto": return CalibProtoModel(n_way=n_way)
    else: raise ValueError(f"未知方法: {name}")