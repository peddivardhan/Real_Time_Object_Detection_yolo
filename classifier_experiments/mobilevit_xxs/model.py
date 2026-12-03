import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InvertedResidual(nn.Module):
    def __init__(self, in_c, out_c, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = int(round(in_c * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_c == out_c

        self.conv1_1x1 = ConvBNAct(in_c, hidden_dim, 1, 1, 0, act=True)
        self.conv2_kxk = ConvBNAct(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, act=True)
        self.conv3_1x1 = ConvBNAct(hidden_dim, out_c, 1, 1, 0, act=False)

    def forward(self, x):
        res = self.conv3_1x1(self.conv2_kxk(self.conv1_1x1(x)))
        return x + res if self.use_res_connect else res


class Attention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * ((C // self.heads) ** -0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim, mlp_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim, mlp_dim, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MobileViTBlock(nn.Module):
    def __init__(self, in_c, transformer_dim, depth, patch_size=(2, 2)):
        super().__init__()
        self.patch_h, self.patch_w = patch_size
        self.conv_kxk = ConvBNAct(in_c, in_c, 3, 1, 1, act=True)
        self.conv_1x1 = nn.Conv2d(in_c, transformer_dim, 1, 1, 0, bias=False)
        self.transformer = nn.Sequential(*[
            TransformerBlock(transformer_dim, transformer_dim * 2, heads=4)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(transformer_dim)
        self.conv_proj = ConvBNAct(transformer_dim, in_c, 1, 1, 0, act=True)
        self.conv_fusion = ConvBNAct(in_c * 2, in_c, 3, 1, 1, act=True)

    def forward(self, x):
        res = x
        x = self.conv_kxk(x)
        x = self.conv_1x1(x)
        B, C, H, W = x.shape
        ph, pw = self.patch_h, self.patch_w
        pad_h = (ph - H % ph) % ph
        pad_w = (pw - W % pw) % pw
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        HP, WP = x.shape[2], x.shape[3]
        x = x.view(B, C, HP // ph, ph, WP // pw, pw)
        x = x.permute(0, 3, 5, 2, 4, 1).contiguous().view(-1, (HP // ph) * (WP // pw), C)
        x = self.transformer(x)
        x = self.norm(x)
        x = x.view(B, ph, pw, HP // ph, WP // pw, C).permute(0, 5, 3, 1, 4, 2).contiguous().view(B, C, HP, WP)
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :H, :W]
        x = self.conv_proj(x)
        x = self.conv_fusion(torch.cat([res, x], dim=1))
        return x


class Head(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc(x)


class MobileViT_XXS(nn.Module):
    """
    MobileViT-XXS Architecture.
    Matches trained checkpoint: models/classification/mobilevit_xxs/best_mobilevit_xxs.pt
    Parameters: 952,950
    """
    def __init__(self, num_classes=6):
        super().__init__()
        self.stem = ConvBNAct(3, 16, 3, 2, 1, act=True)
        self.stages = nn.ModuleList([
            nn.Sequential(InvertedResidual(16, 16, 1, 2)),
            nn.Sequential(
                InvertedResidual(16, 24, 2, 2),
                InvertedResidual(24, 24, 1, 2),
                InvertedResidual(24, 24, 1, 2),
            ),
            nn.Sequential(
                InvertedResidual(24, 48, 2, 2),
                MobileViTBlock(48, 64, depth=2)
            ),
            nn.Sequential(
                InvertedResidual(48, 64, 2, 2),
                MobileViTBlock(64, 80, depth=4)
            ),
            nn.Sequential(
                InvertedResidual(64, 80, 2, 2),
                MobileViTBlock(80, 96, depth=3)
            )
        ])
        self.final_conv = ConvBNAct(80, 320, 1, 1, 0, act=True)
        self.head = Head(320, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.final_conv(x)
        x = x.mean(dim=[-2, -1])
        return self.head(x)


def build_mobilevit_xxs(num_classes=6, checkpoint_path=None):
    model = MobileViT_XXS(num_classes=num_classes)
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
    return model

