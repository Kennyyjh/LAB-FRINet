import torch

import torch.nn as nn

import torch.nn.functional as F

from einops import rearrange

from net.transformer_utils import LayerNorm


class IGFR(nn.Module):

    def __init__(self, dim):
        super(IGFR, self).__init__()


        self.conv3x3 = nn.Conv2d(dim, dim // 4, kernel_size=3, padding=1, bias=True)


        self.conv1x1 = nn.Conv2d(dim, dim // 4, kernel_size=1, bias=True)


        self.act = nn.LeakyReLU(0.1, inplace=True)

        self.project_back = nn.Conv2d(dim // 4, dim, kernel_size=1, bias=True)

        self.sigmoid = nn.Sigmoid()

        self.alpha = nn.Parameter(torch.zeros(1))


        nn.init.constant_(self.project_back.weight, 0)

        nn.init.constant_(self.project_back.bias, 0)

    def forward(self, x, guidance):


        feat_3 = self.conv3x3(guidance)

        feat_1 = self.conv1x1(guidance)


        mask = self.sigmoid(self.project_back(self.act(feat_3 + feat_1)))

        return x + self.alpha * (x * mask)


class MSSI(nn.Module):

    def __init__(self, dim, bias):
        super(MSSI, self).__init__()

        self.conv_local = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)

        self.conv_context = nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=bias)

        self.fusion = nn.Conv2d(dim * 2, dim, 1, bias=bias)


        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

        nn.init.constant_(self.fusion.weight, 0)

        if bias:
            nn.init.constant_(self.fusion.bias, 0)

    def forward(self, guidance):
        feat_local = self.conv_local(guidance)

        feat_context = self.conv_context(guidance)

        resid = self.fusion(torch.cat([feat_local, feat_context], dim=1))


        return self.beta * resid


class RICACore(nn.Module):

    def __init__(self, dim, num_heads, bias, use_igfr=True, use_mssi=True, use_cross_attn=True):
        super(RICACore, self).__init__()

        self.num_heads = num_heads
        self.use_igfr = use_igfr
        self.use_mssi = use_mssi
        self.use_cross_attn = use_cross_attn

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.pre_rectify = IGFR(dim) if use_igfr else None

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        if use_cross_attn:
            self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
            self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1,
                                      groups=dim * 2, bias=bias)
        else:
            self.kv = None
            self.kv_dwconv = None

        self.post_structure = MSSI(dim, bias) if use_mssi else None

    def forward(self, x, y):
        b, c, h, w = x.shape

        x_clean = self.pre_rectify(x, y) if self.use_igfr else x

        if self.use_cross_attn:
            q = self.q_dwconv(self.q(x_clean))
            kv = self.kv_dwconv(self.kv(y))
            k, v = kv.chunk(2, dim=1)

            q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
            k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
            v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)


            temp = self.temperature.clamp(min=0.01, max=5.0)
            attn = (q @ k.transpose(-2, -1)) * temp
            attn = F.softmax(attn, dim=-1)
            out_global = (attn @ v)
            out_global = rearrange(out_global, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
            out_global = self.project_out(out_global)
        else:

            out_global = self.project_out(self.q_dwconv(self.q(x_clean)))

        if self.use_mssi:
            return out_global + self.post_structure(y)
        return out_global


class FFN_Block(nn.Module):

    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(FFN_Block, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,

                                groups=hidden_features * 2, bias=bias)

        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,

                                 groups=hidden_features, bias=bias)

        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,

                                 groups=hidden_features, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        self.Tanh = nn.Tanh()

    def forward(self, x):
        x = self.project_in(x)

        x1, x2 = self.dwconv(x).chunk(2, dim=1)

        x1 = self.Tanh(self.dwconv1(x1)) + x1

        x2 = self.Tanh(self.dwconv2(x2)) + x2

        x = x1 * x2

        x = self.project_out(x)

        return x


class RICA_AB(nn.Module):

    def __init__(self, dim, num_heads, bias=False, use_igfr=True, use_mssi=True, use_cross_attn=True):
        super(RICA_AB, self).__init__()

        self.gdfn = FFN_Block(dim)

        self.norm = LayerNorm(dim)

        self.ffn = RICACore(dim, num_heads, bias,
                           use_igfr=use_igfr, use_mssi=use_mssi, use_cross_attn=use_cross_attn)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))

        x = self.gdfn(self.norm(x))

        return x


class RICA_L(nn.Module):

    def __init__(self, dim, num_heads, bias=False, use_igfr=True, use_mssi=True, use_cross_attn=True):
        super(RICA_L, self).__init__()

        self.gdfn = FFN_Block(dim)

        self.norm = LayerNorm(dim)

        self.ffn = RICACore(dim, num_heads, bias,
                           use_igfr=use_igfr, use_mssi=use_mssi, use_cross_attn=use_cross_attn)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))

        x = x + self.gdfn(self.norm(x))

        return x
