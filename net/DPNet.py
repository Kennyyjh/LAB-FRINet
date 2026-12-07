import torch
import torch.nn as nn
import torch.nn.functional as F
from net.LAB_transform import LABTransform
from net.transformer_utils import *
from net.RICA import *


class IAM(nn.Module):
    def __init__(self, dim):
        super(IAM, self).__init__()
        self.light_conv = nn.Sequential(
            nn.Conv2d(1, dim // 4, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x, illumination):

        i_down = F.interpolate(illumination, size=x.shape[2:], mode='bilinear', align_corners=False)
        att = self.light_conv(i_down)
        return x * att + x


class SEM(nn.Module):
    def __init__(self, dim):
        super(SEM, self).__init__()
        self.edge_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim, 1),
            nn.PReLU()
        )

    def forward(self, x):
        return x + self.edge_conv(x)


class RefineHead(nn.Module):
    def __init__(self, in_ch=6, mid_ch=64):
        super(RefineHead, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1),
            nn.PReLU(),
            nn.Conv2d(mid_ch, mid_ch, 3, 1, 1),
            nn.PReLU(),
            nn.Conv2d(mid_ch, 3, 3, 1, 1)
        )
        for m in self.body:
            if isinstance(m, nn.Conv2d):
                nn.init.constant_(m.weight, 0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, img_input, img_pred):
        return img_pred + self.body(torch.cat([img_input, img_pred], dim=1))


class DPNet(nn.Module):
    def __init__(self,
                 channels=[36, 36, 72, 144],
                 heads=[1, 2, 4, 8],
                 norm=False,
                 use_iam=True,
                 use_sem=True,
                 use_refine=True,
                 use_igfr=True,
                 use_mssi=True,
                 use_cross_attn=True,
                 ):
        super(DPNet, self).__init__()

        self.use_iam = use_iam
        self.use_sem = use_sem
        self.use_refine = use_refine

        [ch1, ch2, ch3, ch4] = channels
        [head1, head2, head3, head4] = heads
        lca_kwargs = dict(use_igfr=use_igfr, use_mssi=use_mssi, use_cross_attn=use_cross_attn)


        self.ABE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False))
        self.ABE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.ABE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.ABE_block3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.LE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False))
        self.LE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.LE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.LE_block3 = NormDownsample(ch3, ch4, use_norm=norm)


        self.ABD_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ABD_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ABD_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ABD_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False))

        self.LD_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.LD_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.LD_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.LD_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False))


        self.RICA_AB1 = RICA_AB(ch2, head2, **lca_kwargs)
        self.RICA_AB2 = RICA_AB(ch3, head3, **lca_kwargs)
        self.RICA_AB3 = RICA_AB(ch4, head4, **lca_kwargs)
        self.RICA_AB5 = RICA_AB(ch3, head3, **lca_kwargs)
        self.RICA_AB6 = RICA_AB(ch2, head2, **lca_kwargs)

        self.RICA_L1 = RICA_L(ch2, head2, **lca_kwargs)
        self.RICA_L2 = RICA_L(ch3, head3, **lca_kwargs)
        self.RICA_L3 = RICA_L(ch4, head4, **lca_kwargs)
        self.RICA_L5 = RICA_L(ch3, head3, **lca_kwargs)
        self.RICA_L6 = RICA_L(ch2, head2, **lca_kwargs)


        self.RICA_AB4 = RICA_AB(ch4, head4, **lca_kwargs)
        self.RICA_L4 = RICA_L(ch4, head4, **lca_kwargs)

        self.ab_iam = IAM(ch4) if use_iam else None
        self.l_iam = IAM(ch4) if use_iam else None


        self.ab_sem2 = SEM(ch3) if use_sem else None
        self.l_sem2 = SEM(ch3) if use_sem else None
        self.ab_sem3 = SEM(ch2) if use_sem else None
        self.l_sem3 = SEM(ch2) if use_sem else None


        self.refine_head = RefineHead(in_ch=6) if use_refine else None
        self.trans = LABTransform()

    def forward(self, x):
        dtypes = x.dtype


        lab = self.trans.RGB2LAB(x)
        raw_l = lab[:, 2, :, :].unsqueeze(1).to(dtypes)
        l_in = raw_l


        l_enc0 = self.LE_block0(l_in);
        ab_0 = self.ABE_block0(lab)
        l_jump0 = l_enc0;
        ab_jump0 = ab_0

        l_enc1 = self.LE_block1(l_enc0);
        ab_1 = self.ABE_block1(ab_0)


        l_enc2 = self.RICA_L1(l_enc1, ab_1);
        ab_2 = self.RICA_AB1(ab_1, l_enc1)
        l_jump1 = l_enc2;
        ab_jump1 = ab_2

        l_enc2 = self.LE_block2(l_enc2);
        ab_2 = self.ABE_block2(ab_2)

        l_enc3 = self.RICA_L2(l_enc2, ab_2);
        ab_3 = self.RICA_AB2(ab_2, l_enc2)
        l_jump2 = l_enc3;
        ab_jump2 = ab_3

        l_enc3 = self.LE_block3(l_enc2);
        ab_3 = self.ABE_block3(ab_2)

        l_enc4 = self.RICA_L3(l_enc3, ab_3);
        ab_4 = self.RICA_AB3(ab_3, l_enc3)


        l_dec4 = self.RICA_L4(l_enc4, ab_4)
        ab_4 = self.RICA_AB4(ab_4, l_enc4)

        if self.use_iam:
            l_dec4 = self.l_iam(l_dec4, raw_l)
            ab_4 = self.ab_iam(ab_4, raw_l)


        if self.use_sem:
            ab_jump2 = self.ab_sem2(ab_jump2)
            l_jump2 = self.l_sem2(l_jump2)

        ab_3_dec = self.ABD_block3(ab_4, ab_jump2)
        l_dec3 = self.LD_block3(l_dec4, l_jump2)

        l_dec2 = self.RICA_L5(l_dec3, ab_3_dec)
        ab_2_dec = self.RICA_AB5(ab_3_dec, l_dec3)

        if self.use_sem:
            ab_jump1 = self.ab_sem3(ab_jump1)
            l_jump1 = self.l_sem3(l_jump1)

        ab_2_dec = self.ABD_block2(ab_2_dec, ab_jump1)
        l_dec2 = self.LD_block2(l_dec3, l_jump1)

        l_dec1 = self.RICA_L6(l_dec2, ab_2_dec)
        ab_1_dec = self.RICA_AB6(ab_2_dec, l_dec2)

        l_dec1 = self.LD_block1(l_dec1, l_jump0)
        l_dec0 = self.LD_block0(l_dec1)
        ab_1_dec = self.ABD_block1(ab_1_dec, ab_jump0)
        ab_0 = self.ABD_block0(ab_1_dec)

        output_lab = torch.cat([ab_0, l_dec0], dim=1) + lab
        output_rgb = self.trans.LAB2RGB(output_lab)

        if self.use_refine:
            return self.refine_head(img_input=x, img_pred=output_rgb)
        return output_rgb

    def RGB2LAB(self, x):
        return self.trans.RGB2LAB(x)

    def LAB2RGB(self, x):
        return self.trans.LAB2RGB(x)
