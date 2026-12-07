import torch
import torch.nn as nn

class LABTransform(nn.Module):
    def __init__(self):
        super(LABTransform, self).__init__()
        self.gated = False
        self.gated2 = False
        self.alpha = 1.0
        self.alpha_s = 1.0

    def RGB2LAB(self, rgb):
        return torch.clamp(rgb, 0.0, 1.0)

    def LAB2RGB(self, lab):
        return torch.clamp(lab, 0.0, 1.0)

class LABTransformRef(nn.Module):
    def __init__(self):
        super(LABTransformRef, self).__init__()

        self.gated = False
        self.gated2 = False
        self.alpha = 1.0
        self.alpha_s = 1.0

        self.rgb2xyz_matrix = torch.tensor([
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227]
        ]).float()

        self.white_point = torch.tensor([0.95047, 1.0, 1.08883]).float()
        self.epsilon = 216.0 / 24389.0
        self.kappa = 24389.0 / 27.0

    def rgb_to_xyz(self, rgb):

        rgb = rgb.clone()
        mask = rgb > 0.04045
        rgb[mask] = torch.pow((rgb[mask] + 0.055) / 1.055, 2.4)
        rgb[~mask] = rgb[~mask] / 12.92


        rgb_hwc = rgb.permute(0, 2, 3, 1)

        xyz = torch.matmul(rgb_hwc, self.rgb2xyz_matrix.to(rgb.device).T)
        return xyz.permute(0, 3, 1, 2)

    def xyz_to_lab(self, xyz):
        xyz = xyz / self.white_point.to(xyz.device).view(1, 3, 1, 1)


        mask = xyz > self.epsilon
        xyz = xyz.clone()
        xyz[mask] = torch.pow(xyz[mask], 1.0 / 3.0)
        xyz[~mask] = (self.kappa * xyz[~mask] + 16.0) / 116.0

        x, y, z = xyz[:, 0:1], xyz[:, 1:2], xyz[:, 2:3]
        L = 116.0 * y - 16.0
        a = 500.0 * (x - y)
        b = 200.0 * (y - z)
        return torch.cat([L, a, b], dim=1)

    def lab_to_xyz(self, lab):
        L, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
        y = (L + 16.0) / 116.0
        x = a / 500.0 + y
        z = y - b / 200.0


        xyz = torch.cat([x, y, z], dim=1)
        threshold = self.epsilon **(1.0 / 3.0)
        mask = xyz > threshold
        xyz = xyz.clone()
        xyz[mask] = torch.pow(xyz[mask], 3.0)
        xyz[~mask] = (xyz[~mask] * 116.0 - 16.0) / self.kappa


        return xyz * self.white_point.to(lab.device).view(1, 3, 1, 1)

    def xyz_to_rgb(self, xyz):


        xyz_hwc = xyz.permute(0, 2, 3, 1)

        rgb_hwc = torch.matmul(xyz_hwc, torch.inverse(self.rgb2xyz_matrix).to(xyz.device).T)
        rgb = rgb_hwc.permute(0, 3, 1, 2)


        mask = rgb > 0.0031308
        rgb = rgb.clone()
        rgb[mask] = 1.055 * torch.pow(rgb[mask], 1.0 / 2.4) - 0.055
        rgb[~mask] = rgb[~mask] * 12.92

        return torch.clamp(rgb, 0.0, 1.0)

    def RGB2LAB(self, img):

        xyz = self.rgb_to_xyz(img)
        lab = self.xyz_to_lab(xyz)

        L = lab[:, 0:1] / 100.0
        a = lab[:, 1:2] / 127.0
        b = lab[:, 2:3] / 127.0
        return torch.cat([L, a, b], dim=1)

    def LAB2RGB(self, lab):

        L = lab[:, 0:1] * 100.0
        a = lab[:, 1:2] * 127.0
        b = lab[:, 2:3] * 127.0
        lab_original = torch.cat([L, a, b], dim=1)

        xyz = self.lab_to_xyz(lab_original)
        rgb = self.xyz_to_rgb(xyz)
        return rgb
