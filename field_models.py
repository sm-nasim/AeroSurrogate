"""Shape-conditioned U-Net and Fourier neural operator with comparable parameter counts."""

import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, c=14, inputs=5, outputs=3):
        super().__init__()
        self.first = block(inputs, c)
        self.second = block(c, 2 * c)
        self.low = block(2 * c, 4 * c)
        self.middle = block(6 * c, 2 * c)
        self.high = block(3 * c, c)
        self.output = nn.Conv2d(c, outputs, 1)

    def forward(self, x):
        a = self.first(x)
        b = self.second(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        d = self.middle(
            torch.cat(
                (
                    b,
                    F.interpolate(
                        c, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )
        return self.output(
            self.high(
                torch.cat(
                    (
                        a,
                        F.interpolate(
                            d, scale_factor=2, mode="bilinear", align_corners=False
                        ),
                    ),
                    1,
                )
            )
        )


class FourierLayer(nn.Module):
    def __init__(self, c, my=6, mx=8):
        super().__init__()
        self.local = nn.Conv2d(c, c, 1)
        # Two vertical frequency bands in the horizontal real-FFT half-plane.
        self.weight = nn.Parameter(torch.randn(2 * my, mx, c, c, 2) / (2 * c) ** 0.5)
        self.my, self.mx = my, mx

    def forward(self, x):
        spectrum = torch.fft.rfft2(x, norm="ortho")
        a, b = self.my, self.mx
        block = torch.cat((spectrum[:, :, :a, :b], spectrum[:, :, -a:, :b]), 2)
        transformed = torch.einsum(
            "bihw,hwio->bohw", block, torch.view_as_complex(self.weight)
        )
        z = torch.zeros_like(spectrum)
        z[:, :, :a, :b] = transformed[:, :, :a]
        z[:, :, -a:, :b] = transformed[:, :, a:]
        return F.gelu(self.local(x) + torch.fft.irfft2(z, s=x.shape[-2:], norm="ortho"))


class FNO(nn.Module):
    def __init__(self, c=12, inputs=5, outputs=3):
        super().__init__()
        self.lift = nn.Conv2d(inputs, c, 1)
        self.layers = nn.Sequential(*(FourierLayer(c) for _ in range(3)))
        self.readout = nn.Sequential(
            nn.Conv2d(c, 32, 1), nn.GELU(), nn.Conv2d(32, outputs, 1)
        )

    def forward(self, x):
        x = F.pad(self.lift(x), (4, 4, 4, 4))
        return self.readout(self.layers(x)[:, :, 4:-4, 4:-4])


MODELS = {"unet": UNet, "fno": FNO}


class BasisModel(nn.Module):
    """Linear potential-flow response to incidence, with Bernoulli pressure."""

    def __init__(self, backbone):
        super().__init__()
        self.basis = backbone(inputs=4, outputs=4)

    def forward(self, x):
        # The backbone sees no angle. Both basis fields are learned indirectly.
        b = self.basis(x[:, :4])
        angle = torch.deg2rad(8 * x[:, 4:5, :1, :1])
        c, s = angle.cos(), angle.sin()
        perturb = 0.15 * c * b[:, :2] + s * b[:, 2:]
        cp = 1 - (c + perturb[:, 0:1]).square() - (s + perturb[:, 1:2]).square()
        return torch.cat([perturb / 0.15, cp / 0.30], dim=1)


MODELS.update(
    {"unet_basis": lambda: BasisModel(UNet), "fno_basis": lambda: BasisModel(FNO)}
)
