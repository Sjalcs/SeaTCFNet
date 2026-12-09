"""SeaTCFNet: Sea-oriented Target-Context Fusion Network.

The network keeps a compact high-order encoder-decoder backbone and inserts a
sea-oriented target-context enhancement unit at the bottleneck. The public class
and added modules use paper-facing names that are independent of earlier
development aliases.
"""

import torch
import torch.nn as nn

from model.inhere.MNHU.model_MNHU import MNHU as HighOrderUNetBackbone


class LocalTargetDetailPath(nn.Module):
    """Preserves small bright target details in half of the bottleneck channels."""

    def __init__(self, channels):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.refine(x)


class MarineContextPath(nn.Module):
    """Models wider sea-background context with lightweight dilated filters."""

    def __init__(self, channels):
        super().__init__()
        self.near_context = nn.Conv2d(
            channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False
        )
        self.wide_context = nn.Conv2d(
            channels, channels, 5, padding=4, dilation=2, groups=channels, bias=False
        )
        self.context_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        near = self.near_context(x)
        wide = self.wide_context(x)
        return self.context_fusion(torch.cat((near, wide), dim=1))


class AdaptiveSeaGate(nn.Module):
    """Channel gate that adaptively reweights fused target-context responses."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class SeaTargetContextFusionUnit(nn.Module):
    """Bottleneck unit for joint small-target detail and sea-context modeling."""

    def __init__(self, channels):
        super().__init__()
        branch_channels = channels // 2
        self.target_detail_path = LocalTargetDetailPath(branch_channels)
        self.sea_context_path = MarineContextPath(branch_channels)
        self.target_context_projection = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.adaptive_sea_gate = AdaptiveSeaGate(channels)
        self.residual_strength = nn.Parameter(torch.tensor(0.1))

    def forward(self, feature):
        target_input, context_input = feature.chunk(2, dim=1)
        target_detail = self.target_detail_path(target_input)
        sea_context = self.sea_context_path(context_input)
        fused = self.target_context_projection(torch.cat((target_detail, sea_context), dim=1))
        return feature + self.residual_strength * self.adaptive_sea_gate(fused)


class SeaTCFNet(HighOrderUNetBackbone):
    """Sea-oriented Target-Context Fusion Network for infrared small targets."""

    def __init__(self):
        super().__init__()
        self.sea_target_context_unit = SeaTargetContextFusionUnit(128)
        self._initialize_paper_modules(self.sea_target_context_unit)

    @staticmethod
    def _initialize_paper_modules(module):
        for layer in module.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        enc1 = self.conv1(inputs)
        enc2 = self.conv2(self.maxpool1(enc1))
        enc3 = self.conv3(self.maxpool2(enc2))
        enc4 = self.conv4(self.maxpool3(enc3))
        bottleneck = self.conv5(self.maxpool4(enc4))

        high1 = enc1
        high2 = self.conv02(torch.cat((self.maxpool1(enc1), enc2), dim=1))
        high3 = self.conv03(torch.cat((self.maxpool1(high2), enc3), dim=1))
        high4 = self.conv04(torch.cat((self.maxpool1(high3), enc4), dim=1))
        high5 = self.conv05(torch.cat((self.maxpool1(high4), bottleneck), dim=1))
        high5 = self.sea_target_context_unit(high5)

        skip4 = self.h4_Cat_hd4_relu(self.h4_Cat_hd4_bn(self.h4_Cat_hd4_conv(high4)))
        up5 = self.hd5_UT_hd4_relu(self.hd5_UT_hd4_bn(self.hd5_UT_hd4_conv(self.hd5_UT_hd4(high5))))
        dec4 = self.relu4d_1(self.bn4d_1(self.conv4d_1(self.cat_attn1(torch.cat((skip4, up5), dim=1)))))

        skip3 = self.h3_Cat_hd3_relu(self.h3_Cat_hd3_bn(self.h3_Cat_hd3_conv(high3)))
        up4 = self.hd4_UT_hd3_relu(self.hd4_UT_hd3_bn(self.hd4_UT_hd3_conv(self.hd4_UT_hd3(dec4))))
        dec3 = self.relu3d_1(self.bn3d_1(self.conv3d_1(self.cat_attn2(torch.cat((skip3, up4), dim=1)))))

        skip2 = self.h2_Cat_hd2_relu(self.h2_Cat_hd2_bn(self.h2_Cat_hd2_conv(high2)))
        up3 = self.hd3_UT_hd2_relu(self.hd3_UT_hd2_bn(self.hd3_UT_hd2_conv(self.hd3_UT_hd2(dec3))))
        dec2 = self.relu2d_1(self.bn2d_1(self.conv2d_1(self.cat_attn3(torch.cat((skip2, up3), dim=1)))))

        skip1 = self.h1_Cat_hd1_relu(self.h1_Cat_hd1_bn(self.h1_Cat_hd1_conv(high1)))
        up2 = self.hd2_UT_hd1_relu(self.hd2_UT_hd1_bn(self.hd2_UT_hd1_conv(self.hd2_UT_hd1(dec2))))
        dec1 = self.relu1d_1(self.bn1d_1(self.conv1d_1(self.cat_attn(torch.cat((skip1, up2), dim=1)))))

        predictions = [
            self.outconv1(dec1),
            self.upscore2(self.outconv2(dec2)),
            self.upscore3(self.outconv3(dec3)),
            self.upscore4(self.outconv4(dec4)),
            self.upscore5(self.outconv5(high5)),
        ]
        return torch.sigmoid(sum(predictions) / len(predictions))
