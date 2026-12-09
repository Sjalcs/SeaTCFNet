from .SeaTCFNet.model_SeaTCFNet import SeaTCFNet
from .ACM.model_ACM import ASKCResUNet as ACM
from .ACM.model_ALCnet import ASKCResNetFPN as ALCNet
from .Unet.model_Unet import U_Net
from .ResUNet.model_ResUNet import ResUNet
from .RDIAN.model_RDIAN import RDIAN

MODELS = {"SeaTCFNet": SeaTCFNet, "ACM": ACM, "ALCNet": ALCNet,
          "U-Net": U_Net, "ResUNet": ResUNet, "RDIAN": RDIAN}
