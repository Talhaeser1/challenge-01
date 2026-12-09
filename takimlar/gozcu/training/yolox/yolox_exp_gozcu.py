"""YOLOX deney tanimi: Gozcu, 2 sinif (0=tasit, 1=insan), giris 736x1280 (yukseklik x genislik).

Lisans: YOLOX (Megvii) Apache-2.0. Ultralytics kullanilmaz.
Karta uygunluk: TI'nin "lite" onerisine gore SiLU yerine ReLU kullanilir; nano tabani derinlemesine
(depthwise) evrisim kullanir. Focus katmani (Slice+Concat) birakildi: mevcut modelimizde Slice ve
Concat TIDL'de hizlandiricida calisti (TIDL_RAPOR.md); derlemede yine kontrol edilecek.
Erken durdurma: dogrulama AP50:95 SABIR epok boyunca iyilesmezse egitim durur (en iyi agirlik kalir).
"""
import os

from yolox.exp import Exp as BaseExp

SABIR = int(os.environ.get("SABIR", "12"))


class ErkenDurdu(Exception):
    pass


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.25
        self.act = "relu"
        self.num_classes = 2
        self.input_size = (736, 1280)
        self.test_size = (736, 1280)
        self.multiscale_range = 0
        self.mosaic_scale = (0.5, 1.5)
        self.mosaic_prob = 1.0
        self.enable_mixup = False
        self.max_epoch = int(os.environ.get("EPOK", "80"))
        self.no_aug_epochs = 10
        self.warmup_epochs = 2
        self.eval_interval = 1
        self.print_interval = 50
        self.data_num_workers = int(os.environ.get("ISCI", "4"))
        self.data_dir = os.environ["YOLOX_KOK"]
        self.train_ann = "egitim.json"
        self.val_ann = "dogrulama.json"
        self.exp_name = os.environ.get("AD", "gozcu_yolox_nano_relu")

    def get_model(self, sublinear=False):
        import torch.nn as nn
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels,
                                 act=self.act, depthwise=True)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels,
                             act=self.act, depthwise=True)
            self.model = YOLOX(backbone, head)
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model

    def get_dataset(self, cache=False, cache_type="ram"):
        from yolox.data import COCODataset, TrainTransform
        # file_name mutlak yol; os.path.join(data_dir, name, mutlak) mutlak yolu dondurur.
        return COCODataset(data_dir=self.data_dir, json_file=self.train_ann, name="",
                           img_size=self.input_size,
                           preproc=TrainTransform(max_labels=200, flip_prob=self.flip_prob,
                                                  hsv_prob=self.hsv_prob),
                           cache=cache, cache_type=cache_type)

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform
        return COCODataset(data_dir=self.data_dir, json_file=self.val_ann, name="",
                           img_size=self.test_size, preproc=ValTransform(legacy=kwargs.get("legacy", False)))

    def get_trainer(self, args):
        from yolox.core import Trainer

        class SabirliTrainer(Trainer):
            def evaluate_and_save_model(self):
                onceki = self.best_ap
                super().evaluate_and_save_model()
                if self.best_ap > onceki:
                    self._iyi_epok = self.epoch
                son = getattr(self, "_iyi_epok", self.epoch)
                if self.epoch - son >= SABIR:
                    from loguru import logger
                    logger.info(f"ERKEN_DURDU epoch={self.epoch + 1} en_iyi_ap={self.best_ap:.4f}")
                    raise ErkenDurdu()

        return SabirliTrainer(self, args)
