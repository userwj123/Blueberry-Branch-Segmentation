"""Align P2 mask validation with the baseline grid in Ultralytics 8.4.171."""
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils import ops
from torch.nn import functional as F

original_preprocess = SegmentationValidator.preprocess
def preprocess(self, batch):
    batch = original_preprocess(self, batch)
    self.p2_image_size = batch['img'].shape[-2:]
    return batch

def postprocess(self, raw):
    proto = raw[0][1] if isinstance(raw[0], tuple) else raw[1]
    predictions = super(SegmentationValidator, self).postprocess(raw[0])
    shape = self.p2_image_size
    grid = tuple(n // 4 for n in shape)
    for i, pred in enumerate(predictions):
        coeff = pred.pop('extra')
        masks = self.process(proto[i], coeff, pred['bboxes'], shape=shape)
        if self.process is not ops.process_mask_native and masks.shape[-2:] != grid:
            masks = F.interpolate(masks[:, None].float(), size=grid, mode='nearest')[:, 0].bool()
        pred['masks'] = masks
    return predictions

SegmentationValidator.preprocess = preprocess
SegmentationValidator.postprocess = postprocess
