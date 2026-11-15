//! Diffusion Policy 的 torchvision resnet18（GroupNorm 变体）与 SpatialSoftmax 编码器。

use burn::module::{Module, Param};
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::norm::{GroupNorm, GroupNormConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Device, Tensor};

/// torchvision `_replace_submodules` 使用的组数：`channels // 16`。
fn groups(channels: usize) -> usize {
    channels / 16
}

#[derive(Module, Debug)]
pub(super) struct DiffusionDownsample {
    pub conv: Conv2d,
    pub norm: GroupNorm,
}

#[derive(Module, Debug)]
pub(super) struct DiffusionBasicBlock {
    pub conv1: Conv2d,
    pub norm1: GroupNorm,
    pub conv2: Conv2d,
    pub norm2: GroupNorm,
    pub downsample: Option<DiffusionDownsample>,
}

impl DiffusionBasicBlock {
    fn init(previous: usize, channels: usize, stride: usize, device: &Device) -> Self {
        let conv = |from: usize, to: usize, stride: usize| {
            Conv2dConfig::new([from, to], [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device)
        };
        let downsample = (stride != 1 || previous != channels).then(|| DiffusionDownsample {
            conv: Conv2dConfig::new([previous, channels], [1, 1])
                .with_stride([stride, stride])
                .with_bias(false)
                .init(device),
            norm: GroupNormConfig::new(groups(channels), channels).init(device),
        });
        Self {
            conv1: conv(previous, channels, stride),
            norm1: GroupNormConfig::new(groups(channels), channels).init(device),
            conv2: conv(channels, channels, 1),
            norm2: GroupNormConfig::new(groups(channels), channels).init(device),
            downsample,
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let identity = x.clone();
        let out = self.conv1.forward(x);
        let out = relu(self.norm1.forward(out));
        let out = self.norm2.forward(self.conv2.forward(out));
        let identity = match &self.downsample {
            Some(path) => path.norm.forward(path.conv.forward(identity)),
            None => identity,
        };
        relu(out + identity)
    }
}

#[derive(Module, Debug)]
pub(super) struct DiffusionResnet {
    pub conv: Conv2d,
    pub norm: GroupNorm,
    #[module(skip)]
    maxpool: MaxPool2d,
    pub layer1: Vec<DiffusionBasicBlock>,
    pub layer2: Vec<DiffusionBasicBlock>,
    pub layer3: Vec<DiffusionBasicBlock>,
    pub layer4: Vec<DiffusionBasicBlock>,
}

impl DiffusionResnet {
    fn init(device: &Device) -> Self {
        let layer = |channels: usize, stride: usize, previous: usize| {
            vec![
                DiffusionBasicBlock::init(previous, channels, stride, device),
                DiffusionBasicBlock::init(channels, channels, 1, device),
            ]
        };
        Self {
            conv: Conv2dConfig::new([3, 64], [7, 7])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(3, 3, 3, 3))
                .with_bias(false)
                .init(device),
            norm: GroupNormConfig::new(groups(64), 64).init(device),
            maxpool: MaxPool2dConfig::new([3, 3])
                .with_strides([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(),
            layer1: layer(64, 1, 64),
            layer2: layer(128, 2, 64),
            layer3: layer(256, 2, 128),
            layer4: layer(512, 2, 256),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = relu(self.norm.forward(self.conv.forward(x)));
        let x = self.maxpool.forward(x);
        let x = self
            .layer1
            .iter()
            .fold(x, |value, block| block.forward(value));
        let x = self
            .layer2
            .iter()
            .fold(x, |value, block| block.forward(value));
        let x = self
            .layer3
            .iter()
            .fold(x, |value, block| block.forward(value));
        self.layer4
            .iter()
            .fold(x, |value, block| block.forward(value))
    }
}

/// 通道级 softmax 后取归一化坐标的期望值；`pos_grid` 直接从 checkpoint 载入。
#[derive(Module, Debug)]
pub(super) struct DiffusionSpatialSoftmax {
    pub nets: Conv2d,
    pub pos_grid: Param<Tensor<2>>,
    #[module(skip)]
    width: usize,
}

impl DiffusionSpatialSoftmax {
    fn init(input: usize, keypoints: usize, grid: usize, device: &Device) -> Self {
        Self {
            nets: Conv2dConfig::new([input, keypoints], [1, 1]).init(device),
            pos_grid: Param::from_tensor(Tensor::zeros([grid, 2], device)),
            width: keypoints,
        }
    }

    fn forward(&self, features: Tensor<4>) -> Tensor<3> {
        let features = self.nets.forward(features);
        let [batch, keypoints, height, width] = features.dims();
        let attention = softmax(features.reshape([batch * keypoints, height * width]), 1);
        attention
            .matmul(self.pos_grid.val().clone())
            .reshape([batch, self.width, 2])
    }
}

#[derive(Module, Debug)]
pub(super) struct DiffusionRgbEncoder {
    pub backbone: DiffusionResnet,
    pub pool: DiffusionSpatialSoftmax,
    pub out: Linear,
    #[module(skip)]
    crop: Option<[usize; 2]>,
}

impl DiffusionRgbEncoder {
    pub fn init(
        crop: Option<[usize; 2]>,
        image: [usize; 3],
        keypoints: usize,
        device: &Device,
    ) -> Self {
        let [_, height, width] = image;
        let [crop_h, crop_w] = crop.unwrap_or([height, width]);
        let grid = map_size(crop_h) * map_size(crop_w);
        let backbone = DiffusionResnet::init(device);
        Self {
            backbone,
            pool: DiffusionSpatialSoftmax::init(512, keypoints, grid, device),
            out: LinearConfig::new(keypoints * 2, keypoints * 2).init(device),
            crop,
        }
    }

    /// 输入 `[B,3,H,W]`，输出 `[B,keypoints*2]`。
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let images = match self.crop {
            Some([height, width]) => center_crop(images, height, width),
            None => images,
        };
        let features = self.backbone.forward(images);
        let features = self.pool.forward(features);
        let [batch, keypoints, _] = features.dims();
        relu(self.out.forward(features.reshape([batch, keypoints * 2])))
    }
}

/// 与 `feature_map` 相同的 resnet18 边长计算。
fn map_size(mut size: usize) -> usize {
    for (kernel, stride, padding) in [
        (7, 2, 3),
        (3, 2, 1),
        (3, 1, 1),
        (3, 2, 1),
        (3, 2, 1),
        (3, 2, 1),
    ] {
        size = (size + 2 * padding - kernel) / stride + 1;
    }
    size
}

/// torchvision `CenterCrop`：两侧取整后偏向左/上。
fn center_crop(images: Tensor<4>, height: usize, width: usize) -> Tensor<4> {
    let [batch, channels, source_h, source_w] = images.dims();
    if (source_h, source_w) == (height, width) {
        return images;
    }
    let top = (source_h - height) / 2;
    let left = (source_w - width) / 2;
    images.slice([0..batch, 0..channels, top..top + height, left..left + width])
}
