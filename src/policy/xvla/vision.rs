//! Florence-2 的 DaViT 视觉塔与多模态投影。

use anyhow::{Result, ensure};
use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d,
};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData, s};

use super::config::XvlaConfig;

const EPSILON: f64 = 1e-5;

#[derive(Module, Debug)]
pub(super) struct FlorenceVision {
    convs: Vec<ConvEmbed>,
    blocks: Vec<Vec<FlorenceBlock>>,
}

#[derive(Module, Debug)]
struct ConvEmbed {
    proj: Conv2d,
    norm: LayerNorm,
    #[module(skip)]
    pre_norm: bool,
}

#[derive(Module, Debug)]
struct FlorenceBlock {
    spatial_block: SpatialBlock,
    channel_block: ChannelBlock,
}

#[derive(Module, Debug)]
struct SpatialBlock {
    conv1: Conv2d,
    norm1: LayerNorm,
    window_attn: WindowAttention,
    conv2: Conv2d,
    norm2: LayerNorm,
    ffn: VisionMlp,
}

#[derive(Module, Debug)]
struct ChannelBlock {
    conv1: Conv2d,
    norm1: LayerNorm,
    channel_attn: ChannelAttention,
    conv2: Conv2d,
    norm2: LayerNorm,
    ffn: VisionMlp,
}

#[derive(Module, Debug)]
struct VisionMlp {
    net: Mlp,
}

#[derive(Module, Debug)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

#[derive(Module, Debug)]
struct WindowAttention {
    qkv: Linear,
    proj: Linear,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    window: usize,
}

#[derive(Module, Debug)]
struct ChannelAttention {
    qkv: Linear,
    proj: Linear,
    #[module(skip)]
    groups: usize,
}

#[derive(Module, Debug)]
pub(super) struct FlorenceProjector {
    row_embeddings: Embedding,
    column_embeddings: Embedding,
    image_projection: Param<Tensor<2>>,
    image_proj_norm: LayerNorm,
    visual_temporal_embed: TemporalEmbedding,
}

#[derive(Module, Debug)]
struct TemporalEmbedding {
    pos_idx_to_embed: Param<Tensor<2>>,
}

impl FlorenceVision {
    pub(super) fn init(config: &XvlaConfig, device: &Device) -> Result<Self> {
        let file = &config.florence_config.vision_config;
        validate(file)?;
        let mut convs = Vec::with_capacity(4);
        let mut blocks = Vec::with_capacity(4);
        for stage in 0..4 {
            let in_channels = if stage == 0 {
                file.in_channels
            } else {
                file.embed_dim[stage - 1]
            };
            convs.push(ConvEmbed {
                proj: Conv2dConfig::new(
                    [in_channels, file.embed_dim[stage]],
                    [file.patch_size[stage], file.patch_size[stage]],
                )
                .with_stride([file.patch_stride[stage], file.patch_stride[stage]])
                .with_padding(PaddingConfig2d::Explicit(
                    file.patch_padding[stage],
                    file.patch_padding[stage],
                    file.patch_padding[stage],
                    file.patch_padding[stage],
                ))
                .init(device),
                norm: layer_norm(
                    if file.patch_prenorm[stage] {
                        in_channels
                    } else {
                        file.embed_dim[stage]
                    },
                    device,
                ),
                pre_norm: file.patch_prenorm[stage],
            });
            let mut stage_blocks = Vec::with_capacity(file.depths[stage]);
            for _ in 0..file.depths[stage] {
                let width = file.embed_dim[stage];
                let hidden = (width as f64 * file.mlp_ratio) as usize;
                let heads = file.num_heads[stage];
                stage_blocks.push(FlorenceBlock {
                    spatial_block: SpatialBlock {
                        conv1: depthwise(width, device),
                        norm1: layer_norm(width, device),
                        window_attn: WindowAttention {
                            qkv: linear(width, width * 3, true, device),
                            proj: linear(width, width, true, device),
                            heads,
                            window: file.window_size,
                        },
                        conv2: depthwise(width, device),
                        norm2: layer_norm(width, device),
                        ffn: vision_mlp(width, hidden, device),
                    },
                    channel_block: ChannelBlock {
                        conv1: depthwise(width, device),
                        norm1: layer_norm(width, device),
                        channel_attn: ChannelAttention {
                            qkv: linear(width, width * 3, true, device),
                            proj: linear(width, width, true, device),
                            groups: file.num_groups[stage],
                        },
                        conv2: depthwise(width, device),
                        norm2: layer_norm(width, device),
                        ffn: vision_mlp(width, hidden, device),
                    },
                });
            }
            blocks.push(stage_blocks);
        }
        Ok(Self { convs, blocks })
    }

    pub(super) fn forward(&self, mut hidden: Tensor<4>) -> Tensor<4> {
        for (conv, blocks) in self.convs.iter().zip(&self.blocks) {
            hidden = conv.forward(hidden);
            for block in blocks {
                hidden = block.forward(hidden);
            }
        }
        hidden
    }
}

impl ConvEmbed {
    fn forward(&self, hidden: Tensor<4>) -> Tensor<4> {
        let hidden = if self.pre_norm {
            self.norm
                .forward(hidden.permute([0, 2, 3, 1]))
                .permute([0, 3, 1, 2])
        } else {
            hidden
        };
        let hidden = self.proj.forward(hidden);
        if self.pre_norm {
            hidden
        } else {
            self.norm
                .forward(hidden.permute([0, 2, 3, 1]))
                .permute([0, 3, 1, 2])
        }
    }
}

impl FlorenceBlock {
    fn forward(&self, hidden: Tensor<4>) -> Tensor<4> {
        self.channel_block
            .forward(self.spatial_block.forward(hidden))
    }
}

impl SpatialBlock {
    fn forward(&self, hidden: Tensor<4>) -> Tensor<4> {
        let mixed = self.conv1.forward(hidden.clone()) + hidden;
        let [batch, channels, height, width] = mixed.dims();
        let tokens = mixed
            .permute([0, 2, 3, 1])
            .reshape([batch, height * width, channels]);
        let residual = tokens.clone();
        let attended = self
            .window_attn
            .forward(self.norm1.forward(tokens), height, width);
        let merged = residual + attended;
        let spatial = merged
            .reshape([batch, height, width, channels])
            .permute([0, 3, 1, 2]);
        finish(&self.conv2, &self.norm2, &self.ffn, spatial)
    }
}

impl ChannelBlock {
    fn forward(&self, hidden: Tensor<4>) -> Tensor<4> {
        let mixed = self.conv1.forward(hidden.clone()) + hidden;
        let [batch, channels, height, width] = mixed.dims();
        let tokens = mixed
            .permute([0, 2, 3, 1])
            .reshape([batch, height * width, channels]);
        let residual = tokens.clone();
        let attended = self.channel_attn.forward(self.norm1.forward(tokens));
        let merged = residual + attended;
        let spatial = merged
            .reshape([batch, height, width, channels])
            .permute([0, 3, 1, 2]);
        finish(&self.conv2, &self.norm2, &self.ffn, spatial)
    }
}

fn finish(conv2: &Conv2d, norm2: &LayerNorm, ffn: &VisionMlp, hidden: Tensor<4>) -> Tensor<4> {
    let mixed = conv2.forward(hidden.clone()) + hidden;
    let [batch, channels, height, width] = mixed.dims();
    let tokens = mixed
        .permute([0, 2, 3, 1])
        .reshape([batch, height * width, channels]);
    let residual = tokens.clone();
    let activated = ffn.forward(norm2.forward(tokens));
    (residual + activated)
        .reshape([batch, height, width, channels])
        .permute([0, 3, 1, 2])
}

impl VisionMlp {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.net.forward(hidden)
    }
}

impl Mlp {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.fc2.forward(gelu(self.fc1.forward(hidden)))
    }
}

impl WindowAttention {
    fn forward(&self, hidden: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let [batch, _, channels] = hidden.dims();
        let window = self.window;
        let padded_h = height.div_ceil(window) * window;
        let padded_w = width.div_ceil(window) * window;
        let mut padded =
            Tensor::<4>::zeros([batch, padded_h, padded_w, channels], &hidden.device());
        padded = padded.slice_assign(
            [0..batch, 0..height, 0..width, 0..channels],
            hidden.reshape([batch, height, width, channels]),
        );
        let windows_h = padded_h / window;
        let windows_w = padded_w / window;
        let windows = batch * windows_h * windows_w;
        let length = window * window;
        let windowed = padded
            .reshape([batch, windows_h, window, windows_w, window, channels])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([windows, length, channels]);
        let heads = self.heads;
        let head_dim = channels / heads;
        let qkv = self
            .qkv
            .forward(windowed)
            .reshape([windows, length, 3, heads, head_dim])
            .permute([2, 0, 3, 1, 4]);
        let q = qkv
            .clone()
            .slice(s![0..1])
            .reshape([windows, heads, length, head_dim]);
        let k = qkv
            .clone()
            .slice(s![1..2])
            .reshape([windows, heads, length, head_dim]);
        let v = qkv
            .slice(s![2..3])
            .reshape([windows, heads, length, head_dim]);
        let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
        let attended = self.proj.forward(
            softmax(scores, 3)
                .matmul(v)
                .permute([0, 2, 1, 3])
                .reshape([windows, length, channels]),
        );
        let restored = attended
            .reshape([batch, windows_h, windows_w, window, window, channels])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([batch, padded_h, padded_w, channels])
            .slice(s![0..batch, 0..height, 0..width, 0..channels]);
        restored.reshape([batch, height * width, channels])
    }
}

impl ChannelAttention {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, tokens, channels] = hidden.dims();
        let groups = self.groups;
        let group_dim = channels / groups;
        let qkv = self
            .qkv
            .forward(hidden)
            .reshape([batch, tokens, 3, groups, group_dim])
            .permute([2, 0, 3, 4, 1]);
        let q = qkv
            .clone()
            .slice(s![0..1])
            .reshape([batch, groups, group_dim, tokens]);
        let k = qkv
            .clone()
            .slice(s![1..2])
            .reshape([batch, groups, group_dim, tokens]);
        let v = qkv
            .slice(s![2..3])
            .reshape([batch, groups, group_dim, tokens]);
        let scale = (tokens as f64).sqrt().recip();
        let scores = q.matmul(k.swap_dims(2, 3)) * scale;
        let attended = softmax(scores, 3)
            .matmul(v)
            .permute([0, 3, 1, 2])
            .reshape([batch, tokens, channels]);
        self.proj.forward(attended)
    }
}

impl FlorenceProjector {
    pub(super) fn init(config: &XvlaConfig, device: &Device) -> Self {
        let vision = &config.florence_config.vision_config;
        let width = *vision.embed_dim.last().unwrap();
        let half = width / 2;
        Self {
            row_embeddings: EmbeddingConfig::new(vision.max_position_embeddings, half).init(device),
            column_embeddings: EmbeddingConfig::new(vision.max_position_embeddings, half)
                .init(device),
            // checkpoint 保存 vendored 版 `x @ p` 的参数，形状为 [width, projection_dim]。
            image_projection: Param::from_data(
                TensorData::zeros::<f32, _>([width, vision.projection_dim]),
                device,
            ),
            image_proj_norm: layer_norm(vision.projection_dim, device),
            visual_temporal_embed: TemporalEmbedding {
                pos_idx_to_embed: Param::from_data(
                    TensorData::zeros::<f32, _>([vision.max_temporal_embeddings, width]),
                    device,
                ),
            },
        }
    }

    pub(super) fn forward(&self, hidden: Tensor<4>) -> Tensor<3> {
        let [batch, channels, height, width] = hidden.dims();
        let device = hidden.device();
        let indices = |length: usize| {
            Tensor::<2, Int>::from_data(
                TensorData::new((0..length as i64).collect::<Vec<_>>(), [1, length]),
                &device,
            )
        };
        let row = self.row_embeddings.forward(indices(height));
        let column = self.column_embeddings.forward(indices(width));
        let [_, _, half] = row.dims();
        let [_, _, other] = column.dims();
        let pos = Tensor::cat(
            vec![
                column
                    .reshape([1, width, other])
                    .repeat_dim(0, height)
                    .reshape([height * width, other]),
                row.reshape([height, 1, half])
                    .repeat_dim(1, width)
                    .reshape([height * width, half]),
            ],
            1,
        )
        .reshape([1, height, width, half + other])
        .permute([0, 3, 1, 2]);
        let flat = (hidden + pos)
            .reshape([batch, channels, height * width])
            .permute([0, 2, 1]);
        let temporal = self
            .visual_temporal_embed
            .pos_idx_to_embed
            .val()
            .slice(s![0..1, 0..channels])
            .reshape([1, 1, channels]);
        let visual = flat + temporal;
        let spatial = visual.clone().mean_dim(1);
        let tokens = Tensor::cat(vec![spatial, visual], 1);
        let [batch, length, _] = tokens.dims();
        let weight = self.image_projection.val();
        let [_, projected] = weight.dims();
        let tokens = tokens
            .reshape([batch * length, channels])
            .matmul(weight)
            .reshape([batch, length, projected]);
        self.image_proj_norm.forward(tokens)
    }
}

fn validate(file: &super::config::FlorenceVisionFile) -> Result<()> {
    ensure!(
        file.embed_dim
            .iter()
            .zip(&file.num_heads)
            .all(|(dim, heads)| heads > &0 && dim % heads == 0),
        "vision heads must divide stage widths"
    );
    ensure!(
        file.embed_dim
            .iter()
            .zip(&file.num_groups)
            .all(|(dim, groups)| groups > &0 && dim % groups == 0),
        "channel groups must divide stage widths"
    );
    Ok(())
}

fn linear(input: usize, output: usize, bias: bool, device: &Device) -> Linear {
    LinearConfig::new(input, output)
        .with_bias(bias)
        .init(device)
}

fn layer_norm(width: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(width)
        .with_epsilon(EPSILON)
        .init(device)
}

fn depthwise(width: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([width, width], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .with_groups(width)
        .init(device)
}

fn vision_mlp(width: usize, hidden: usize, device: &Device) -> VisionMlp {
    VisionMlp {
        net: Mlp {
            fc1: linear(width, hidden, true, device),
            fc2: linear(hidden, width, true, device),
        },
    }
}
