//! VQ-BeT 动作头：双层残差码本、码字/偏移预测与 RVQ 解码。

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Device, Distribution, Int, Tensor};

use super::config::VqbetConfig;

#[derive(Module, Debug)]
pub(super) struct VqbetLinear {
    pub linear: Linear,
}

impl VqbetLinear {
    pub(super) fn init(input: usize, output: usize, device: &Device) -> Self {
        Self {
            linear: LinearConfig::new(input, output).init(device),
        }
    }

    pub(super) fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        self.linear.forward(x)
    }
}

/// 官方的三段线性 MLP；中间两处激活为 ReLU。
#[derive(Module, Debug)]
pub(super) struct VqbetMlp3 {
    pub linear0: Linear,
    pub linear1: Linear,
    pub linear2: Linear,
}

impl VqbetMlp3 {
    fn init(input: usize, hidden: usize, output: usize, device: &Device) -> Self {
        Self {
            linear0: LinearConfig::new(input, hidden).init(device),
            linear1: LinearConfig::new(hidden, hidden).init(device),
            linear2: LinearConfig::new(hidden, output).init(device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = relu(self.linear0.forward(x));
        self.linear2.forward(relu(self.linear1.forward(x)))
    }
}

#[derive(Module, Debug)]
pub(super) struct VqbetCodebook {
    pub embed: Param<Tensor<3>>,
}

#[derive(Module, Debug)]
pub(super) struct VqbetVectorQuantize {
    pub _codebook: VqbetCodebook,
}

#[derive(Module, Debug)]
pub(super) struct VqbetResidualVq {
    pub layers: Vec<VqbetVectorQuantize>,
}

#[derive(Module, Debug)]
pub(super) struct VqbetVqVae {
    pub vq_layer: VqbetResidualVq,
    pub encoder: VqbetMlp3,
    pub decoder: VqbetMlp3,
    #[module(skip)]
    embed: usize,
    #[module(skip)]
    latent: usize,
    #[module(skip)]
    chunk: usize,
    #[module(skip)]
    action: usize,
}

impl VqbetVqVae {
    fn init(cfg: &VqbetConfig, device: &Device) -> Self {
        let action = cfg.action_dim();
        Self {
            vq_layer: VqbetResidualVq {
                layers: (0..2)
                    .map(|_| VqbetVectorQuantize {
                        _codebook: VqbetCodebook {
                            embed: Param::from_tensor(Tensor::zeros(
                                [1, cfg.vqvae_n_embed, cfg.vqvae_embedding_dim],
                                device,
                            )),
                        },
                    })
                    .collect(),
            },
            encoder: VqbetMlp3::init(
                action * cfg.action_chunk_size,
                cfg.vqvae_enc_hidden_dim,
                cfg.vqvae_embedding_dim,
                device,
            ),
            decoder: VqbetMlp3::init(
                cfg.vqvae_embedding_dim,
                cfg.vqvae_enc_hidden_dim,
                action * cfg.action_chunk_size,
                device,
            ),
            embed: cfg.vqvae_n_embed,
            latent: cfg.vqvae_embedding_dim,
            chunk: cfg.action_chunk_size,
            action,
        }
    }

    /// 两层码字嵌入相加，再经解码器还原动作块。`centers` 为 `[N,2]`。
    pub(super) fn decode(&self, centers: Tensor<2, Int>) -> Tensor<3> {
        let [count, layers] = centers.dims();
        let mut latent = Tensor::zeros([count, self.latent], &centers.device());
        for (index, layer) in self.vq_layer.layers.iter().enumerate().take(layers) {
            let column = centers
                .clone()
                .slice([0..count, index..index + 1])
                .reshape([count]);
            let one_hot: Tensor<2> = column.one_hot::<2>(self.embed).float();
            let codebook = layer
                ._codebook
                .embed
                .val()
                .clone()
                .reshape([self.embed, self.latent]);
            latent = latent + one_hot.matmul(codebook);
        }
        self.decoder
            .forward(latent)
            .reshape([count, self.chunk, self.action])
    }
}

#[derive(Module, Debug)]
pub(super) struct VqbetHead {
    pub vqvae_model: VqbetVqVae,
    pub map_to_cbet_preds_bin: VqbetLinear,
    pub map_to_cbet_preds_offset: VqbetLinear,
    #[module(skip)]
    layers: usize,
    #[module(skip)]
    embed: usize,
    #[module(skip)]
    chunk: usize,
    #[module(skip)]
    action: usize,
}

impl VqbetHead {
    pub fn init(cfg: &VqbetConfig, device: &Device) -> Self {
        let width = cfg.gpt_output_dim;
        let layers = 2;
        Self {
            vqvae_model: VqbetVqVae::init(cfg, device),
            map_to_cbet_preds_bin: VqbetLinear::init(width, layers * cfg.vqvae_n_embed, device),
            map_to_cbet_preds_offset: VqbetLinear::init(
                width,
                layers * cfg.vqvae_n_embed * cfg.action_chunk_size * cfg.action_dim(),
                device,
            ),
            layers,
            embed: cfg.vqvae_n_embed,
            chunk: cfg.action_chunk_size,
            action: cfg.action_dim(),
        }
    }

    /// 码字 logits，`[N,layers,embed]`。
    pub fn logits(&self, features: Tensor<2>) -> Tensor<3> {
        let [count, _] = features.dims();
        self.map_to_cbet_preds_bin
            .forward(features)
            .reshape([count, self.layers, self.embed])
    }

    /// 码字偏移，`[N,layers,embed,chunk,action]`。
    pub fn offsets(&self, features: Tensor<2>) -> Tensor<5> {
        let [count, _] = features.dims();
        self.map_to_cbet_preds_offset.forward(features).reshape([
            count,
            self.layers,
            self.embed,
            self.chunk,
            self.action,
        ])
    }

    /// 按温度对每一层码本独立做多项分布采样。
    pub fn sample_centers(&self, logits: Tensor<3>, temperature: f64) -> Tensor<2, Int> {
        let [count, layers, embed] = logits.dims();
        let probabilities = softmax(logits / temperature, 2).reshape([count * layers, embed]);
        let cumulative = probabilities.cumsum(1);
        let uniform = Tensor::<2>::random(
            [count * layers, 1],
            Distribution::Uniform(0.0, 1.0),
            &cumulative.device(),
        )
        .expand([count * layers, embed]);
        let chosen = cumulative
            .lower_equal(uniform)
            .int()
            .sum_dim(1)
            .squeeze_dim::<1>(1)
            .clamp_max(embed as i64 - 1);
        chosen.reshape([count, layers])
    }

    /// 按码字抽取偏移并在层间求和，`[N,chunk,action]`。
    pub fn gather_offsets(&self, offsets: Tensor<5>, centers: Tensor<2, Int>) -> Tensor<3> {
        let [count, layers, _, chunk, action] = offsets.dims();
        let mut gathered = Tensor::zeros([count, chunk, action], &offsets.device());
        for index in 0..layers {
            let layer = offsets
                .clone()
                .slice([0..count, index..index + 1])
                .squeeze_dim::<4>(1);
            let column = centers
                .clone()
                .slice([0..count, index..index + 1])
                .reshape([count]);
            let one_hot: Tensor<2> = column.one_hot::<2>(self.embed).float();
            let layer = layer.reshape([count, self.embed, chunk * action]);
            let picked = (layer * one_hot.unsqueeze_dim::<3>(2))
                .sum_dim(1)
                .squeeze_dim::<2>(1);
            gathered = gathered + picked.reshape([count, chunk, action]);
        }
        gathered
    }

    /// 完整动作头：解码码字并叠加按码字选择的偏移。
    pub fn forward(&self, features: Tensor<2>, centers: Tensor<2, Int>) -> Tensor<3> {
        let decoded = self.vqvae_model.decode(centers.clone());
        let offsets = self.offsets(features);
        decoded + self.gather_offsets(offsets, centers)
    }
}
