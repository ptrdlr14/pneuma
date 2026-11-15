//! π₀-FAST 的动作 token 还原：PaliGemma token → FAST BPE → DCT 系数 → 连续动作。
//!
//! 与官方 `decode_actions_with_fast` 对应；IDCT 沿时间轴、使用 `ortho` 归一化。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tokenizers::Tokenizer;

use super::config::Pi0FastConfig;

#[derive(Debug, Deserialize)]
struct FastProcessorConfig {
    scale: f64,
    min_token: i32,
    time_horizon: usize,
    action_dim: usize,
    vocab_size: usize,
}

/// 解码生成的 PaliGemma token 所需的两个分词器与 FAST 参数。
pub(super) struct Pi0FastTokenizer {
    text: Tokenizer,
    fast: Tokenizer,
    action_prefix: Vec<String>,
    scale: f64,
    min_token: i32,
    horizon: usize,
    action_dim: usize,
    fast_skip_tokens: usize,
}

impl Pi0FastTokenizer {
    pub(super) fn load(text_dir: &Path, fast_dir: &Path, cfg: &Pi0FastConfig) -> Result<Self> {
        let text = Tokenizer::from_file(text_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("loading PaliGemma tokenizer: {e}"))?;
        let fast = Tokenizer::from_file(fast_dir.join("bpe_tokenizer/tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("loading FAST BPE tokenizer: {e}"))?;
        let processor: FastProcessorConfig = serde_json::from_slice(
            &std::fs::read(fast_dir.join("processor_config.json"))
                .context("reading FAST processor_config.json")?,
        )
        .context("parsing FAST processor_config.json")?;
        ensure!(
            processor.time_horizon == cfg.n_action_steps,
            "FAST time_horizon {} disagrees with n_action_steps {}",
            processor.time_horizon,
            cfg.n_action_steps
        );
        ensure!(
            processor.action_dim == cfg.action_dim(),
            "FAST action_dim {} disagrees with config action dim {}",
            processor.action_dim,
            cfg.action_dim()
        );
        ensure!(
            processor.vocab_size == fast.get_vocab_size(false),
            "FAST vocab_size {} disagrees with tokenizer vocabulary",
            processor.vocab_size
        );
        ensure!(
            processor.scale.is_finite() && processor.scale != 0.0,
            "FAST scale must be finite and nonzero"
        );
        let prefix_ids = text
            .encode("Action: ", false)
            .map_err(|e| anyhow::anyhow!("encoding action prefix: {e}"))?;
        let action_prefix = prefix_ids
            .get_ids()
            .iter()
            .map(|id| {
                text.id_to_token(*id)
                    .with_context(|| format!("action prefix token {id} missing"))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            text.get_vocab_size(false) > cfg.fast_skip_tokens,
            "fast_skip_tokens exceeds the text vocabulary"
        );
        ensure!(
            text.token_to_id("|").is_some() && text.token_to_id("<bos>").is_some(),
            "PaliGemma tokenizer lacks the action terminator or BOS token"
        );
        Ok(Self {
            text,
            fast,
            action_prefix,
            scale: processor.scale,
            min_token: processor.min_token,
            horizon: processor.time_horizon,
            action_dim: processor.action_dim,
            fast_skip_tokens: cfg.fast_skip_tokens,
        })
    }

    pub(super) fn end_of_action(&self) -> usize {
        self.text
            .token_to_id("|")
            .expect("validated action terminator") as usize
    }

    pub(super) fn bos(&self) -> usize {
        self.text.token_to_id("<bos>").expect("validated BOS token") as usize
    }

    /// 把生成的 PaliGemma token 序列还原为 `[n_action_steps, action_dim]` 动作。
    pub(super) fn decode(&self, generated: &[usize]) -> Result<Vec<f32>> {
        let mut tokens = generated
            .iter()
            .map(|id| {
                self.text
                    .id_to_token(u32::try_from(*id)?)
                    .with_context(|| format!("generated token {id} missing from vocabulary"))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(end) = tokens.iter().position(|token| token == "|") {
            tokens.truncate(end);
        }
        if !self.action_prefix.is_empty() {
            let length = self.action_prefix.len();
            let mut index = 0;
            while index + length <= tokens.len() {
                if tokens[index..index + length] == self.action_prefix {
                    tokens.drain(index..index + length);
                } else {
                    index += 1;
                }
            }
        }
        // 官方用 HF 的 `vocab_size`（不含 added tokens）做映射。
        let vocabulary = self.text.get_vocab_size(false) as i64;
        let mut action_ids = Vec::with_capacity(tokens.len());
        for token in &tokens {
            let id = self
                .text
                .token_to_id(token)
                .with_context(|| format!("token {token:?} missing from vocabulary"))?
                as i64;
            let action = vocabulary - 1 - self.fast_skip_tokens as i64 - id;
            // 官方把全部 token 交给 BPE decode；不在 FAST 词表内的 id 会被静默忽略。
            if (0..self.fast.get_vocab_size(false) as i64).contains(&action) {
                action_ids.push(action as u32);
            }
        }
        let decoded = self
            .fast
            .decode(&action_ids, false)
            .map_err(|e| anyhow::anyhow!("decoding FAST tokens: {e}"))?;
        let mut coefficients: Vec<f64> = decoded
            .chars()
            .map(|character| f64::from(character as i64 as i32 + self.min_token))
            .collect();
        let expected = self.horizon * self.action_dim;
        coefficients.resize(expected, 0.0);
        coefficients.truncate(expected);
        let coefficients: Vec<f64> = coefficients
            .into_iter()
            .map(|value| value / self.scale)
            .collect();
        Ok(idct_ortho(&coefficients, self.horizon, self.action_dim))
    }
}

/// 沿列（时间轴）做正交归一化的 IDCT-II。
fn idct_ortho(coefficients: &[f64], rows: usize, columns: usize) -> Vec<f32> {
    let n = rows as f64;
    let first = 1.0 / n.sqrt();
    let rest = (2.0 / n).sqrt();
    let mut output = vec![0.0f32; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            let mut sum = 0.0f64;
            for k in 1..rows {
                let angle = std::f64::consts::PI * k as f64 * (2 * row + 1) as f64 / (2.0 * n);
                sum += coefficients[k * columns + column] * angle.cos();
            }
            output[row * columns + column] = (coefficients[column] * first + rest * sum) as f32;
        }
    }
    output
}
