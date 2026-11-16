//! BART 分词器：固定长度、右侧补齐，与官方 `tokenizer_processor` 一致。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use tokenizers::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection,
    TruncationParams,
};

pub(super) struct XvlaTokenizer {
    tokenizer: Tokenizer,
    max_length: usize,
}

impl XvlaTokenizer {
    pub(super) fn load(
        dir: &Path,
        max_length: usize,
        padding: &str,
        padding_side: &str,
    ) -> Result<Self> {
        ensure!(max_length > 0, "tokenizer max_length must be positive");
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|error| {
            anyhow::anyhow!("loading {}: {error}", dir.join("tokenizer.json").display())
        })?;
        // ModelScope 的 BART 镜像缺 special_tokens_map.json；tokenizer.json 已声明 <pad>。
        let pad_id = tokenizer
            .token_to_id("<pad>")
            .context("BART tokenizer vocabulary has no <pad>")?;
        let direction = match padding_side {
            "right" => PaddingDirection::Right,
            "left" => PaddingDirection::Left,
            other => anyhow::bail!("unsupported tokenizer padding_side={other}"),
        };
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                direction: TruncationDirection::Right,
                ..Default::default()
            }))
            .map_err(|error| anyhow::anyhow!("configuring tokenizer truncation: {error}"))?;
        let strategy = match padding {
            "max_length" => PaddingStrategy::Fixed(max_length),
            "longest" => PaddingStrategy::BatchLongest,
            other => anyhow::bail!("unsupported tokenizer padding={other}"),
        };
        tokenizer.with_padding(Some(PaddingParams {
            strategy,
            direction,
            pad_id,
            pad_token: "<pad>".into(),
            ..Default::default()
        }));
        Ok(Self {
            tokenizer,
            max_length,
        })
    }

    /// 返回 `(input_ids, attention_mask)`，长度固定为 `max_length`。
    pub(super) fn encode(&self, task: &str) -> Result<(Vec<i64>, Vec<bool>)> {
        let encoding = self
            .tokenizer
            .encode(task, true)
            .map_err(|error| anyhow::anyhow!("tokenizing task: {error}"))?;
        ensure!(
            encoding.len() == self.max_length,
            "tokenizer produced {} tokens, expected {}",
            encoding.len(),
            self.max_length
        );
        let ids = encoding.get_ids().iter().map(|id| i64::from(*id)).collect();
        let mask = encoding
            .get_attention_mask()
            .iter()
            .map(|value| *value != 0)
            .collect();
        Ok((ids, mask))
    }
}
