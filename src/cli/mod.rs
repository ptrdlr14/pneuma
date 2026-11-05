//! 命令行入口：常见启动参数直接覆盖 TOML 部署配置。

mod serve;

use clap::{Parser, Subcommand, ValueEnum};

use crate::policy::PolicyKind;

pub use serve::ServeArgs;

/// 策略推理服务。
#[derive(Debug, Parser)]
#[command(name = "pneuma", version, about = "Burn 策略运行时")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// 启动策略推理服务
    Serve(ServeArgs),
}

impl ValueEnum for PolicyKind {
    fn value_variants<'a>() -> &'a [Self] {
        &PolicyKind::ALL
    }

    fn to_possible_value(&self) -> Option<clap::builder::PossibleValue> {
        Some(clap::builder::PossibleValue::new(self.as_str()))
    }
}
