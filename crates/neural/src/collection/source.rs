//! Build and runtime platform facts captured when the neural crate is compiled.

use std::mem;

/// Build facts captured when the neural crate was compiled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildInfo {
    /// Neural crate package version.
    pub package_version: String,
    /// Full Git commit, when available.
    pub git_commit: Option<String>,
    /// Whether Git could be queried at build time.
    pub git_available: bool,
    /// Whether the source tree had uncommitted changes at build time.
    pub git_dirty: bool,
    /// First line of `rustc --version`, when available.
    pub rustc_version: Option<String>,
    /// Cargo profile (`debug`, `release`, or a custom name).
    pub profile: String,
    /// Compiler optimization level recorded by Cargo.
    pub opt_level: String,
    /// Cargo target triple.
    pub target: String,
    /// Whether debug assertions were enabled.
    pub debug_assertions: bool,
}

/// Returns the current binary's compile-time build facts.
pub fn build_info() -> BuildInfo {
    let git_commit = option_env!("BC_GIT_COMMIT")
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let rustc_version = option_env!("BC_RUSTC_VERSION")
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    BuildInfo {
        package_version: env!("CARGO_PKG_VERSION").to_owned(),
        git_commit,
        git_available: option_env!("BC_GIT_AVAILABLE") == Some("1"),
        git_dirty: option_env!("BC_GIT_DIRTY") != Some("0"),
        rustc_version,
        profile: option_env!("BC_BUILD_PROFILE")
            .unwrap_or("unknown")
            .to_owned(),
        opt_level: option_env!("BC_BUILD_OPT_LEVEL")
            .unwrap_or("unknown")
            .to_owned(),
        target: option_env!("BC_BUILD_TARGET")
            .unwrap_or("unknown")
            .to_owned(),
        debug_assertions: cfg!(debug_assertions),
    }
}

/// Runtime platform facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentInfo {
    /// Operating system name.
    pub os: String,
    /// Target architecture.
    pub arch: String,
    /// Operating-system family.
    pub family: String,
    /// Useful parallelism reported by the standard library.
    pub available_parallelism: usize,
    /// Pointer width in bits.
    pub pointer_width: u32,
}

/// Returns the current process environment facts.
pub fn environment_info() -> EnvironmentInfo {
    EnvironmentInfo {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        family: std::env::consts::FAMILY.to_owned(),
        available_parallelism: std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1),
        pointer_width: (mem::size_of::<usize>() * 8) as u32,
    }
}
