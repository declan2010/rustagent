use anyhow::{Result, anyhow, bail};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Friendly local model ID for the Swift-Qwen4 IQ2_S copy served by Magnitude.
/// Magnitude identifies local models by the trailing hash; the readable name
/// part is decorative, so a nicer alias can be used in the UI and API calls.
pub const MAGNITUDE_SWIFT_MODEL: &str = "local:swift-qwen4-iq2_s:b1badf6c0fc9";
const MAGNITUDE_SWIFT_CANONICAL: &str = "local:src-iq2_s:b1badf6c0fc9";

/// Maps Magnitude's canonical `Src` model ID to the friendlier alias (same hash).
pub fn magnitude_model_alias(id: &str) -> &str {
    if id == MAGNITUDE_SWIFT_CANONICAL {
        MAGNITUDE_SWIFT_MODEL
    } else {
        id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionMode {
    Auto,
    Ask,
    Off,
}

impl PermissionMode {
    pub fn parse(value: Option<&str>, name: &str, fallback: &str) -> Result<Self> {
        let normalized = value.unwrap_or(fallback).trim();
        match normalized {
            "auto" => Ok(Self::Auto),
            "ask" => Ok(Self::Ask),
            "off" => Ok(Self::Off),
            _ => bail!("{name} must be lowercase: auto, ask, or off."),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ask => "ask",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EndpointProfile {
    Ollama,
    StrataLocal,
    Unsloth,
    OpenRouter,
    Cloudflare,
    OpenCodeGo,
    Magnitude,
}

impl EndpointProfile {
    /// Profiles in the order shown by the terminal `/endpoint` selector and
    /// the desktop GUI endpoint menu.
    pub const ALL: [EndpointProfile; 7] = [
        Self::Ollama,
        Self::StrataLocal,
        Self::Unsloth,
        Self::OpenRouter,
        Self::OpenCodeGo,
        Self::Cloudflare,
        Self::Magnitude,
    ];

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_lowercase().as_str() {
            "ollama" | "1" => Ok(Self::Ollama),
            "strata" | "2" => Ok(Self::StrataLocal),
            "unsloth" | "3" => Ok(Self::Unsloth),
            "openrouter" | "4" => Ok(Self::OpenRouter),
            "opencode-go" | "oc-go" | "5" => Ok(Self::OpenCodeGo),
            "cloudflare" | "6" => Ok(Self::Cloudflare),
            "magnitude" | "mag" | "7" => Ok(Self::Magnitude),
            _ => bail!(
                "Unknown endpoint profile `{value}`. Use ollama, strata, unsloth, openrouter, opencode-go, cloudflare or magnitude."
            ),
        }
    }

    pub fn from_endpoint(endpoint: &str) -> Self {
        profile_of_url(endpoint).unwrap_or(Self::Ollama)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::Unsloth => "unsloth",
            Self::OpenRouter => "openrouter",
            Self::Cloudflare => "cloudflare",
            Self::StrataLocal => "strata",
            Self::OpenCodeGo => "opencode-go",
            Self::Magnitude => "magnitude",
        }
    }

    /// Environment variable that holds this profile's base URL.
    pub fn base_url_env_key(self) -> &'static str {
        match self {
            Self::Ollama => "RUSTAGENT_OLLAMA_BASE_URL",
            Self::StrataLocal => "RUSTAGENT_STRATA_BASE_URL",
            Self::Unsloth => "RUSTAGENT_UNSLOTH_BASE_URL",
            Self::OpenRouter => "RUSTAGENT_OPENROUTER_BASE_URL",
            Self::Cloudflare => "RUSTAGENT_CLOUDFLARE_BASE_URL",
            Self::OpenCodeGo => "RUSTAGENT_OPENCODE_GO_BASE_URL",
            Self::Magnitude => "RUSTAGENT_MAGNITUDE_BASE_URL",
        }
    }

    /// Provider URL used when neither the profile variable nor a matching
    /// `OPENAI_BASE_URL` is set. Cloud providers have one fixed public API, so
    /// their URL stays as a fallback; local servers (ollama, strata, unsloth,
    /// magnitude) and Cloudflare (whose path carries the account id) have
    /// none: their address lives in `RUSTAGENT_<PROFILE>_BASE_URL`, so pointing
    /// RustAgent at `127.0.0.1` or at another machine on the LAN is an
    /// environment change, never a rebuild.
    pub fn default_base_url(self) -> Option<&'static str> {
        match self {
            Self::OpenRouter => Some("https://openrouter.ai/api/v1"),
            Self::OpenCodeGo => Some("https://opencode.ai/inference/go/openai/v1"),
            Self::Ollama | Self::StrataLocal | Self::Unsloth | Self::Cloudflare | Self::Magnitude => {
                None
            }
        }
    }

    pub fn api_key(self) -> &'static str {
        "ollama"
    }

    /// Environment variable that holds the bearer token for this profile.
    /// Local servers accept the literal `ollama`; the remote providers read a
    /// dedicated key so switching profiles does not overwrite `OPENAI_API_KEY`.
    pub fn api_key_env(self) -> &'static str {
        match self {
            Self::OpenRouter => "RUSTAGENT_OPENROUTER_KEY",
            Self::Cloudflare => "RUSTAGENT_CLOUDFLARE_KEY",
            // Clave compartida Zen + Go, canonical de openclaw.
            Self::OpenCodeGo => "OPENCODE_API_KEY",
            _ => "OPENAI_API_KEY",
        }
    }

    /// Remote (cloud) providers: their keys live in dedicated env vars and the
    /// native Ollama-style controls must not be sent.
    pub fn is_remote(self) -> bool {
        matches!(
            self,
            Self::OpenRouter | Self::Cloudflare | Self::OpenCodeGo
        )
    }

    pub fn default_think(self) -> Option<String> {
        match self {
            Self::Ollama => Some("low".to_string()),
            Self::Unsloth | Self::OpenRouter | Self::Cloudflare => None,
            // rustingstrata serve no soporta `think` de Ollama: el modo de
            // razonamiento lo maneja su propio template/draft.
            Self::StrataLocal => None,
            // OpenCode Go: controles de razonamiento no confirmados; sin think
            // de Ollama.
            Self::OpenCodeGo => None,
            // Magnitude defaults to reasoning_effort=high on the server; off
            // keeps the measured fast path (~28 tok/s with DFlash2).
            Self::Magnitude => Some("false".to_string()),
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Ollama => "qwen3.5:9b",
            Self::Unsloth => "bartowski/RadixArk_DaisyRose-27B-GGUF",
            Self::OpenRouter => "nvidia/nemotron-3-ultra-550b-a55b:free",
            Self::Cloudflare => "@cf/google/gemma-4-26b-a4b-it",
            // El id que rustingstrata serve anuncia en /v1/models.
            Self::StrataLocal => "Swift-Qwen4-35B-A3B-IQ2_S",
            // El default que openclaw usa en su agente main.
            Self::OpenCodeGo => "deepseek-v4.1-flash",
            // Swift-Qwen4-35B-A3B IQ2_S with the DFlash2 drafter in Magnitude.
            Self::Magnitude => MAGNITUDE_SWIFT_MODEL,
        }
    }

    pub fn model_env_key(self) -> &'static str {
        match self {
            Self::Ollama => "RUSTAGENT_OLLAMA_MODEL",
            Self::Unsloth => "RUSTAGENT_UNSLOTH_MODEL",
            Self::OpenRouter => "RUSTAGENT_OPENROUTER_MODEL",
            Self::Cloudflare => "RUSTAGENT_CLOUDFLARE_MODEL",
            Self::StrataLocal => "RUSTAGENT_STRATA_MODEL",
            Self::OpenCodeGo => "RUSTAGENT_OPENCODE_GO_MODEL",
            Self::Magnitude => "RUSTAGENT_MAGNITUDE_MODEL",
        }
    }

    pub fn think_env_key(self) -> &'static str {
        match self {
            Self::Ollama => "OPENAI_OLLAMA_THINK",
            Self::Unsloth => "RUSTAGENT_UNSLOTH_THINK",
            Self::OpenRouter => "RUSTAGENT_OPENROUTER_THINK",
            Self::Cloudflare => "RUSTAGENT_CLOUDFLARE_THINK",
            Self::StrataLocal => "RUSTAGENT_STRATA_THINK",
            Self::OpenCodeGo => "RUSTAGENT_OPENCODE_GO_THINK",
            Self::Magnitude => "RUSTAGENT_MAGNITUDE_THINK",
        }
    }
}

/// Recognizes a profile from a URL. The service's own name in the path or
/// host is checked first, then the conventional port, and finally the cloud
/// provider hosts. Returns `None` for an unrecognized URL.
pub fn profile_of_url(endpoint: &str) -> Option<EndpointProfile> {
    let lower = endpoint.to_lowercase();
    if lower.contains("strata") {
        return Some(EndpointProfile::StrataLocal);
    }
    if lower.contains("unsloth") {
        return Some(EndpointProfile::Unsloth);
    }
    if lower.contains("magnitude") {
        return Some(EndpointProfile::Magnitude);
    }
    if lower.contains("opencode.ai") || lower.contains("opencode-go") {
        return Some(EndpointProfile::OpenCodeGo);
    }
    if lower.contains("openrouter") {
        return Some(EndpointProfile::OpenRouter);
    }
    if lower.contains("cloudflare") {
        return Some(EndpointProfile::Cloudflare);
    }
    if lower.contains(":8085") {
        return Some(EndpointProfile::StrataLocal);
    }
    if lower.contains(":8888") {
        return Some(EndpointProfile::Unsloth);
    }
    if lower.contains(":10100") {
        return Some(EndpointProfile::Magnitude);
    }
    if lower.contains(":11434") || lower.contains("ollama") {
        return Some(EndpointProfile::Ollama);
    }
    None
}

#[derive(Clone, Debug)]
pub struct Config {
    pub endpoint: String,
    pub endpoint_profile: EndpointProfile,
    pub api_key: Option<String>,
    pub model: String,
    pub context_window: u64,
    pub timeout_ms: u64,
    pub max_rounds: usize,
    /// How long recoverable endpoint errors keep retrying
    /// (`OPENAI_RECOVERY_SECONDS`), fed to `endpoint_recovery_delays`.
    pub recovery_seconds: u64,
    /// Cap on generated tokens per response on the native Ollama path
    /// (`OPENAI_NUM_PREDICT`, 0 = unbounded).
    pub num_predict: u64,
    pub ollama_think: Option<String>,
    pub input_modalities: Vec<String>,
    pub terminal_mode: PermissionMode,
    pub skills_mode: PermissionMode,
    pub mcp_mode: PermissionMode,
    /// The `.env` files that contributed values, joined for the banner's
    /// Config row (`.env + ~/.config/rustagent/.env`).
    pub config_files: String,
    pub root: PathBuf,
    pub workspace_name: String,
}

fn parse_env_file(contents: &str) -> HashMap<String, String> {
    let mut values = HashMap::new();
    for (index, line) in contents.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((name, raw)) = trimmed.split_once('=') else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let mut value = raw.trim().to_string();
        if (value.starts_with('"') && value.ends_with('"') && value.len() >= 2)
            || (value.starts_with('\'') && value.ends_with('\'') && value.len() >= 2)
        {
            value = value[1..value.len() - 1].to_string();
        } else if let Some((before, _)) = value.split_once(" #") {
            value = before.trim().to_string();
        }
        values.entry(name.to_string()).or_insert(value);
        let _ = index;
    }
    values
}

/// Process environment wins over `.env`, matching MinAgent's `loadEnvFile` behavior.
fn load_env(path: &Path, env: &mut HashMap<String, String>) -> usize {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return 0;
    };
    let mut inserted = 0;
    for (key, value) in parse_env_file(&contents) {
        // First value loaded wins; a file only counts as a source when it
        // actually contributed a value.
        if !env.contains_key(&key) {
            env.insert(key, value);
            inserted += 1;
        }
    }
    inserted
}

/// A display path with the home directory abbreviated to `~` so the banner's
/// Config row stays short (`~/.config/rustagent/.env`).
fn display_path(path: &Path) -> String {
    if let Some(home) = std::env::var_os("HOME") {
        if let Ok(rest) = path.strip_prefix(Path::new(&home)) {
            return format!("~/{}", rest.display());
        }
    }
    path.display().to_string()
}

fn positive_integer(value: Option<&String>, name: &str, fallback: u64) -> Result<u64> {
    match value.map(|value| value.trim()) {
        None | Some("") => Ok(fallback),
        Some(text) => match text.parse::<u64>() {
            Ok(parsed) if parsed > 0 => Ok(parsed),
            _ => bail!("{name} must be a positive integer."),
        },
    }
}

/// Picks the context window for the resolved endpoint: a cloud endpoint may
/// carry a bigger window (`OPENAI_CONTEXT_WINDOW_CLOUD`; 0 keeps the same
/// window everywhere), while local endpoints always use the base budget.
fn resolve_window_for_endpoint(endpoint: &str, base: u64, cloud: u64) -> u64 {
    if !crate::agent::is_local_endpoint(endpoint) && cloud > 0 {
        cloud
    } else {
        base
    }
}

/// Base/cloud context windows as currently configured in the environment and
/// `.env` files. Used when switching profiles so a cloud window never carries
/// over into a local endpoint (and vice versa).
pub fn context_windows() -> (u64, u64) {
    let (env, _) = merged_env();
    let base = non_negative_integer(
        env.get("OPENAI_CONTEXT_WINDOW"),
        "OPENAI_CONTEXT_WINDOW",
        262_144,
    )
    .unwrap_or(262_144);
    let cloud = non_negative_integer(
        env.get("OPENAI_CONTEXT_WINDOW_CLOUD"),
        "OPENAI_CONTEXT_WINDOW_CLOUD",
        0,
    )
    .unwrap_or(0);
    (base, cloud)
}

fn non_negative_integer(value: Option<&String>, name: &str, fallback: u64) -> Result<u64> {
    match value.map(|value| value.trim()) {
        None | Some("") => Ok(fallback),
        Some(text) => match text.parse::<u64>() {
            Ok(parsed) => Ok(parsed),
            _ => bail!("{name} must be a non-negative integer (0 disables timeouts)."),
        },
    }
}

fn parse_ollama_think(value: Option<&String>) -> Result<Option<String>> {
    let Some(raw) = value
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let normalized = raw.to_lowercase();
    // "auto" means: do not send any thinking control. Unsloth then uses the
    // model's load-time default; Ollama falls back to its template default.
    if normalized == "auto" {
        return Ok(None);
    }
    let mapped = match normalized.as_str() {
        "off" | "no" | "none" => "false",
        "on" | "yes" => "true",
        other => other,
    };
    let allowed = ["false", "true", "low", "medium", "high", "xhigh", "max"];
    if !allowed.contains(&mapped) {
        bail!(
            "OPENAI_OLLAMA_THINK must be one of: {} (aliases: off, on, no, yes).",
            allowed.join(", ")
        );
    }
    Ok(Some(mapped.to_string()))
}

fn parse_input_modalities(value: Option<&String>) -> Result<Vec<String>> {
    let raw = value
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .unwrap_or("text,image");
    let mut modalities: Vec<String> = raw
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|item| !item.is_empty())
        .map(|item| item.to_lowercase())
        .collect();
    modalities.dedup();
    if !modalities.iter().any(|item| item == "text")
        || modalities
            .iter()
            .any(|item| item != "text" && item != "image")
    {
        bail!("OPENAI_INPUT must include text and only supports the values text,image.");
    }
    Ok(modalities)
}

fn make_endpoint(base_url: &str) -> Result<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        bail!("OPENAI_BASE_URL must be a valid HTTP or HTTPS URL.");
    }
    if trimmed.ends_with("/chat/completions") {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("{trimmed}/chat/completions"))
    }
}

/// Validates that `base_url` looks like an HTTP(S) origin, so a typo in a
/// `*_BASE_URL` variable fails at startup with a clear message instead of
/// producing a confusing connection error later.
fn validate_base_url(name: &str, base_url: &str) -> Result<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(rest) = rest else {
        bail!("{name} must be a valid HTTP or HTTPS URL.");
    };
    if rest.is_empty() || rest.starts_with('/') {
        bail!("{name} must include a host.");
    }
    Ok(trimmed.to_string())
}

/// Resolves the base URL for `profile` from the environment, never from the
/// source: `RUSTAGENT_<PROFILE>_BASE_URL` wins, then `OPENAI_BASE_URL` when it
/// points at the same server as the profile (port marker or provider host),
/// then the provider's built-in URL for cloud profiles that have one.
fn resolve_profile_base_url(
    profile: EndpointProfile,
    env: &HashMap<String, String>,
) -> Result<Option<String>> {
    let var = profile.base_url_env_key();
    for name in [var, "OPENAI_BASE_URL"] {
        let Some(value) = env
            .get(name)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
        else {
            continue;
        };
        let normalized = validate_base_url(name, value)?;
        if name == "OPENAI_BASE_URL"
            && profile_marker(profile).is_some()
            && !url_matches_profile(profile, &normalized)
        {
            continue;
        }
        return Ok(Some(normalized));
    }
    Ok(profile.default_base_url().map(str::to_string))
}

/// Marker used to recognize a profile inside an already configured URL: the
/// service's default port, or the provider's host for cloud profiles.
fn profile_marker(profile: EndpointProfile) -> Option<&'static str> {
    match profile {
        EndpointProfile::Ollama => Some(":11434"),
        EndpointProfile::StrataLocal => Some(":8085"),
        EndpointProfile::Unsloth => Some(":8888"),
        EndpointProfile::Magnitude => Some(":10100"),
        EndpointProfile::OpenRouter => Some("openrouter.ai"),
        EndpointProfile::OpenCodeGo => Some("opencode.ai"),
        EndpointProfile::Cloudflare => Some("cloudflare.com"),
    }
}

fn url_matches_profile(profile: EndpointProfile, url: &str) -> bool {
    let lower = url.to_lowercase();
    if let Some(marker) = profile_marker(profile) {
        if lower.contains(marker) {
            return true;
        }
    }
    EndpointProfile::from_endpoint(url) == profile
}

/// Resolved base URL per profile for the current environment (process, project
/// `.env`, user config, binary `.env`). Profiles whose URL is missing come back
/// as absent; the selectors use this to show real addresses and to explain
/// what is missing instead of a hardcoded loopback URL.
pub fn profile_base_urls() -> HashMap<EndpointProfile, String> {
    let (env, _) = merged_env();
    EndpointProfile::ALL
        .iter()
        .filter_map(|profile| {
            resolve_profile_base_url(*profile, &env)
                .ok()
                .flatten()
                .map(|url| (*profile, url))
        })
        .collect()
}

/// Base URL for one profile, or `None` when nothing is configured for it.
pub fn profile_base_url(profile: EndpointProfile) -> Option<String> {
    let (env, _) = merged_env();
    resolve_profile_base_url(profile, &env).ok().flatten()
}

/// Chat-completions endpoint for a profile, resolved from the environment.
/// Errors with the variable the user has to set when the profile has no URL.
pub fn profile_chat_endpoint(profile: EndpointProfile) -> Result<String> {
    let base = profile_base_url(profile).ok_or_else(|| {
        anyhow!(
            "No base URL configured for profile {}. Set {} in the environment \
             or in a .env file, or set OPENAI_BASE_URL pointing at that server.",
            profile.as_str(),
            profile.base_url_env_key()
        )
    })?;
    make_endpoint(&base)
}

/// Path to the user-level RustAgent config file (`~/.config/rustagent/.env`).
pub fn global_config_path() -> Option<PathBuf> {
    let config_home = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))?;
    Some(config_home.join("rustagent").join(".env"))
}

/// Persists `OPENAI_MODEL=<model>` in the user config file so the selected model
/// becomes the default for future sessions, matching MinAgent's
/// `persistModelDefault`. Replaces an existing line or appends one.
#[allow(dead_code)]
pub fn persist_model_default(model: &str) -> Result<PathBuf> {
    let path = global_config_path()
        .ok_or_else(|| anyhow!("Could not determine the user config directory."))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| anyhow!("Could not create {}: {error}", parent.display()))?;
    }
    write_model_default(&path, model)?;
    Ok(path)
}

/// Persists the active endpoint profile plus its model. Switching `/endpoint`
/// writes these keys so the next session starts on the same provider and with
/// a model id that is valid there.
pub fn persist_endpoint(
    profile: EndpointProfile,
    model: &str,
    think: Option<&str>,
) -> Result<PathBuf> {
    let path = global_config_path()
        .ok_or_else(|| anyhow!("Could not determine the user config directory."))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| anyhow!("Could not create {}: {error}", parent.display()))?;
    }
    let think_value = think
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .unwrap_or("auto")
        .to_string();
    let mut values = vec![
        ("RUSTAGENT_ENDPOINT_PROFILE", profile.as_str().to_string()),
        ("OPENAI_MODEL", model.to_string()),
        (profile.model_env_key(), model.to_string()),
        (profile.think_env_key(), think_value),
    ];
    // The endpoint itself comes from the environment. Persist the resolved
    // address under the profile's own variable only when it is already
    // configured, so a profile without a URL is never saved as a built-in
    // address.
    if let Some(base) = profile_base_url(profile) {
        values.push((profile.base_url_env_key(), base));
    }
    // Local profiles share the literal `ollama` token. Remote profiles keep
    // their dedicated key variable, so never overwrite `OPENAI_API_KEY` with it.
    if !profile.is_remote() {
        values.push(("OPENAI_API_KEY", profile.api_key().to_string()));
    }
    let mut set = HashSet::new();
    for (key, _) in &values {
        set.insert((*key).to_string());
    }
    write_env_values(&path, &values, &set)?;
    Ok(path)
}

/// Reads the saved model for a profile from the user config file.
pub fn saved_model_for(profile: EndpointProfile) -> Option<String> {
    let path = global_config_path()?;
    let env = parse_env_file(&std::fs::read_to_string(path).ok()?);
    env.get(profile.model_env_key())
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Reads the saved thinking state for a profile. `None` means auto.
pub fn saved_think_for(profile: EndpointProfile) -> Option<String> {
    let path = global_config_path()?;
    let env = parse_env_file(&std::fs::read_to_string(path).ok()?);
    let value = env.get(profile.think_env_key())?;
    parse_ollama_think(Some(value)).ok().flatten()
}

/// Persists only the thinking state for a profile, keeping its model/endpoint.
pub fn persist_think(profile: EndpointProfile, think: Option<&str>) -> Result<PathBuf> {
    let path = global_config_path()
        .ok_or_else(|| anyhow!("Could not determine the user config directory."))?;
    let value = think
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .unwrap_or("auto")
        .to_string();
    let values = [(profile.think_env_key(), value)];
    let replace: HashSet<String> = [profile.think_env_key().to_string()].into_iter().collect();
    write_env_values(&path, &values, &replace)?;
    Ok(path)
}

/// Rewrites `path` so that the `OPENAI_MODEL=` line reflects `model`, preserving
/// every other line. Creates the file if it does not exist.
#[allow(dead_code)]
fn write_model_default(path: &Path, model: &str) -> Result<()> {
    let values = [("OPENAI_MODEL", model.to_string())];
    let replace: HashSet<String> = [("OPENAI_MODEL").to_string()].into_iter().collect();
    write_env_values(path, &values, &replace)
}

/// Rewrites `path` so that each key in `values` reflects its new value,
/// preserving every unrelated line. Creates the file if it does not exist.
fn write_env_values(
    path: &Path,
    values: &[(&str, String)],
    replace: &HashSet<String>,
) -> Result<()> {
    let contents = std::fs::read_to_string(path).unwrap_or_default();
    let mut output = String::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in contents.lines() {
        let key = line
            .split_once('=')
            .map(|(key, _)| key.trim())
            .unwrap_or("");
        if replace.contains(key) {
            if let Some((_, value)) = values.iter().find(|(candidate, _)| *candidate == key) {
                output.push_str(&format!("{key}={value}\n"));
                seen.insert(key.to_string());
                continue;
            }
        }
        output.push_str(line);
        output.push('\n');
    }
    for (key, value) in values {
        if !seen.contains(*key) {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&format!("{key}={value}\n"));
        }
    }
    std::fs::write(path, &output)
        .map_err(|error| anyhow!("Could not write {}: {error}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Merged environment with the same precedence used by `load`: process
/// environment, project `.env`, user config, then `.env` files next to the
/// binary. First value loaded wins.
fn merged_env() -> (HashMap<String, String>, Vec<String>) {
    let mut env: HashMap<String, String> = std::env::vars().collect();
    let mut config_files: Vec<String> = Vec::new();
    if load_env(Path::new(".env"), &mut env) > 0 {
        config_files.push(".env".to_string());
    }
    if let Some(config_home) = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
    {
        let path = config_home.join("rustagent").join(".env");
        if load_env(&path, &mut env) > 0 {
            config_files.push(display_path(&path));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(directory) = exe.parent() {
            let path = directory.join(".env");
            if load_env(&path, &mut env) > 0 {
                config_files.push(display_path(&path));
            }
            if let Some(parent) = directory.parent() {
                let path = parent.join(".env");
                if load_env(&path, &mut env) > 0 {
                    config_files.push(display_path(&path));
                }
            }
        }
    }
    (env, config_files)
}

/// Bearer token for a profile, resolved exactly like `load` does: the
/// profile's dedicated variable first, then `OPENAI_API_KEY`. Local profiles
/// fall back to the literal `ollama` when no variable is set.
pub fn api_key_for(profile: EndpointProfile) -> Option<String> {
    let (env, _) = merged_env();
    env.get(profile.api_key_env())
        .or_else(|| env.get("OPENAI_API_KEY"))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .or_else(|| (!profile.is_remote()).then(|| profile.api_key().to_string()))
}

pub fn load() -> Result<Config> {
    let (env, config_files) = merged_env();

    let configured_endpoint = make_endpoint(
        env.get("OPENAI_BASE_URL")
            .map(String::as_str)
            .unwrap_or("https://api.openai.com/v1"),
    )?;

    let endpoint_profile = match env.get("RUSTAGENT_ENDPOINT_PROFILE") {
        Some(raw) => EndpointProfile::parse(raw)?,
        None => EndpointProfile::from_endpoint(&configured_endpoint),
    };
    // A named profile owns its endpoint, resolved from the environment:
    // `RUSTAGENT_<PROFILE>_BASE_URL` first, then a matching `OPENAI_BASE_URL`,
    // then the provider's built-in URL when it has one. Local profile URLs
    // never live in the source, so choosing between this machine and a server
    // on the LAN (or a tunnel) is a config change, not a rebuild.
    let endpoint = if env.contains_key("RUSTAGENT_ENDPOINT_PROFILE") {
        make_endpoint(
            &resolve_profile_base_url(endpoint_profile, &env)?.ok_or_else(|| {
                anyhow!(
                    "No base URL configured for profile {}. Set {} in the environment \
                     or in a .env file, or set OPENAI_BASE_URL pointing at that server.",
                    endpoint_profile.as_str(),
                    endpoint_profile.base_url_env_key()
                )
            })?,
        )?
    } else {
        configured_endpoint
    };

    let model = env
        .get(endpoint_profile.model_env_key())
        .or_else(|| env.get("OPENAI_MODEL"))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let Some(model) = model else {
        bail!(
            "Set OPENAI_MODEL or {} to the model identifier available on your endpoint \
             (environment, project .env, or ~/.config/rustagent/.env).",
            endpoint_profile.model_env_key()
        );
    };

    let root = std::fs::canonicalize(std::env::current_dir()?)
        .unwrap_or_else(|_| std::env::current_dir().unwrap());
    let workspace_name = root
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "workspace".to_string());

    let base_window = positive_integer(
        env.get("OPENAI_CONTEXT_WINDOW"),
        "OPENAI_CONTEXT_WINDOW",
        262_144,
    )?;
    // A cloud endpoint can carry a much bigger window: prefill runs on the
    // server there, so the local hardware budget does not apply
    // (`OPENAI_CONTEXT_WINDOW_CLOUD`; 0 keeps the same window everywhere).
    let cloud_window = non_negative_integer(
        env.get("OPENAI_CONTEXT_WINDOW_CLOUD"),
        "OPENAI_CONTEXT_WINDOW_CLOUD",
        0,
    )?;
    let context_window = resolve_window_for_endpoint(&endpoint, base_window, cloud_window);

    Ok(Config {
        endpoint,
        endpoint_profile,
        api_key: env
            .get(endpoint_profile.api_key_env())
            .or_else(|| env.get("OPENAI_API_KEY"))
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .or_else(|| {
                (!endpoint_profile.is_remote()).then(|| endpoint_profile.api_key().to_string())
            }),
        model,
        context_window,
        timeout_ms: non_negative_integer(env.get("OPENAI_TIMEOUT_MS"), "OPENAI_TIMEOUT_MS", 0)?,
        max_rounds: positive_integer(env.get("OPENAI_MAX_ROUNDS"), "OPENAI_MAX_ROUNDS", 32)?
            as usize,
        recovery_seconds: positive_integer(
            env.get("OPENAI_RECOVERY_SECONDS"),
            "OPENAI_RECOVERY_SECONDS",
            crate::openai::DEFAULT_ENDPOINT_RECOVERY_SECONDS,
        )?,
        num_predict: non_negative_integer(
            env.get("OPENAI_NUM_PREDICT"),
            "OPENAI_NUM_PREDICT",
            crate::openai::DEFAULT_NUM_PREDICT,
        )?,
        ollama_think: match endpoint_profile {
            EndpointProfile::Unsloth
            | EndpointProfile::OpenRouter
            | EndpointProfile::Cloudflare
            | EndpointProfile::StrataLocal
            | EndpointProfile::OpenCodeGo
            | EndpointProfile::Magnitude => {
                let saved = env.get(endpoint_profile.think_env_key());
                parse_ollama_think(saved)?
            }
            EndpointProfile::Ollama => {
                let think_value = env
                    .get(EndpointProfile::Ollama.think_env_key())
                    .cloned()
                    .unwrap_or_else(|| "low".to_string());
                parse_ollama_think(Some(&think_value))?
            }
        },
        input_modalities: parse_input_modalities(env.get("OPENAI_INPUT"))?,
        terminal_mode: PermissionMode::parse(
            env.get("TERMINAL_MODE").map(String::as_str),
            "TERMINAL_MODE",
            "ask",
        )?,
        skills_mode: PermissionMode::parse(
            env.get("SKILLS_MODE").map(String::as_str),
            "SKILLS_MODE",
            "off",
        )?,
        mcp_mode: PermissionMode::parse(
            env.get("MCP_MODE").map(String::as_str),
            "MCP_MODE",
            "off",
        )?,
        config_files: config_files.join(" + "),
        root,
        workspace_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_normalization_appends_chat_completions() {
        assert_eq!(
            make_endpoint("http://127.0.0.1:11434/v1").unwrap(),
            "http://127.0.0.1:11434/v1/chat/completions"
        );
        assert_eq!(
            make_endpoint("https://api.example.com/v1/").unwrap(),
            "https://api.example.com/v1/chat/completions"
        );
        assert_eq!(
            make_endpoint("https://api.example.com/v1/chat/completions").unwrap(),
            "https://api.example.com/v1/chat/completions"
        );
        assert!(make_endpoint("ftp://example.com").is_err());
    }

    #[test]
    fn load_env_counts_only_the_values_a_file_actually_contributed() {
        use tempfile::TempDir;
        let dir = TempDir::new().expect("temp dir");
        let path = dir.path().join(".env");
        std::fs::write(&path, "A=1\nB=2\n").expect("seed");
        let mut env: std::collections::HashMap<String, String> =
            [("A".to_string(), "from process".to_string())]
                .into_iter()
                .collect();
        // A is already taken by the process environment; only B counts.
        assert_eq!(load_env(&path, &mut env), 1);
        assert_eq!(env.get("A").unwrap(), "from process");
        assert_eq!(env.get("B").unwrap(), "2");
        // A second pass contributes nothing: first value loaded wins.
        assert_eq!(load_env(&path, &mut env), 0);
        // A missing file is not a source.
        assert_eq!(load_env(&dir.path().join("nope"), &mut env), 0);
    }

    #[test]
    fn display_path_abbreviates_the_home_directory() {
        let home = std::path::PathBuf::from(
            std::env::var("HOME").unwrap_or_else(|_| "/home/tester".to_string()),
        );
        let path = home.join(".config").join("rustagent").join(".env");
        assert_eq!(display_path(&path), "~/.config/rustagent/.env");
        assert_eq!(
            display_path(std::path::Path::new("/opt/project/.env")),
            "/opt/project/.env"
        );
    }

    #[test]
    fn max_rounds_defaults_to_32_and_requires_a_positive_integer() {
        // The default matches MinAgent's MAX_TOOL_ROUNDS.
        assert_eq!(positive_integer(None, "OPENAI_MAX_ROUNDS", 32).unwrap(), 32);
        assert_eq!(
            positive_integer(Some(&"8".to_string()), "OPENAI_MAX_ROUNDS", 32).unwrap(),
            8
        );
        // Zero, negatives, and garbage are rejected so a turn can never
        // start with an empty round budget.
        assert!(positive_integer(Some(&"0".to_string()), "OPENAI_MAX_ROUNDS", 32).is_err());
        assert!(positive_integer(Some(&"-4".to_string()), "OPENAI_MAX_ROUNDS", 32).is_err());
        assert!(positive_integer(Some(&"many".to_string()), "OPENAI_MAX_ROUNDS", 32).is_err());
        // Empty falls back to the default like every other setting.
        assert_eq!(
            positive_integer(Some(&"".to_string()), "OPENAI_MAX_ROUNDS", 32).unwrap(),
            32
        );
    }

    #[test]
    fn context_window_switches_to_the_cloud_budget_on_cloud_endpoints() {
        // Local endpoints always run on the base budget, whatever the cloud
        // override says: prefill speed is the local constraint.
        assert_eq!(
            resolve_window_for_endpoint(
                "http://127.0.0.1:11434/v1/chat/completions",
                32_768,
                131_072
            ),
            32_768
        );
        assert_eq!(
            resolve_window_for_endpoint(
                "http://localhost:11434/v1/chat/completions",
                32_768,
                131_072
            ),
            32_768
        );
        // Cloud endpoints take the override when one is set...
        assert_eq!(
            resolve_window_for_endpoint(
                "https://api.openai.com/v1/chat/completions",
                32_768,
                131_072
            ),
            131_072
        );
        // ...and keep the base budget when the override is zero (unset).
        assert_eq!(
            resolve_window_for_endpoint("https://api.openai.com/v1/chat/completions", 32_768, 0),
            32_768
        );
    }

    #[test]
    fn num_predict_defaults_to_a_generous_cap_zero_means_unbounded() {
        // 8192 generated tokens let a model think and write a solid answer
        // while a runaway loop dies after minutes instead of streaming
        // forever: Ollama's context shift would otherwise recycle the window.
        assert_eq!(
            non_negative_integer(
                None,
                "OPENAI_NUM_PREDICT",
                crate::openai::DEFAULT_NUM_PREDICT
            )
            .unwrap(),
            8192
        );
        assert_eq!(
            non_negative_integer(
                Some(&"16384".to_string()),
                "OPENAI_NUM_PREDICT",
                crate::openai::DEFAULT_NUM_PREDICT
            )
            .unwrap(),
            16384
        );
        // Explicit zero restores the previous unbounded behaviour.
        assert_eq!(
            non_negative_integer(
                Some(&"0".to_string()),
                "OPENAI_NUM_PREDICT",
                crate::openai::DEFAULT_NUM_PREDICT
            )
            .unwrap(),
            0
        );
        assert!(
            non_negative_integer(
                Some(&"-1".to_string()),
                "OPENAI_NUM_PREDICT",
                crate::openai::DEFAULT_NUM_PREDICT
            )
            .is_err()
        );
    }

    #[test]
    fn recovery_seconds_defaults_to_the_endpoint_recovery_window() {
        // 240s is 4-5 short retries plus minute-long waits, enough for Ollama
        // to reload a crashed runner without surfacing the failure to the user.
        assert_eq!(
            positive_integer(
                None,
                "OPENAI_RECOVERY_SECONDS",
                crate::openai::DEFAULT_ENDPOINT_RECOVERY_SECONDS
            )
            .unwrap(),
            240
        );
        assert_eq!(
            positive_integer(
                Some(&"600".to_string()),
                "OPENAI_RECOVERY_SECONDS",
                crate::openai::DEFAULT_ENDPOINT_RECOVERY_SECONDS
            )
            .unwrap(),
            600
        );
        assert!(
            positive_integer(
                Some(&"0".to_string()),
                "OPENAI_RECOVERY_SECONDS",
                crate::openai::DEFAULT_ENDPOINT_RECOVERY_SECONDS
            )
            .is_err()
        );
        assert!(
            positive_integer(
                Some(&"nope".to_string()),
                "OPENAI_RECOVERY_SECONDS",
                crate::openai::DEFAULT_ENDPOINT_RECOVERY_SECONDS
            )
            .is_err()
        );
    }

    #[test]
    fn env_file_parsing_handles_quotes_comments_and_precedence() {
        let parsed = parse_env_file("A=1\nB=\"two words\"\nC=three # comment\n# skip\nD=\n");
        assert_eq!(parsed.get("A").unwrap(), "1");
        assert_eq!(parsed.get("B").unwrap(), "two words");
        assert_eq!(parsed.get("C").unwrap(), "three");
        assert_eq!(parsed.get("D").unwrap(), "");
    }

    #[test]
    fn persist_model_default_replaces_or_appends() {
        use tempfile::TempDir;
        let dir = TempDir::new().expect("temp dir");
        let path = dir.path().join(".env");

        // No file yet: the line is appended and the file created.
        write_model_default(&path, "qwen3:0.6b").expect("write new");
        let written = std::fs::read_to_string(&path).expect("read");
        assert!(written.contains("OPENAI_MODEL=qwen3:0.6b\n"));

        // Existing file with a different model: the line is replaced, others preserved.
        std::fs::write(
            &path,
            "OPENAI_BASE_URL=http://x/v1\nOPENAI_MODEL=old:1b\nOPENAI_API_KEY=k\n",
        )
        .expect("seed");
        write_model_default(&path, "qwen3:0.6b").expect("replace");
        let written = std::fs::read_to_string(&path).expect("read");
        let model_lines: Vec<&str> = written
            .lines()
            .filter(|line| line.starts_with("OPENAI_MODEL="))
            .collect();
        assert_eq!(model_lines, ["OPENAI_MODEL=qwen3:0.6b"]);
        assert!(written.contains("OPENAI_BASE_URL=http://x/v1"));
        assert!(written.contains("OPENAI_API_KEY=k"));
    }

    #[test]
    fn think_aliases_are_normalized() {
        let value = |text: &str| Some(text.to_string());
        assert_eq!(
            parse_ollama_think(value("off").as_ref()).unwrap().unwrap(),
            "false"
        );
        assert_eq!(
            parse_ollama_think(value("ON").as_ref()).unwrap().unwrap(),
            "true"
        );
        assert_eq!(
            parse_ollama_think(value("low").as_ref()).unwrap().unwrap(),
            "low"
        );
        assert!(parse_ollama_think(value("extreme").as_ref()).is_err());
    }

    #[test]
    fn permission_modes_validate() {
        assert_eq!(
            PermissionMode::parse(Some("auto"), "TERMINAL_MODE", "ask").unwrap(),
            PermissionMode::Auto
        );
        assert!(PermissionMode::parse(Some("AUTO"), "TERMINAL_MODE", "ask").is_err());
    }

    #[test]
    fn input_modalities_require_text() {
        assert_eq!(
            parse_input_modalities(Some(&"text,image".to_string())).unwrap(),
            vec!["text", "image"]
        );
        assert!(parse_input_modalities(Some(&"image".to_string())).is_err());
        assert!(parse_input_modalities(Some(&"text,audio".to_string())).is_err());
    }

    #[test]
    fn profile_urls_resolve_from_the_environment() {
        let env = |pairs: &[(&str, &str)]| -> std::collections::HashMap<String, String> {
            pairs
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect()
        };
        // The profile's own variable wins and is normalized to a base URL.
        let values = env(&[("RUSTAGENT_OLLAMA_BASE_URL", "http://192.168.2.114:11434/v1/")]);
        assert_eq!(
            resolve_profile_base_url(EndpointProfile::Ollama, &values)
                .unwrap()
                .unwrap(),
            "http://192.168.2.114:11434/v1"
        );
        // Nothing configured for a local profile: no built-in loopback URL.
        assert_eq!(
            resolve_profile_base_url(EndpointProfile::StrataLocal, &values).unwrap(),
            None
        );
        // OPENAI_BASE_URL feeds the matching profile when it points at it.
        let values = env(&[("OPENAI_BASE_URL", "http://192.168.2.114:8085/v1")]);
        assert_eq!(
            resolve_profile_base_url(EndpointProfile::StrataLocal, &values)
                .unwrap()
                .unwrap(),
            "http://192.168.2.114:8085/v1"
        );
        // ...but never leaks into a different profile.
        assert_eq!(
            resolve_profile_base_url(EndpointProfile::Magnitude, &values).unwrap(),
            None
        );
        // Cloud profiles keep their public API as fallback.
        assert_eq!(
            resolve_profile_base_url(EndpointProfile::OpenRouter, &values)
                .unwrap()
                .unwrap(),
            "https://openrouter.ai/api/v1"
        );
        // A malformed URL in the profile variable is reported, not ignored.
        let values = env(&[("RUSTAGENT_UNSLOTH_BASE_URL", "192.168.2.114:8888/v1")]);
        assert!(resolve_profile_base_url(EndpointProfile::Unsloth, &values).is_err());
    }

    #[test]
    fn profile_of_url_recognizes_names_ports_and_cloud_hosts() {
        assert_eq!(
            profile_of_url("http://192.168.2.114:11434/v1/chat/completions"),
            Some(EndpointProfile::Ollama)
        );
        assert_eq!(
            profile_of_url("http://192.168.2.114:8085/v1/chat/completions"),
            Some(EndpointProfile::StrataLocal)
        );
        assert_eq!(
            profile_of_url("http://192.168.2.114:8888/v1/chat/completions"),
            Some(EndpointProfile::Unsloth)
        );
        assert_eq!(
            profile_of_url("http://192.168.2.114:10100/inference/v1/chat/completions"),
            Some(EndpointProfile::Magnitude)
        );
        assert_eq!(
            profile_of_url("https://openrouter.ai/api/v1"),
            Some(EndpointProfile::OpenRouter)
        );
        assert_eq!(
            profile_of_url("https://opencode.ai/inference/go/openai/v1"),
            Some(EndpointProfile::OpenCodeGo)
        );
        assert_eq!(
            profile_of_url("https://api.cloudflare.com/client/v4/accounts/x/ai/v1"),
            Some(EndpointProfile::Cloudflare)
        );
        assert_eq!(profile_of_url("http://192.168.2.9:7000/v1"), None);
    }

    #[test]
    fn local_profile_urls_have_no_built_in_address() {
        for profile in [
            EndpointProfile::Ollama,
            EndpointProfile::StrataLocal,
            EndpointProfile::Unsloth,
            EndpointProfile::Magnitude,
            EndpointProfile::Cloudflare,
        ] {
            assert_eq!(profile.default_base_url(), None, "{profile:?}");
            assert!(profile.base_url_env_key().starts_with("RUSTAGENT_"));
            assert!(profile.base_url_env_key().ends_with("_BASE_URL"));
        }
    }

    #[test]
    fn cloud_profiles_parse_detect_and_use_dedicated_keys() {
        assert_eq!(
            EndpointProfile::parse("openrouter").unwrap(),
            EndpointProfile::OpenRouter
        );
        assert_eq!(
            EndpointProfile::parse("cloudflare").unwrap(),
            EndpointProfile::Cloudflare
        );
        assert_eq!(
            EndpointProfile::parse("3").unwrap(),
            EndpointProfile::Unsloth
        );
        assert_eq!(
            EndpointProfile::parse("4").unwrap(),
            EndpointProfile::OpenRouter
        );
        assert_eq!(
            EndpointProfile::parse("2").unwrap(),
            EndpointProfile::StrataLocal
        );
        assert_eq!(
            EndpointProfile::parse("5").unwrap(),
            EndpointProfile::OpenCodeGo
        );
        assert_eq!(
            EndpointProfile::from_endpoint("https://openrouter.ai/api/v1/chat/completions"),
            EndpointProfile::OpenRouter
        );
        assert_eq!(
            EndpointProfile::from_endpoint("https://api.cloudflare.com/client/v4/x/ai/v1"),
            EndpointProfile::Cloudflare
        );
        assert_eq!(
            EndpointProfile::OpenRouter.api_key_env(),
            "RUSTAGENT_OPENROUTER_KEY"
        );
        assert_eq!(
            EndpointProfile::Cloudflare.api_key_env(),
            "RUSTAGENT_CLOUDFLARE_KEY"
        );
        assert_eq!(EndpointProfile::Ollama.api_key_env(), "OPENAI_API_KEY");
        assert!(EndpointProfile::OpenRouter.is_remote());
        assert!(!EndpointProfile::Ollama.is_remote());
    }

    #[test]
    fn magnitude_profile_parses_detects_and_uses_local_defaults() {
        assert_eq!(
            EndpointProfile::parse("magnitude").unwrap(),
            EndpointProfile::Magnitude
        );
        assert_eq!(
            EndpointProfile::parse("MAG").unwrap(),
            EndpointProfile::Magnitude
        );
        assert_eq!(
            EndpointProfile::parse("7").unwrap(),
            EndpointProfile::Magnitude
        );
        assert_eq!(
            EndpointProfile::from_endpoint(
                "http://127.0.0.1:10100/inference/v1/chat/completions"
            ),
            EndpointProfile::Magnitude
        );
        assert_eq!(
            EndpointProfile::from_endpoint("http://localhost:10100/inference/v1"),
            EndpointProfile::Magnitude
        );
        assert_eq!(
            EndpointProfile::Magnitude.as_str(),
            "magnitude"
        );
        // Local profile URLs come from the environment, never from the source.
        assert_eq!(
            EndpointProfile::Magnitude.base_url_env_key(),
            "RUSTAGENT_MAGNITUDE_BASE_URL"
        );
        assert_eq!(EndpointProfile::Magnitude.default_base_url(), None);
        assert_eq!(
            EndpointProfile::Magnitude.default_model(),
            MAGNITUDE_SWIFT_MODEL
        );
        assert_eq!(
            MAGNITUDE_SWIFT_MODEL,
            "local:swift-qwen4-iq2_s:b1badf6c0fc9"
        );
        assert_eq!(
            magnitude_model_alias("local:src-iq2_s:b1badf6c0fc9"),
            MAGNITUDE_SWIFT_MODEL
        );
        assert_eq!(
            magnitude_model_alias("local:qwen4-35b-a3b-iq1_s:1daf4d31138b"),
            "local:qwen4-35b-a3b-iq1_s:1daf4d31138b"
        );
        assert_eq!(
            EndpointProfile::Magnitude.default_think(),
            Some("false".to_string())
        );
        assert_eq!(
            EndpointProfile::Magnitude.model_env_key(),
            "RUSTAGENT_MAGNITUDE_MODEL"
        );
        assert_eq!(
            EndpointProfile::Magnitude.think_env_key(),
            "RUSTAGENT_MAGNITUDE_THINK"
        );
        assert_eq!(
            EndpointProfile::Magnitude.api_key_env(),
            "OPENAI_API_KEY"
        );
        assert!(!EndpointProfile::Magnitude.is_remote());
    }
}
