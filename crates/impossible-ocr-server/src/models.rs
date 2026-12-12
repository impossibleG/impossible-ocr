//! `impossible-ocr models`: explicit installation and offline inspection of the curated bundle.
//!
//! `install` is the only model operation that uses the network. It downloads the four pinned
//! `PaddlePaddle` model files over HTTPS from their immutable upstream revisions, verifies every byte
//! length and SHA-256 while streaming, validates both configuration files, and promotes the
//! complete bundle atomically. `status` never uses the network. Both commands print one fixed
//! JSON object and never echo paths, URLs, or upstream error text.

use std::path::{Component, Path, PathBuf};

use clap::{Args, Subcommand};
use impossible_ocr_onnx::{
    CURATED_BUNDLE_ID, InstallOutcome, ModelCatalog, ModelStore, ModelStoreError,
    ModelStoreErrorCode, ModelStoreStatus,
};
use impossible_server_core::CancellationToken;
use serde::Serialize;

/// Model store operations.
#[derive(Debug, Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    command: ModelCommand,
}

#[derive(Debug, Subcommand)]
enum ModelCommand {
    /// Download the curated bundle from its pinned upstream revisions and verify every file.
    Install(StoreArgs),
    /// Report whether the curated bundle is installed and intact, without network access.
    Status(StoreArgs),
}

#[derive(Debug, Args)]
struct StoreArgs {
    /// Curated model bundle. Only the reviewed bundle is accepted.
    #[arg(default_value = CURATED_BUNDLE_ID)]
    model: String,
    /// Absolute directory that holds installed model bundles.
    #[arg(long, env = "IMPOSSIBLE_OCR_MODEL_STORE")]
    model_store: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ModelErrorCode {
    Configuration,
    InvalidManifest,
    UnsafeFilesystem,
    UnapprovedSource,
    IntegrityMismatch,
    ConfigurationMismatch,
    Cancelled,
    TimedOut,
    InUse,
    NotInstalled,
    Io,
    ModelOperationFailed,
}

#[derive(Serialize)]
struct InstallReport {
    schema_version: u32,
    status: &'static str,
    model: &'static str,
    outcome: &'static str,
}

#[derive(Serialize)]
struct StatusReport {
    schema_version: u32,
    status: &'static str,
    model: &'static str,
    state: &'static str,
}

#[derive(Serialize)]
struct FailureReport {
    schema_version: u32,
    status: &'static str,
    error: ModelErrorCode,
}

const FALLBACK_FAILURE: &str =
    r#"{"schema_version":1,"status":"failed","error":"model_operation_failed"}"#;

/// Runs one model command, prints its JSON report, and returns the process exit code.
pub async fn run(args: ModelsArgs) -> i32 {
    let cancellation = CancellationToken::new();
    let signal = cancellation.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = signal.cancel();
        }
    });
    let (report, exit_code) = match args.command {
        ModelCommand::Install(store) => match install(store, &cancellation).await {
            Ok(outcome) => (install_json(outcome), 0),
            Err(code) => (failure_json(code), 1),
        },
        ModelCommand::Status(store) => match status(store).await {
            Ok(ModelStoreStatus::Verified) => (status_json(ModelStoreStatus::Verified), 0),
            Ok(state) => (status_json(state), 1),
            Err(code) => (failure_json(code), 1),
        },
    };
    println!("{report}");
    exit_code
}

async fn install(
    args: StoreArgs,
    cancellation: &CancellationToken,
) -> Result<InstallOutcome, ModelErrorCode> {
    let store = open_store(&args).await?;
    let outcome = store
        .install(CURATED_BUNDLE_ID, cancellation)
        .await
        .map_err(|error| model_error(&error))?;
    store
        .verify(CURATED_BUNDLE_ID)
        .await
        .map_err(|error| model_error(&error))?;
    Ok(outcome)
}

async fn status(args: StoreArgs) -> Result<ModelStoreStatus, ModelErrorCode> {
    let store = open_store(&args).await?;
    Ok(store.status(CURATED_BUNDLE_ID).await)
}

async fn open_store(args: &StoreArgs) -> Result<ModelStore, ModelErrorCode> {
    if args.model != CURATED_BUNDLE_ID || !safe_absolute(&args.model_store) {
        return Err(ModelErrorCode::Configuration);
    }
    let catalog = ModelCatalog::curated().map_err(|_| ModelErrorCode::Configuration)?;
    ModelStore::open(&args.model_store, catalog)
        .await
        .map_err(|error| model_error(&error))
}

fn safe_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path
            .components()
            .all(|component| !matches!(component, Component::ParentDir | Component::CurDir))
}

fn model_error(error: &ModelStoreError) -> ModelErrorCode {
    match error.code() {
        ModelStoreErrorCode::InvalidManifest => ModelErrorCode::InvalidManifest,
        ModelStoreErrorCode::UnsafeFilesystem => ModelErrorCode::UnsafeFilesystem,
        ModelStoreErrorCode::UnapprovedSource => ModelErrorCode::UnapprovedSource,
        ModelStoreErrorCode::IntegrityMismatch => ModelErrorCode::IntegrityMismatch,
        ModelStoreErrorCode::ConfigurationMismatch => ModelErrorCode::ConfigurationMismatch,
        ModelStoreErrorCode::Cancelled => ModelErrorCode::Cancelled,
        ModelStoreErrorCode::TimedOut => ModelErrorCode::TimedOut,
        ModelStoreErrorCode::InUse => ModelErrorCode::InUse,
        ModelStoreErrorCode::NotInstalled => ModelErrorCode::NotInstalled,
        ModelStoreErrorCode::Io => ModelErrorCode::Io,
        _ => ModelErrorCode::ModelOperationFailed,
    }
}

fn install_json(outcome: InstallOutcome) -> String {
    let outcome = match outcome {
        InstallOutcome::Installed => "installed",
        InstallOutcome::Repaired => "repaired",
        InstallOutcome::AlreadyVerified => "already_verified",
    };
    serde_json::to_string(&InstallReport {
        schema_version: 1,
        status: "ok",
        model: CURATED_BUNDLE_ID,
        outcome,
    })
    .unwrap_or_else(|_| FALLBACK_FAILURE.into())
}

fn status_json(state: ModelStoreStatus) -> String {
    let state = match state {
        ModelStoreStatus::Verified => "verified",
        ModelStoreStatus::Missing => "missing",
        ModelStoreStatus::Corrupt => "corrupt",
    };
    serde_json::to_string(&StatusReport {
        schema_version: 1,
        status: "ok",
        model: CURATED_BUNDLE_ID,
        state,
    })
    .unwrap_or_else(|_| FALLBACK_FAILURE.into())
}

fn failure_json(code: ModelErrorCode) -> String {
    serde_json::to_string(&FailureReport {
        schema_version: 1,
        status: "failed",
        error: code,
    })
    .unwrap_or_else(|_| FALLBACK_FAILURE.into())
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use impossible_ocr_onnx::{CURATED_BUNDLE_ID, InstallOutcome, ModelStoreStatus};

    use super::{
        ModelCommand, ModelErrorCode, ModelsArgs, StoreArgs, failure_json, install_json,
        open_store, status, status_json,
    };

    #[derive(Debug, Parser)]
    struct Harness {
        #[command(flatten)]
        models: ModelsArgs,
    }

    fn parse(arguments: &[&str]) -> Result<ModelCommand, clap::Error> {
        let mut all = vec!["models"];
        all.extend_from_slice(arguments);
        Harness::try_parse_from(all).map(|harness| harness.models.command)
    }

    fn absolute(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(name)
    }

    #[test]
    fn install_defaults_to_the_curated_bundle() {
        let store = absolute("impossible-ocr-store");
        let command = parse(&["install", "--model-store", &store.to_string_lossy()])
            .unwrap_or_else(|_| unreachable!());
        let ModelCommand::Install(args) = command else {
            unreachable!()
        };
        assert_eq!(args.model, CURATED_BUNDLE_ID);
        assert_eq!(args.model_store, store);
    }

    #[test]
    fn a_model_store_is_required() {
        if std::env::var_os("IMPOSSIBLE_OCR_MODEL_STORE").is_none() {
            assert!(parse(&["install"]).is_err());
            assert!(parse(&["status"]).is_err());
        }
    }

    #[tokio::test]
    async fn unknown_bundles_and_relative_stores_are_rejected_before_any_io() {
        for args in [
            StoreArgs {
                model: "unreviewed".into(),
                model_store: absolute("impossible-ocr-store"),
            },
            StoreArgs {
                model: CURATED_BUNDLE_ID.into(),
                model_store: "relative/models".into(),
            },
            StoreArgs {
                model: CURATED_BUNDLE_ID.into(),
                model_store: absolute("store").join("..").join("escape"),
            },
        ] {
            assert_eq!(
                open_store(&args).await.err(),
                Some(ModelErrorCode::Configuration)
            );
        }
    }

    #[tokio::test]
    async fn status_of_an_empty_store_is_missing_without_network() {
        let directory = tempfile::tempdir().unwrap_or_else(|_| unreachable!());
        let state = status(StoreArgs {
            model: CURATED_BUNDLE_ID.into(),
            model_store: directory.path().join("models"),
        })
        .await;
        assert_eq!(state, Ok(ModelStoreStatus::Missing));
    }

    #[test]
    fn reports_are_fixed_and_never_echo_paths() {
        assert_eq!(
            install_json(InstallOutcome::Installed),
            r#"{"schema_version":1,"status":"ok","model":"paddlex-ocr-3.7-max960","outcome":"installed"}"#
        );
        assert_eq!(
            install_json(InstallOutcome::AlreadyVerified),
            r#"{"schema_version":1,"status":"ok","model":"paddlex-ocr-3.7-max960","outcome":"already_verified"}"#
        );
        assert_eq!(
            status_json(ModelStoreStatus::Verified),
            r#"{"schema_version":1,"status":"ok","model":"paddlex-ocr-3.7-max960","state":"verified"}"#
        );
        assert_eq!(
            failure_json(ModelErrorCode::IntegrityMismatch),
            r#"{"schema_version":1,"status":"failed","error":"integrity_mismatch"}"#
        );
    }
}
