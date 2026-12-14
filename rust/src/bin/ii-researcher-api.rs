//! II-Researcher streaming HTTP API server (R80).
//!
//! Port of the `api.py` app initialization and `__main__` block:
//! a FastAPI app titled "Deep Search API" with permissive CORS,
//! served by uvicorn on `0.0.0.0:8000`. This binary builds the
//! same surface on axum — `GET /search` SSE streaming (R77–R79)
//! behind the CORS middleware — over the injectable
//! [`RunService`] wired to the HTTP model/report transports and
//! the environment-backed configuration (including the R73 run
//! deadline from `SEARCH_PROCESS_TIMEOUT`).
//!
//! The listen address defaults to `0.0.0.0:8000` and can be
//! overridden with `II_RESEARCHER_API_HOST` /
//! `II_RESEARCHER_API_PORT` (or `PORT`); library tests instead
//! inject a bound loopback listener (see
//! `ii_researcher::http::serve_listener`).

use std::process::ExitCode;
use std::sync::Arc;

use ii_researcher::config::settings::{AgentConfig, ReportConfig};
use ii_researcher::error::Result;
use ii_researcher::http::{listen_addr_from_env, serve};
use ii_researcher::model::transport::ModelTransport;
use ii_researcher::reasoning::agent::{HttpModelClient, ReportGenerator, RunService};
use ii_researcher::report::ReportBuilder;

/// Build the research service for the HTTP surface:
/// environment config, HTTP-backed reasoning model, and the
/// transport-backed report builder selected per run.
fn build_service() -> Result<RunService> {
    let config = AgentConfig::from_env()?;
    let transport =
        ModelTransport::from_parts(config.llm.base_url.clone(), config.llm.api_key.clone())?;
    let reporter: Arc<dyn ReportGenerator> =
        Arc::new(ReportBuilder::from_config(&ReportConfig::from_env()?)?);
    RunService::new(Arc::new(HttpModelClient::new(transport)), reporter)
        .map(|service| service.with_base_config(config))
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> ExitCode {
    // Python reads config at import time after dotenv loading in
    // the CLI; the API reads `.env` the same way, with existing
    // environment variables taking precedence.
    let _ = dotenvy::dotenv();

    let addr = match listen_addr_from_env() {
        Ok(addr) => addr,
        Err(error) => {
            eprintln!("ii-researcher-api: {error}");
            return ExitCode::FAILURE;
        }
    };
    let service = match build_service() {
        Ok(service) => service,
        Err(error) => {
            eprintln!("ii-researcher-api: {error}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("ii-researcher-api listening on {addr}");
    match serve(addr, service).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ii-researcher-api: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_constructs_from_defaults() {
        // Construction only: no upstream request is made.
        let _service = build_service().expect("default environment builds a service");
    }
}
