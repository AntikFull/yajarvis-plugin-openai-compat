use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use std::sync::{Arc, RwLock};
use std::time::Duration;

#[derive(Clone, Debug)]
struct Config {
    base_url: String,
    api_key: String,
    model: String,
    temperature: f64,
    max_tokens: u64,
    timeout_sec: u64,
    system_prompt: String,
}

impl Config {
    fn from_settings(s: &Map<String, Value>) -> Self {
        let base_url = s
            .get("base_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_string();
        let api_key = s
            .get("api_key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let model = s
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let temperature = s
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.7)
            .clamp(0.0, 2.0);
        let max_tokens = s
            .get("max_tokens")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
            .unwrap_or(1024)
            .clamp(64, 8192);
        let timeout_sec = s
            .get("timeout_sec")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
            .unwrap_or(25)
            .clamp(5, 28);
        let system_prompt = s
            .get("system_prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        Self {
            base_url,
            api_key,
            model,
            temperature,
            max_tokens,
            timeout_sec,
            system_prompt,
        }
    }

    fn chat_url(&self) -> String {
        if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else {
            format!("{}/chat/completions", self.base_url)
        }
    }

    fn models_url(&self) -> String {
        let base = self
            .base_url
            .strip_suffix("/chat/completions")
            .unwrap_or(&self.base_url);
        format!("{base}/models")
    }
}

struct OpenAiCompatPlugin {
    cfg: Arc<RwLock<Config>>,
    client: reqwest::Client,
}

impl OpenAiCompatPlugin {
    fn new(settings: &Map<String, Value>) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(28))
            .user_agent("yajarvis-openai-compat/1.0.0")
            .build()
            .map_err(|e| format!("HTTP client init failed: {e}"))?;
        Ok(Self {
            cfg: Arc::new(RwLock::new(Config::from_settings(settings))),
            client,
        })
    }

    fn read_cfg(&self) -> Config {
        self.cfg
            .read()
            .map(|c| c.clone())
            .unwrap_or_else(|_| Config::from_settings(&Map::new()))
    }
}

fn normalize_tools(tools: Option<&Value>) -> Vec<Value> {
    let Some(arr) = tools.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            // YaJarvis passes flat {"type":"function","name":...,"description":...,"parameters":...}
            // OpenAI Chat Completions expects {"type":"function","function":{...}}
            if let Some(f) = t.get("function").filter(|v| v.is_object()) {
                return Some(json!({ "type": "function", "function": f }));
            }
            let name = t.get("name").and_then(Value::as_str)?;
            let description = t.get("description").and_then(Value::as_str).unwrap_or("");
            let parameters = t
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters
                }
            }))
        })
        .collect()
}

fn normalize_messages(raw: Option<&Value>, system_prompt: &str) -> Vec<Value> {
    let mut out = Vec::new();
    if !system_prompt.is_empty() {
        out.push(json!({ "role": "system", "content": system_prompt }));
    }
    let Some(arr) = raw.and_then(Value::as_array) else {
        return out;
    };
    for m in arr {
        if m.is_object() {
            out.push(m.clone());
        }
    }
    out
}

fn extract_response(body: &Value) -> Result<Value, String> {
    if let Some(err) = body.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Err(format!("API error: {msg}"));
    }
    let msg = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .ok_or_else(|| "API returned empty choices".to_string())?;

    let text = match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };

    let tool_calls: Vec<Value> = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                    let func = tc.get("function")?;
                    let name = func.get("name").and_then(Value::as_str)?;
                    let arguments = match func.get("arguments") {
                        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                            .unwrap_or_else(|_| Value::String(s.clone())),
                        Some(v) => v.clone(),
                        None => json!({}),
                    };
                    Some(json!({
                        "id": id,
                        "name": name,
                        "arguments": arguments
                    }))
                })
                .collect()
        })
        .unwrap_or_default();

    if tool_calls.is_empty() {
        Ok(json!({ "text": text }))
    } else {
        Ok(json!({
            "text": text,
            "tool_calls": tool_calls
        }))
    }
}

async fn fetch_models(client: &reqwest::Client, cfg: &Config) -> Result<Vec<String>, String> {
    if cfg.base_url.is_empty() {
        return Err("?? ????? Base URL ? ?????????? ???????.".into());
    }
    let mut req = client
        .get(cfg.models_url())
        .timeout(Duration::from_secs(cfg.timeout_sec.min(18)));
    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("?????? ????: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("?????? ?????? ??????: {e}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(240).collect();
        return Err(format!("HTTP {status}: {snippet}"));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("???????????? JSON ?? /models: {e}"))?;
    let models = body
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Ok(models)
}

async fn handle_chat(
    client: &reqwest::Client,
    cfg: &Config,
    params: &Value,
) -> Result<Value, String> {
    if cfg.base_url.is_empty() {
        return Err("?? ????? Base URL ? ?????????? ??????? openai-compat.".into());
    }
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(cfg.model.as_str());
    if model.is_empty() {
        return Err("?? ?????? ?????? (?? ? ???????, ?? ? ?????????? ???????).".into());
    }

    let messages = normalize_messages(params.get("messages"), &cfg.system_prompt);
    let mut payload = json!({
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": false
    });

    let tools = normalize_tools(params.get("tools"));
    if !tools.is_empty() {
        payload["tools"] = Value::Array(tools);
        payload["tool_choice"] = json!("auto");
    }

    let mut req = client
        .post(cfg.chat_url())
        .timeout(Duration::from_secs(cfg.timeout_sec))
        .json(&payload);
    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("?????? ??????? ? LLM: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("?????? ?????? ?????? LLM: {e}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(300).collect();
        return Err(format!("HTTP {status} ?? LLM: {snippet}"));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("???????????? JSON ?? LLM: {e}"))?;
    extract_response(&body)
}

impl Plugin for OpenAiCompatPlugin {
    fn configure(&self, settings: Map<String, Value>) {
        if let Ok(mut guard) = self.cfg.write() {
            *guard = Config::from_settings(&settings);
        }
    }

    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_owned();
        let cfg = self.read_cfg();
        let client = self.client.clone();

        Box::pin(async move {
            match method.as_str() {
                "llm.chat" => handle_chat(&client, &cfg, &params).await,
                "panel.action" => {
                    let action = params.get("action").and_then(Value::as_str).unwrap_or("");
                    match action {
                        "check-connection" => match fetch_models(&client, &cfg).await {
                            Ok(models) => {
                                let preview = if models.is_empty() {
                                    "?????? ??????? ????".to_string()
                                } else {
                                    let sample: Vec<&str> =
                                        models.iter().take(5).map(String::as_str).collect();
                                    format!("{} ??. ({})", models.len(), sample.join(", "))
                                };
                                Ok(json!({
                                    "message": format!("??????????? ???????! ??????: {preview}")
                                }))
                            }
                            Err(e) => Err(e),
                        },
                        "list-models" => match fetch_models(&client, &cfg).await {
                            Ok(models) => {
                                if models.is_empty() {
                                    Ok(json!({ "message": "?????? ?? ?????? ?????? ???????." }))
                                } else {
                                    let shown: Vec<&str> =
                                        models.iter().take(25).map(String::as_str).collect();
                                    let suffix = if models.len() > 25 {
                                        format!(" ? ? ??? {}", models.len() - 25)
                                    } else {
                                        String::new()
                                    };
                                    Ok(json!({
                                        "message": format!("????????? ?????? ({}): {}{}", models.len(), shown.join(", "), suffix)
                                    }))
                                }
                            }
                            Err(e) => Err(e),
                        },
                        _ => Err(format!("??????????? ????????: {action}")),
                    }
                }
                _ => Ok(Value::Null),
            }
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::io::Result<()> {
    process::serve(|init| Ok(Box::new(OpenAiCompatPlugin::new(&init.settings)?))).await
}
