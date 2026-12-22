//! Turns chat messages into prompt tokens.
//!
//! The model's own Jinja template is authoritative. llama.cpp's built-in
//! template matcher covers templates that fail to compile or that reject a
//! conversation, and plain-text formats cover models with neither.

use std::borrow::Cow;

use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, ErrorKind, context};
use serde::Serialize;
use tracing::warn;

use crate::api::types::ChatMessage;
use crate::error::EngineError;

/// Templates ship inside model files, so they are untrusted: bound the work a
/// single render may do (fuel also bounds the memory it can allocate).
const TEMPLATE_FUEL: u64 = 20_000_000;
const TEMPLATE_NAME: &str = "chat";

/// JSON in the layout of Python's `json.dumps`, which templates were written
/// against: `", "` and `": "` separators and no HTML escaping.
struct PythonJson;

impl serde_json::ser::Formatter for PythonJson {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn tojson(value: Value, kwargs: Kwargs) -> Result<Value, minijinja::Error> {
    let bad = |e: serde_json::Error| {
        minijinja::Error::new(ErrorKind::InvalidOperation, "tojson failed").with_source(e)
    };
    let mut out = Vec::new();
    match kwargs.get::<Option<usize>>("indent")? {
        Some(n) => {
            let indent = " ".repeat(n.min(16));
            let fmt = serde_json::ser::PrettyFormatter::with_indent(indent.as_bytes());
            value
                .serialize(&mut serde_json::Serializer::with_formatter(&mut out, fmt))
                .map_err(bad)?;
        }
        None => value
            .serialize(&mut serde_json::Serializer::with_formatter(
                &mut out, PythonJson,
            ))
            .map_err(bad)?,
    }
    // Accept and ignore `ensure_ascii`, `sort_keys`, ... as Hugging Face does.
    Ok(Value::from_safe_string(
        String::from_utf8_lossy(&out).into_owned(),
    ))
}

fn raise_exception(msg: String) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

fn strftime_now(fmt: String) -> Result<String, minijinja::Error> {
    use std::fmt::Write;
    let mut out = String::new();
    // `to_string` panics on a bad format string; writing reports it.
    write!(out, "{}", chrono::Local::now().format(&fmt)).map_err(|_| {
        minijinja::Error::new(ErrorKind::InvalidOperation, "invalid strftime format")
    })?;
    Ok(out)
}

struct JinjaTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

impl JinjaTemplate {
    fn compile(source: String, bos: String, eos: String) -> Result<Self, minijinja::Error> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_fuel(Some(TEMPLATE_FUEL));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned(TEMPLATE_NAME, source)?;
        Ok(Self { env, bos, eos })
    }

    fn render(&self, messages: &[ChatMessage]) -> Result<String, minijinja::Error> {
        self.env.get_template(TEMPLATE_NAME)?.render(context! {
            messages => Value::from_serialize(messages),
            bos_token => &self.bos,
            eos_token => &self.eos,
            add_generation_prompt => true,
        })
    }
}

/// How one loaded model formats conversations.
pub(super) struct PromptFormatter {
    jinja: Option<JinjaTemplate>,
    raw: Option<LlamaChatTemplate>,
    gemma_turns: bool,
}

impl PromptFormatter {
    pub(super) fn new(model: &LlamaModel) -> Self {
        let Ok(raw) = model.chat_template(None) else {
            return Self {
                jinja: None,
                raw: None,
                gemma_turns: false,
            };
        };
        let vocab = model.vocab();
        let text = |t| {
            vocab
                .text(t)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        let source = raw.to_string().unwrap_or_default();
        let gemma_turns = source.contains("<start_of_turn>");
        let jinja = JinjaTemplate::compile(source, text(vocab.bos()), text(vocab.eos()))
            .inspect_err(|e| warn!(error = %e, "chat template does not compile; using llama.cpp's built-in matcher"))
            .ok();
        Self {
            jinja,
            raw: Some(raw),
            gemma_turns,
        }
    }

    pub(super) fn has_template(&self) -> bool {
        self.raw.is_some()
    }

    fn format(&self, model: &LlamaModel, messages: &[ChatMessage]) -> Result<String, EngineError> {
        if let Some(jinja) = &self.jinja {
            match jinja.render(messages) {
                Ok(prompt) => return Ok(prompt),
                // Templates may refuse a conversation (e.g. a system role they
                // do not know). That concerns this request only.
                Err(e) => warn!(error = %e, "chat template rejected this conversation"),
            }
        }
        if let Some(raw) = &self.raw {
            let chat = messages
                .iter()
                .map(|m| LlamaChatMessage::new(m.role.clone(), m.content.clone()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| EngineError::InferenceFailed(format!("chat message error: {e}")))?;
            match model.apply_chat_template(raw, &chat, true) {
                Ok(prompt) => return Ok(prompt),
                Err(e) => warn!(error = %e, "built-in chat template matcher failed"),
            }
        }
        Ok(if self.gemma_turns {
            format_gemma_turns(messages)
        } else {
            format_chatml(messages)
        })
    }

    /// Format and tokenize a conversation, with exactly one leading BOS when
    /// the model expects it.
    pub(super) fn prompt_tokens(
        &self,
        model: &LlamaModel,
        messages: &[ChatMessage],
    ) -> Result<Vec<LlamaToken>, EngineError> {
        let prompt = self.format(model, &local_roles(messages))?;
        let vocab = model.vocab();
        let mut tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        if vocab.should_add_bos() {
            ensure_bos(&mut tokens, vocab.bos());
        }
        if tokens.is_empty() {
            return Err(EngineError::InferenceFailed(
                "prompt tokenized to empty sequence".into(),
            ));
        }
        Ok(tokens)
    }
}

/// OpenAI renamed `system` to `developer`; model templates only know the old
/// name.
fn local_roles(messages: &[ChatMessage]) -> Cow<'_, [ChatMessage]> {
    if !messages.iter().any(|m| m.role == "developer") {
        return Cow::Borrowed(messages);
    }
    let mut messages = messages.to_vec();
    for m in &mut messages {
        if m.role == "developer" {
            m.role = "system".into();
        }
    }
    Cow::Owned(messages)
}

/// Jinja templates usually print the BOS themselves, the other paths do not.
fn ensure_bos(tokens: &mut Vec<LlamaToken>, bos: LlamaToken) {
    if bos.0 >= 0 && tokens.first() != Some(&bos) {
        tokens.insert(0, bos);
    }
}

fn format_gemma_turns(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for m in messages {
        let role = if m.role == "assistant" { "model" } else { "user" };
        prompt.push_str(&format!(
            "<start_of_turn>{role}\n{}<end_of_turn>\n",
            m.content
        ));
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for m in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role, m.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(list: &[(&str, &str)]) -> Vec<ChatMessage> {
        list.iter()
            .map(|(role, content)| ChatMessage {
                role: (*role).into(),
                content: (*content).into(),
            })
            .collect()
    }

    fn render(src: &str, m: &[ChatMessage]) -> Result<String, minijinja::Error> {
        JinjaTemplate::compile(src.into(), "<s>".into(), "</s>".into())?.render(m)
    }

    #[test]
    fn renders_python_methods_and_block_trimming() {
        let src = "{{ bos_token }}\n{% for m in messages[::-1] %}\n    {% if m.role.startswith('u') %}\n{{ m.content.split('|')[-1].strip() }}\n    {% endif %}\n{% endfor %}\n{% if add_generation_prompt %}go{% endif %}";
        let m = msgs(&[("user", "a| one "), ("assistant", "skip"), ("user", "two")]);
        assert_eq!(render(src, &m).unwrap(), "<s>\ntwo\none\ngo");
    }

    #[test]
    fn tojson_matches_python_and_does_not_escape_html() {
        let m = msgs(&[("user", "<b> & 'é'")]);
        assert_eq!(
            render("{{ messages[0] | tojson }}", &m).unwrap(),
            r#"{"role": "user", "content": "<b> & 'é'"}"#
        );
    }

    #[test]
    fn templates_can_refuse_and_cannot_run_forever() {
        let m = msgs(&[("user", "x")]);
        let refused = render("{{ raise_exception('no system role') }}", &m).unwrap_err();
        assert!(refused.to_string().contains("no system role"));

        let bomb = "{% for a in range(9999) %}{% for b in range(9999) %}{% for c in range(9999) %}x{% endfor %}{% endfor %}{% endfor %}";
        assert!(render(bomb, &m).is_err());
        assert!(render("{{ strftime_now('%Q') }}", &m).is_err());
    }

    #[test]
    fn bos_is_added_once() {
        let bos = LlamaToken(1);
        let mut missing = vec![LlamaToken(5)];
        ensure_bos(&mut missing, bos);
        assert_eq!(missing, [bos, LlamaToken(5)]);
        ensure_bos(&mut missing, bos);
        assert_eq!(missing.len(), 2);
        // Vocabularies without a BOS report -1.
        let mut none = vec![LlamaToken(5)];
        ensure_bos(&mut none, LlamaToken(-1));
        assert_eq!(none.len(), 1);
    }

    #[test]
    fn developer_messages_become_system_messages() {
        let m = msgs(&[("developer", "s"), ("user", "u")]);
        let roles: Vec<_> = local_roles(&m).iter().map(|m| m.role.clone()).collect();
        assert_eq!(roles, ["system", "user"]);
        assert!(matches!(local_roles(&m[1..]), Cow::Borrowed(_)));
    }

    #[test]
    fn plain_text_fallbacks() {
        let m = msgs(&[("system", "s"), ("assistant", "a")]);
        assert_eq!(
            format_chatml(&m),
            "<|im_start|>system\ns<|im_end|>\n<|im_start|>assistant\na<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            format_gemma_turns(&m),
            "<start_of_turn>user\ns<end_of_turn>\n<start_of_turn>model\na<end_of_turn>\n<start_of_turn>model\n"
        );
    }
}
