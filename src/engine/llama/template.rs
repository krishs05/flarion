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
use serde_json::json;
use tracing::warn;

use crate::api::types::{ChatCompletionRequest, ChatMessage, FunctionDef, Tool};
use crate::error::EngineError;

/// Templates ship inside model files, so they are untrusted: bound the work a
/// single render may do (fuel also bounds the memory it can allocate).
const TEMPLATE_FUEL: u64 = 20_000_000;
const MAX_INDENT_BYTES: usize = 16 * 1024 * 1024;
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

/// Jinja's `indent`. The built-in one allocates `width` bytes unchecked, and
/// a failed allocation aborts the process.
fn indent(
    text: String,
    width: Option<usize>,
    first: Option<bool>,
    blank: Option<bool>,
    kwargs: Kwargs,
) -> Result<String, minijinja::Error> {
    let width = match width {
        Some(width) => width,
        None => kwargs.get::<Option<usize>>("width")?.unwrap_or(4),
    };
    let first = match first {
        Some(first) => first,
        None => kwargs.get::<Option<bool>>("first")?.unwrap_or(false),
    };
    let blank = match blank {
        Some(blank) => blank,
        None => kwargs.get::<Option<bool>>("blank")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;

    let text = text.strip_suffix('\n').unwrap_or(&text);
    let text = text.strip_suffix('\r').unwrap_or(text);
    let lines = text.split('\n').count();
    if width.saturating_mul(lines) > MAX_INDENT_BYTES {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "indent is too large",
        ));
    }
    let pad = " ".repeat(width);
    let mut out = String::with_capacity(text.len() + width * lines);
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if (i > 0 || first) && (blank || !line.is_empty()) {
            out.push_str(&pad);
        }
        out.push_str(line);
    }
    Ok(out)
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
        env.add_filter("indent", indent);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned(TEMPLATE_NAME, source)?;
        Ok(Self { env, bos, eos })
    }

    /// `tools` is none, not undefined, without tools, as in Hugging Face.
    fn render(
        &self,
        messages: impl Serialize,
        tools: Option<&[Tool]>,
    ) -> Result<String, minijinja::Error> {
        self.env.get_template(TEMPLATE_NAME)?.render(context! {
            messages => Value::from_serialize(messages),
            tools => Value::from_serialize(tools),
            bos_token => &self.bos,
            eos_token => &self.eos,
            add_generation_prompt => true,
        })
    }
}

/// The template for conversations that involve tools. There is no fallback for
/// these: the model would never learn about the tools.
pub(super) struct ToolTemplate {
    jinja: JinjaTemplate,
    /// Shows the tools on offer to the model.
    shows_tools: bool,
    /// Shows earlier calls and their results.
    shows_calls: bool,
}

impl ToolTemplate {
    pub(super) fn compile(source: &str, bos: String, eos: String) -> Option<Self> {
        let mut template = Self {
            jinja: JinjaTemplate::compile(source.into(), bos, eos).ok()?,
            shows_tools: false,
            shows_calls: false,
        };
        // Many templates ignore what they do not know, so try it out.
        const NAME: &str = "probe_tool";
        const RESULT: &str = "probe_result";
        let user = json!({"role": "user", "content": "hi"});
        let tool = Tool {
            kind: "function".into(),
            function: FunctionDef {
                name: NAME.into(),
                description: Some("d".into()),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
            },
        };
        let call = json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "call00000", "type": "function",
            "function": {"name": NAME, "arguments": "{}"},
        }]});
        let result = json!({
            "role": "tool", "content": RESULT, "name": NAME, "tool_call_id": "call00000",
        });
        template.shows_tools = template
            .render(vec![user.clone()], Some(std::slice::from_ref(&tool)))
            .is_ok_and(|p| p.contains(NAME));
        template.shows_calls = template
            .render(vec![user, call, result], None)
            .is_ok_and(|p| p.contains(NAME) && p.contains(RESULT));
        Some(template)
    }

    /// Most templates want call arguments as an object, a few as JSON text.
    fn render(
        &self,
        messages: Vec<serde_json::Value>,
        tools: Option<&[Tool]>,
    ) -> Result<String, minijinja::Error> {
        let mut parsed = messages.clone();
        let calls = parsed
            .iter_mut()
            .filter_map(|m| m.get_mut("tool_calls")?.as_array_mut())
            .flatten();
        for call in calls {
            let arguments = &mut call["function"]["arguments"];
            if let Some(object) = arguments
                .as_str()
                .and_then(|s| serde_json::from_str(s).ok())
                .filter(serde_json::Value::is_object)
            {
                *arguments = object;
            }
        }
        self.jinja
            .render(parsed, tools)
            .or_else(|e| self.jinja.render(messages, tools).map_err(|_| e))
    }
}

/// Render a request that involves tools, or say why the model cannot take it.
pub(super) fn render_with_tools(
    template: Option<&ToolTemplate>,
    request: &ChatCompletionRequest,
) -> Result<String, EngineError> {
    let refuse = |msg: String| Err(EngineError::UnsupportedRequest(msg));
    let tools = Some(request.offered_tools()).filter(|t| !t.is_empty());
    let has_calls = request
        .messages
        .iter()
        .any(|m| m.role == "tool" || !m.tool_calls.is_empty());
    let Some(template) = template.filter(|t| t.shows_tools || tools.is_none()) else {
        return refuse("tools: this model's chat template does not support tools".into());
    };
    if has_calls && !template.shows_calls {
        return refuse(
            "messages: this model's chat template does not support tool calls and results".into(),
        );
    }
    let messages = local_roles(&request.messages)
        .iter()
        .map(|m| {
            let mut value = serde_json::to_value(m).unwrap_or_default();
            // Templates search and concatenate the content, which null breaks.
            value["content"] = m.content.clone().into();
            value
        })
        .collect();
    template.render(messages, tools).or_else(|e| {
        refuse(format!(
            "the model's chat template rejected this request: {e}"
        ))
    })
}

/// How one loaded model formats conversations.
pub(super) struct PromptFormatter {
    jinja: Option<JinjaTemplate>,
    tools: Option<ToolTemplate>,
    raw: Option<LlamaChatTemplate>,
    gemma_turns: bool,
}

impl PromptFormatter {
    pub(super) fn new(model: &LlamaModel) -> Self {
        let Ok(raw) = model.chat_template(None) else {
            return Self {
                jinja: None,
                tools: None,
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
        // Some models ship a separate template for tools.
        let tools = match model.chat_template(Some("tool_use")).map(|t| t.to_string()) {
            Ok(Ok(special)) => {
                ToolTemplate::compile(&special, text(vocab.bos()), text(vocab.eos()))
            }
            _ => ToolTemplate::compile(&source, text(vocab.bos()), text(vocab.eos())),
        };
        let jinja = JinjaTemplate::compile(source, text(vocab.bos()), text(vocab.eos()))
            .inspect_err(|e| warn!(error = %e, "chat template does not compile; using llama.cpp's built-in matcher"))
            .ok();
        Self {
            jinja,
            tools,
            raw: Some(raw),
            gemma_turns,
        }
    }

    pub(super) fn has_template(&self) -> bool {
        self.raw.is_some()
    }

    fn format(&self, model: &LlamaModel, messages: &[ChatMessage]) -> Result<String, EngineError> {
        if let Some(jinja) = &self.jinja {
            match jinja.render(messages, None) {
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
        request: &ChatCompletionRequest,
    ) -> Result<Vec<LlamaToken>, EngineError> {
        let prompt = if request.uses_tools() {
            render_with_tools(self.tools.as_ref(), request)?
        } else {
            self.format(model, &local_roles(&request.messages))?
        };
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
        let role = if m.role == "assistant" {
            "model"
        } else {
            "user"
        };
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
                ..Default::default()
            })
            .collect()
    }

    fn render(src: &str, m: &[ChatMessage]) -> Result<String, minijinja::Error> {
        JinjaTemplate::compile(src.into(), "<s>".into(), "</s>".into())?.render(m, None)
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

    const QWEN: &str = r#"{% if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>
{% endif %}{% for m in messages %}{{ m.role }}:{{ m.content.strip() }}{% for c in m.tool_calls or [] %}<tool_call>{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}</tool_call>{% endfor %};{% endfor %}"#;

    fn tool_request(tools: bool) -> ChatCompletionRequest {
        let tool = json!({"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": {}},
        }});
        let call = json!({"id": "1", "type": "function", "function": {
            "name": "f", "arguments": "{\"b\":1,\"a\":2}",
        }});
        serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "developer", "content": "s"},
                {"role": "assistant", "content": null, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "1", "content": "42"},
            ],
            "tools": if tools { json!([tool]) } else { json!(null) },
        }))
        .unwrap()
    }

    fn compile(src: &str) -> Option<ToolTemplate> {
        ToolTemplate::compile(src, String::new(), String::new())
    }

    #[test]
    fn tools_and_calls_reach_the_template() {
        let prompt = render_with_tools(compile(QWEN).as_ref(), &tool_request(true)).unwrap();
        assert_eq!(
            prompt,
            concat!(
                r#"<tools>{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}</tools>"#,
                "\n",
                r#"system:s;assistant:<tool_call>{"name": "f", "arguments": {"b": 1, "a": 2}}</tool_call>;tool:42;"#
            )
        );
        // Earlier calls are shown even when no tools are offered any more.
        let prompt = render_with_tools(compile(QWEN).as_ref(), &tool_request(false)).unwrap();
        assert!(prompt.starts_with("system:s;assistant:<tool_call>"));
    }

    #[test]
    fn templates_that_concatenate_arguments_get_text() {
        let src = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ c.function.name + c.function.arguments }}{% endfor %}{{ m.content }}{% endfor %}";
        let prompt = render_with_tools(compile(src).as_ref(), &tool_request(false)).unwrap();
        assert_eq!(prompt, r#"sf{"b":1,"a":2}42"#);
    }

    #[test]
    fn templates_without_tool_support_are_refused() {
        let refused = |src: Option<&str>, tools| {
            let template = src.and_then(compile);
            match render_with_tools(template.as_ref(), &tool_request(tools)) {
                Err(EngineError::UnsupportedRequest(msg)) => msg,
                other => panic!("{other:?}"),
            }
        };
        let plain = "{% for m in messages %}{{ m.content }}{% endfor %}";
        assert!(refused(Some(plain), true).starts_with("tools:"));
        assert!(refused(Some(plain), false).starts_with("messages:"));
        assert!(refused(None, true).starts_with("tools:"));
        assert!(refused(Some("{% broken"), true).starts_with("tools:"));
        let strict = format!(
            "{{% if messages[0].role == 'system' %}}{{{{ raise_exception('no system') }}}}{{% endif %}}{QWEN}"
        );
        assert!(refused(Some(&strict), true).contains("no system"));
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

    #[test]
    fn indent_matches_jinja_and_is_bounded() {
        let render = |source: &str| {
            let t = JinjaTemplate::compile(source.into(), String::new(), String::new()).unwrap();
            t.env.get_template(TEMPLATE_NAME).unwrap().render(())
        };
        assert_eq!(render(r#"{{ "a\n\nb\n"|indent(2) }}"#).unwrap(), "a\n\n  b");
        assert_eq!(
            render(r#"{{ "a\n\nb"|indent(width=1, first=true, blank=true) }}"#).unwrap(),
            " a\n \n b"
        );
        assert!(render(r#"{{ "x"|indent(99999999999999) }}"#).is_err());
    }
}
